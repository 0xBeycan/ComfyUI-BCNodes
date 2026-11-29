"""LoRA adapters in bypass mode: an adapted module's forward becomes its own forward plus the
adapter's part (core's `h`, then `g`), and its weight is never touched. A quantized weight (NVFP4,
MXFP8, INT8) keeps its values; merged instead, core adds the LoRA's difference to the dequantized
weight and quantizes the sum again with stochastic rounding (comfy/ops.py `set_weight`), which on a
coarse grid (NVFP4: 8 magnitudes per 16-value block) buries a small difference under the rounding.

Built on core's bypass hook (`comfy.weight_adapter.bypass.BypassForwardHook`). What it adds over
core's bypass loader as of ComfyUI 0.44.0 (the first two as Comfy-Org/ComfyUI PR #17247, open at
that version, does them):
- an adapter on a slice of a fused weight (core's key map gives `(key, (0, start, size))`: Z-Image's
  to_q / to_k / to_v on attention.qkv, a diffusers Flux LoRA's q / k / v, ...) adds to that slice of
  the module's output only; core's bypass loader drops these keys;
- a module takes any number of adapters, their hooks chained (core keeps one per module, so q, k
  and v would replace each other);
- every bypass adapter of a model lives in one injection, so loaders chain: a loader's clone holds
  the earlier loaders' adapters and its own, injected in order and ejected in reverse (core's bypass
  loader sets a fixed injection key, so a second one replaces the first, and ModelPatcher ejects its
  injections in the order it injected them);
- an adapter's weights are on the compute device only while injected (core's hook leaves its
  device copy in place for as long as the patcher lives).

ComfyUI is imported inside the functions.
"""

import functools
from dataclasses import dataclass

INJECTION = "bc_bypass_lora"  # the ModelPatcher injection key of the pack's bypass adapters


@dataclass(frozen=True)
class Adapter:
    module: object        # the adapted torch module (its `weight` is the LoRA key's target)
    adapter: object       # core's WeightAdapterBase: LoRA, LoHa, LoKr, OFT, BOFT, GLoRA
    strength: float
    offset: "tuple | None"  # (0, start, size): the output features it covers; None: all of them


@dataclass(frozen=True)
class Applied:
    bypass: int   # adapters run beside their weights
    sliced: int   # of those, on a slice of a fused weight
    merged: int   # other patches (.diff, set, a bias difference) merged into their weights
    missed: list  # keys applied neither way


class _Bypass:
    """One ModelPatcher's bypass adapters, in core's injection protocol (`inject(patcher)`,
    `eject(patcher)`). The hooks are made at each inject and dropped at the eject, so patchers of
    one model (a loader's input and its output) share adapters but never a hook's state."""

    def __init__(self, adapters):
        self.adapters = adapters
        self.hooks = []

    def inject(self, patcher):
        hook = _hook_class()
        self.hooks = [hook(a.module, a.adapter, a.strength, a.offset) for a in self.adapters]
        for h in self.hooks:
            h.inject()

    def eject(self, patcher):
        for h in reversed(self.hooks):
            h.eject()
        self.hooks = []


@functools.cache
def _hook_class():
    """Core's bypass hook with an output slice and its device copy dropped on eject; made on first
    use, as ComfyUI is imported here."""
    from comfy.weight_adapter.base import WeightAdapterBase
    from comfy.weight_adapter.bypass import BypassForwardHook

    class SliceHook(BypassForwardHook):
        def __init__(self, module, adapter, strength, offset):
            super().__init__(module, adapter, multiplier=strength)
            self.offset = offset
            self.out_dim = 1 if adapter.is_conv else -1
            self.stored_weights = None

        def _slice(self, out):
            return out.narrow(self.out_dim, self.offset[1], self.offset[2])

        def _bypass_forward(self, x, *args, **kwargs):
            if self.offset is None:
                return super()._bypass_forward(x, *args, **kwargs)
            out = self.original_forward(x, *args, **kwargs)
            part = self._slice(out)
            if type(self.adapter).bypass_forward is WeightAdapterBase.bypass_forward:
                part.copy_(self.adapter.g(part + self.adapter.h(x, part)))
            else:  # an adapter with its own forward (GLoRA changes the input): the module's forward cut to the slice
                part.copy_(self.adapter.bypass_forward(self._sliced_forward, x, *args, **kwargs))
            return out

        def _sliced_forward(self, x, *args, **kwargs):
            return self._slice(self.original_forward(x, *args, **kwargs))

        def inject(self):
            self.stored_weights = self.adapter.weights
            super().inject()

        def eject(self):
            super().eject()
            self.adapter.weights = self.stored_weights

    return SliceHook


def _module(model, weight_key):
    """The module whose `weight` `weight_key` names, or None (another parameter, or no such module)."""
    import comfy.utils

    if not weight_key.endswith(".weight"):
        return None
    try:
        module = comfy.utils.get_attr(model, weight_key[:-len(".weight")])
    except AttributeError:
        return None
    return module if getattr(module, "weight", None) is not None else None


def add_bypass(patcher, patches, strength):
    """Core's LoRA patches (`comfy.lora.load_lora`'s dict: a weight key, or (key, offset) for a
    slice, -> its patch) on `patcher`, a clone the caller owns, at `strength`. Every adapter on a
    module's weight runs beside it, next to the adapters earlier loaders put on this model; every
    other patch is merged through `add_patches`, as core's bypass loader does (an adapter on another
    parameter too: core merges it where bypass has no module to hook)."""
    from comfy.weight_adapter import WeightAdapterBase

    held = patcher.get_injections(INJECTION)
    adapters = list(held[0].adapters) if held else []
    regular = {}
    sliced = 0
    for key, patch in patches.items():
        weight_key, offset = key if isinstance(key, tuple) else (key, None)
        module = _module(patcher.model, weight_key) if isinstance(patch, WeightAdapterBase) else None
        if module is None:
            regular[key] = patch
            continue
        adapters.append(Adapter(module, patch, strength, offset))
        sliced += offset is not None
    # add_patches ejects and re-injects an injected patcher: it runs while the clone still holds its
    # input's injection object, whose hooks are the ones in the modules
    merged = set(patcher.add_patches(regular, strength)) if regular else set()
    bypass = len(patches) - len(regular)
    if bypass:
        patcher.set_injections(INJECTION, [_Bypass(adapters)])
    return Applied(bypass, sliced, len(merged), [k for k in regular if k not in merged])
