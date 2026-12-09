"""LoRA adapters in bypass mode: an adapted module's forward becomes its own forward plus the
adapter's part (core's `h`, then `g`), and its weight is never touched. A quantized weight (NVFP4,
MXFP8, INT8) keeps its values; merged instead, core adds the LoRA's difference to the dequantized
weight and quantizes the sum again with stochastic rounding (comfy/ops.py `set_weight`), which on a
coarse grid (NVFP4: 8 magnitudes per 16-value block) buries a small difference under the rounding.
A LoRA beside its weights can also change strength between model calls, which a merged one cannot
without patching the weights again (Scheduled Lora Loader).

Built on core's bypass hook (`comfy.weight_adapter.bypass.BypassForwardHook`). What it adds over
core's bypass loader as of ComfyUI 0.47.0 (the first two as Comfy-Org/ComfyUI PR #17247, open at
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
- each hook runs a copy of its adapter, made at the inject with its weights on the compute device and
  dropped at the eject (core's hook moves the adapter's own weights and keeps them there for as long
  as the patcher lives; the adapter objects are shared by every clone of the model);
- a strength per model call (below; scheduling ported from ComfyUI-ZQX's Scheduled LoRA (Bypass)).

Rows. Each LoRA a loader adds is a Row: a constant strength, or a schedule giving the strength of
each model call from the call's sigma (and the run's schedule), and a factor on the strength for the
uncond chunks of a call. Each adapter of a row may carry a block multiplier. A constant row runs an
adapter exactly as core's hook does, g(f(x) + h(x)) with the strength as the adapter's multiplier (an
adapter with its own forward, such as GLoRA, through it). A scheduled row must change and turn off
between model calls: its adapters must be additive (LoRA, LoHa, LoKr: no output transform, no forward
of their own), run at multiplier 1 and scaled by the call's strength. Every row runs the .diff and the
bias difference of a Linear or conv layer beside it too (one more matmul, or the bias added), so a
quantized weight is not requantized with them either. A constant row merges every other patch (a
norm's .diff, a set weight, a patch on another parameter) into its weight through
libs/lora_merge.py, as core's bypass loader merges them (one on Wan's modulation ComfyUI 0.47.0's
load leaves out, as libs/lora_merge.py says), and the loader names them in its console line; a scheduled row cannot change them between calls, so any of them is an error naming the
key. At strength 0 a call skips the row's work. A DoRA file is refused by the loaders
(pipelines/lora.py): bypass mode has no weight to take its magnitude from.

The call's strengths: the injection object is also the patcher's APPLY_MODEL wrapper (`apply_model`,
model-independent: every model's apply_model has the same arguments). It reads the call's sigma, the
run's schedule (transformer_options["sample_sigmas"]) and which chunks of the batch are uncond
(["cond_or_uncond"]), and publishes each scheduled row's strength for the call. A scheduled row's
module that runs outside a model call is an error. A run's first call prints each scheduled row's
strength at every step of the run.

ComfyUI is imported inside the functions.
"""

import copy
import functools
import logging
import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch

INJECTION = "bc_bypass_lora"  # the ModelPatcher injection key of the pack's bypass adapters
WRAPPER = "bc_bypass_lora"    # the APPLY_MODEL wrapper key: the strengths of a model call


@dataclass(frozen=True, eq=False)
class Row:
    """One LoRA a loader added. `schedule(sigma, run_sigmas)` gives the strength of a model call at `sigma` in a run
    over `run_sigmas` (None: `strength`, constant); `uncond_factor` multiplies it on the uncond chunks of a call.
    `node` and `name` (the loader, the LoRA) name it in messages."""
    node: str
    name: str
    strength: float = 1.0
    schedule: Optional[Callable[[float, Optional[Sequence[float]]], float]] = None
    uncond_factor: float = 1.0

    @property
    def scheduled(self):
        """True when its strength can differ between model calls."""
        return self.schedule is not None or self.uncond_factor != 1.0


@dataclass(frozen=True, eq=False)
class Diff:
    """A .diff (a weight's difference) or .diff_b (a bias's) of a Linear or conv layer, run beside it."""
    tensor: torch.Tensor
    bias: bool


@dataclass(frozen=True, eq=False)
class Adapter:
    module: object        # the adapted torch module (its `weight` is the LoRA key's target)
    adapter: object       # core's WeightAdapterBase (LoRA, LoHa, LoKr, OFT, BOFT, GLoRA), or a Diff
    offset: "tuple | None"  # (0, start, size): the output features it covers; None: all of them
    row: Row
    weight: float = 1.0   # the block multiplier on the row's strength


@dataclass(frozen=True)
class Applied:
    bypass: int   # adapters and Linear / conv differences run beside their layers
    sliced: int   # of those, on a slice of a fused weight
    merged: list  # keys of the other patches (a norm's .diff, set, another parameter's), merged into their weights
    missed: list  # keys applied neither way


class _Bypass:
    """One ModelPatcher's bypass adapters, in core's injection protocol (`inject(patcher)`,
    `eject(patcher)`), and its APPLY_MODEL wrapper (`apply_model`). The hooks are made at each inject
    and dropped at the eject, so patchers of one model (a loader's input and its output) share
    adapters but never a hook's state."""

    def __init__(self, adapters):
        self.adapters = adapters
        self.rows = tuple(dict.fromkeys(a.row for a in adapters if a.row.scheduled))
        self.hooks = []
        self.strengths = None  # {row: strength} of the model call running
        self.run = None        # the last run's sample_sigmas (its strengths printed once)

    def inject(self, patcher):
        hook, diff_hook = _hook_classes()
        self.hooks = [(diff_hook if isinstance(a.adapter, Diff) else hook)(a, self) for a in self.adapters]
        for h in self.hooks:
            h.inject()

    def eject(self, patcher):
        for h in reversed(self.hooks):
            h.eject()
        self.hooks = []

    def strength(self, adapter):
        """`adapter`'s strength in the model call running: a float, or a (batch,) tensor for an uncond factor."""
        row = adapter.row
        if not row.scheduled:
            return row.strength * adapter.weight
        if self.strengths is None:
            raise RuntimeError(f"{row.node}: {row.name} ran outside a sampler's model call, where its strength is not "
                               "known.")
        return self.strengths[row] * adapter.weight

    def apply_model(self, executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={},
                    **kwargs):
        """The APPLY_MODEL wrapper: each scheduled row's strength for this call, published while it runs."""
        run = transformer_options.get("sample_sigmas")
        run_sigmas = None if run is None else run.tolist()
        if run is not None and run is not self.run:
            self.run = run
            _print_run(self.rows, run_sigmas)
        sigma = float(t.reshape(-1)[0])
        chunks = transformer_options.get("cond_or_uncond")
        strengths = {row: _call_strength(row, sigma, run_sigmas, chunks, x.shape[0]) for row in self.rows}
        previous, self.strengths = self.strengths, strengths
        try:
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        finally:
            self.strengths = previous


def _call_strength(row, sigma, run_sigmas, chunks, batch):
    """`row`'s strength for a call at `sigma`: a float, or a (batch,) tensor when its uncond factor differs between
    the call's chunks."""
    strength = row.strength if row.schedule is None else float(row.schedule(sigma, run_sigmas))
    if not math.isfinite(strength):
        raise ValueError(f"{row.node}: {row.name}: the strength at sigma {sigma:g} is not a finite number.")
    if row.uncond_factor == 1.0 or strength == 0.0:
        return strength
    if not chunks:
        raise RuntimeError(f"{row.node}: {row.name}: uncond_factor needs the call's cond / uncond chunks, which this "
                           "model call does not give (it is not a sampler's).")
    factors = [row.uncond_factor if chunk == 1 else 1.0 for chunk in chunks]
    if len(set(factors)) == 1:
        return strength * factors[0]
    if batch % len(chunks):
        raise RuntimeError(f"{row.node}: {row.name}: a batch of {batch} is not {len(chunks)} equal chunks.")
    return torch.tensor(factors).repeat_interleave(batch // len(chunks)) * strength


def _print_run(rows, run_sigmas):
    """One console line per scheduled row: its strength at each step's sigma (the run's last sigma is its end)."""
    points = run_sigmas[:-1]
    for row in rows:
        if row.schedule is None:
            continue
        values = ", ".join(f"{row.schedule(s, run_sigmas):g}" for s in points)
        logging.info("[BCNodes] %s: %s: strength at steps 1-%d (sigma %s): %s", row.node, row.name, len(points),
                     ", ".join(f"{s:.3g}" for s in points), values)


def _zero(strength):
    return strength == 0.0 if isinstance(strength, float) else not bool((strength != 0).any())


def _scaled(part, strength):
    """`part` times a call's strength: a float, or a (batch,) tensor over the batch dimension. A module whose input
    folds k rows into each batch item ((batch * k, ...), as core's Krea 2 text fusion reshapes (b, l, n, d) to
    (b * l, n, d)) gets each item's strength on its k rows, batch-major as torch's reshape folds them."""
    if isinstance(strength, float):
        return part * strength
    rows, batch = part.shape[0], strength.shape[0]
    if rows % batch:
        raise RuntimeError(f"a module output of {rows} rows for a strength per chunk of a batch of {batch}: "
                           "uncond_factor needs module inputs with the batch first (or folded into the first "
                           "dimension, batch-major).")
    strength = strength.repeat_interleave(rows // batch) if rows != batch else strength
    return part * strength.to(part.device, part.dtype).view(-1, *([1] * (part.ndim - 1)))


@functools.cache
def _hook_classes():
    """(Hook, DiffHook): core's bypass hook with an output slice, a copy of its adapter and a strength per model
    call; and the hook of a Linear or conv layer's difference. Made on first use, as ComfyUI is imported here."""
    import comfy.model_management
    import torch.nn.functional as F
    from comfy.weight_adapter.base import WeightAdapterBase
    from comfy.weight_adapter.bypass import BypassForwardHook, get_module_type_info

    class Hook(BypassForwardHook):
        def __init__(self, entry, bypass):
            self.entry, self.bypass = entry, bypass
            # a constant row's strength is the adapter's multiplier, as in core's hook; a scheduled row runs at 1
            strength = 1.0 if entry.row.scheduled else entry.row.strength * entry.weight
            super().__init__(entry.module, copy.copy(entry.adapter), multiplier=strength)
            self.offset = entry.offset
            # the module's kind: the value core's __init__ above wrote into adapter.is_conv from this same call, read
            # here from the module because core's WeightAdapterBase does not declare is_conv
            self.out_dim = 1 if get_module_type_info(entry.module)["is_conv"] else -1

        def _slice(self, out):
            return out.narrow(self.out_dim, self.offset[1], self.offset[2])

        def _module_forward(self, x, *args, **kwargs):
            """The forward inject replaced (the module's, or an earlier hook's on a module with several adapters);
            eject clears it."""
            if self.original_forward is None:
                raise RuntimeError(f"bypass LoRA: the hook on a {type(self.module).__name__} ran after its eject.")
            return self.original_forward(x, *args, **kwargs)

        def _bypass_forward(self, x, *args, **kwargs):
            if self.entry.row.scheduled:
                out = self._module_forward(x, *args, **kwargs)
                strength = self.bypass.strength(self.entry)
                if not _zero(strength):
                    part = out if self.offset is None else self._slice(out)
                    part.add_(_scaled(self.adapter.h(x, part), strength))
                return out
            if self.offset is None:
                return super()._bypass_forward(x, *args, **kwargs)
            out = self._module_forward(x, *args, **kwargs)
            part = self._slice(out)
            if type(self.adapter).bypass_forward is WeightAdapterBase.bypass_forward:
                part.copy_(self.adapter.g(part + self.adapter.h(x, part)))
            else:  # an adapter with its own forward (GLoRA changes the input): the module's forward cut to the slice
                part.copy_(self.adapter.bypass_forward(self._sliced_forward, x, *args, **kwargs))
            return out

        def _sliced_forward(self, x, *args, **kwargs):
            return self._slice(self._module_forward(x, *args, **kwargs))

    conv = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}

    class DiffHook:
        """A .diff / .diff_b beside its Linear or conv layer: out += strength x (x . diff), or + strength x bias."""

        def __init__(self, entry, bypass):
            self.entry, self.bypass, self.module = entry, bypass, entry.module
            self.info = get_module_type_info(entry.module)
            self.tensor, self.original_forward = None, None

        def inject(self):
            dtype = getattr(self.module.weight, "dtype", None)
            dtype = dtype if dtype in (torch.float32, torch.float16, torch.bfloat16) else None
            self.tensor = self.entry.adapter.tensor.to(device=comfy.model_management.get_torch_device(), dtype=dtype)
            self.original_forward = self.module.forward
            self.original_force_forward = getattr(self.module, "comfy_force_forward", False)
            self.module.comfy_force_forward = True
            self.module.forward = self._forward

        def eject(self):
            self.module.forward = self.original_forward
            self.module.comfy_force_forward = self.original_force_forward
            self.tensor, self.original_forward = None, None

        def _forward(self, x, *args, **kwargs):
            if self.original_forward is None or self.tensor is None:
                raise RuntimeError(f"bypass LoRA: the difference on a {type(self.module).__name__} ran after its eject.")
            out = self.original_forward(x, *args, **kwargs)
            strength = self.bypass.strength(self.entry)
            if _zero(strength):
                return out
            info, offset = self.info, self.entry.offset
            part = out if offset is None else out.narrow(1 if info["is_conv"] else -1, offset[1], offset[2])
            if self.entry.adapter.bias:
                diff = self.tensor.to(part.dtype)
                diff = diff.view(-1, *([1] * info["conv_dim"])) if info["is_conv"] else diff
                diff = diff.expand_as(part)
            elif info["is_conv"]:
                diff = conv[info["conv_dim"]](x, self.tensor.to(x.dtype), None, info["stride"], info["padding"],
                                              info["dilation"], info["groups"])
            else:
                diff = F.linear(x, self.tensor.to(x.dtype))
            part.add_(_scaled(diff, strength))
            return out

    return Hook, DiffHook


def _parameter(model, key):
    """(the module, "weight" or "bias") whose parameter `key` names, or (None, None): another parameter, or no such
    module."""
    import comfy.utils

    for param in ("weight", "bias"):
        if key.endswith("." + param):
            try:
                module = comfy.utils.get_attr(model, key[:-len(param) - 1])
            except AttributeError:
                return None, None
            return (module, param) if getattr(module, param, None) is not None else (None, None)
    return None, None


def _beside(patch, module, param):
    """A patch that is not an adapter on a weight, as the Diff that runs it beside its layer: a .diff or .diff_b of a
    Linear or conv layer, not padded to another shape. None for any other patch (a norm's difference, a set weight,
    another parameter's patch, a padded difference)."""
    if not (isinstance(patch, tuple) and len(patch) == 2 and patch[0] == "diff" and module is not None):
        return None
    # torch's Linear / Conv, or a quantized layer of core's (comfy/ops.py mixed_precision_ops: a torch.nn.Module named
    # Linear), told by its class name as core's get_module_type_info tells a quantized conv
    name = type(module).__name__.lower()
    if not (isinstance(module, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d))
            or "linear" in name or "conv" in name):
        return None
    data = patch[1]
    if len(data) > 1 and isinstance(data[1], dict) and data[1].get("pad_weight"):
        return None
    return Diff(data[0], param == "bias")


def _unbesidable(row, key, patch, module):
    """The error for a scheduled row's patch that cannot run beside a layer, naming the key and what it is."""
    if isinstance(patch, tuple) and len(patch) == 2 and patch[0] == "diff":
        data = patch[1]
        padded = len(data) > 1 and isinstance(data[1], dict) and data[1].get("pad_weight")
        kind = ("padded difference" if padded else
                "difference" if module is None else f"difference on a {type(module).__name__}")
    else:
        kind = f"{patch[0]} patch" if isinstance(patch, tuple) else f"{type(patch).__name__} patch"
    return ValueError(f"{row.node}: {row.name}: the {kind} at {key} cannot run beside its layer, so its strength cannot "
                      "change during a run: load the LoRA with a constant strength.")


def _check_additive(row, key, adapter):
    """A scheduled row's adapter must add h(x) to the output: no output transform, no forward of its own."""
    from comfy.weight_adapter.base import WeightAdapterBase

    cls = type(adapter)
    if (cls.h is WeightAdapterBase.h or cls.g is not WeightAdapterBase.g
            or cls.bypass_forward is not WeightAdapterBase.bypass_forward):
        raise ValueError(f"{row.node}: {row.name}: the {cls.__name__} adapter at {key} transforms the output or runs "
                         "its own forward, so its strength cannot change during a run: load the LoRA with a constant "
                         "strength.")


def add_bypass(patcher, patches, row, weights=None):
    """Core's LoRA patches (`comfy.lora.load_lora`'s dict: a weight key, or (key, offset) for a
    slice, -> its patch) on `patcher`, a clone the caller owns, as `row`; `weights` gives a weight
    key's block multiplier (1 for a key it lacks). Every adapter on a module's weight, and every
    .diff / .diff_b of a Linear or conv layer, runs beside it, next to the adapters earlier loaders
    put on this model. A constant row merges every other patch (libs/lora_merge.merge) at its strength
    times the key's multiplier, as core's bypass loader merges them (an adapter on another parameter
    too: core merges it where bypass has no module to hook); a scheduled row refuses them."""
    from comfy.patcher_extension import WrappersMP
    from comfy.weight_adapter import WeightAdapterBase

    from .lora_merge import merge

    weights = weights or {}
    held = patcher.get_injections(INJECTION)
    adapters = list(held[0].adapters) if held else []
    regular = {}  # block multiplier -> {key: patch}
    added = sliced = 0
    for key, patch in patches.items():
        weight_key, offset = key if isinstance(key, tuple) else (key, None)
        weight = weights.get(weight_key, 1.0)
        module, param = _parameter(patcher.model, weight_key)
        if isinstance(patch, WeightAdapterBase) and param == "weight":
            if row.scheduled:
                _check_additive(row, weight_key, patch)
            adapters.append(Adapter(module, patch, offset, row, weight))
        elif (diff := _beside(patch, module, param)) is not None:
            adapters.append(Adapter(module, diff, offset, row, weight))
        elif row.scheduled:
            raise _unbesidable(row, weight_key, patch, module)
        else:
            regular.setdefault(weight, {})[key] = patch
            continue
        added += 1
        sliced += offset is not None
    # add_patches ejects and re-injects an injected patcher: it runs while the clone still holds its
    # input's injection object, whose hooks are the ones in the modules
    merged = set()
    for weight, group in regular.items():
        merged.update(merge(patcher, group, row.strength * weight, row.node, row.name))
    if added:
        bypass = _Bypass(adapters)
        patcher.set_injections(INJECTION, [bypass])
        patcher.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, WRAPPER)
        if bypass.rows:
            patcher.add_wrapper_with_key(WrappersMP.APPLY_MODEL, WRAPPER, bypass.apply_model)
    keys = [k for group in regular.values() for k in group]
    return Applied(added, sliced, [k for k in keys if k in merged], [k for k in keys if k not in merged])
