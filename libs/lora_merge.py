"""LoRA patches merged into a model's weights so that every load mode merges them as core's full load does. The
pack's merge paths go through `merge`: Lora Loader (Key Fix) and each Power Lora Loader row (pipelines/lora.py),
Scheduled Lora Loader / Stack at a constant strength, the patches a constant bypass row merges (libs/bypass_lora.py),
the Krea 2 control LoRA (models/krea2/control.py), Krea 2 Control's and Krea 2 Sampler's LoRAs. Core's own LoRA
loaders and the LM LoRAs (libs/lm_lora.py, core's loader) are left as they are.

- Precision, which core's merge gets wrong as of ComfyUI 0.47.0 (Comfy-Org/ComfyUI issue #17690). Fully loaded, core
  sums a weight's patches at its LoRA compute dtype (model_management.lora_compute_dtype: float16 where the device runs
  it, else float32) and rounds the sum once into the weight's own dtype (ModelPatcher.patch_weight_to_device: to the
  nearest bfloat16 / float16 value, stochastically into float8 and quantized tensors). Under dynamic VRAM (core's
  default) and low-VRAM loading a weight is patched as it is cast for a layer's call (LowVramPatch), in the call's dtype
  (bfloat16 for most models): each patch is summed and rounded there, so a LoRA's change below half a bfloat16 step
  rounds away, patches that would add up to a step are each lost, and a float8 or quantized weight is requantized from a
  sum the LoRA is already gone from. Here a merge puts each weight's patches into one adapter, Merged, which core's
  patching calls as it calls any adapter. Given a weight coarser than the LoRA compute dtype, it sums its patches at
  that dtype (each LoRA's product in float32, as a full load makes it) and rounds the sum once into the weight it was
  given: to the nearest value when the model stores the weight in a float dtype (a full load's rounding); stochastically
  when it stores it in float8 or one of core's quantized tensors, so that core's requantization of the result keeps the
  LoRA's change on average, as a full load's requantization does (seeded by the key: every call gives the same weight).
  A merge onto a clone whose patch list for a weight ends with a Merged extends that one, so the pack's patches on a
  weight are summed and rounded once, as a full load sums them. Given a weight at the LoRA compute dtype or finer (a
  full load, or core summing there itself once #17690 is fixed, e.g. by PR #18101), Merged is core's own chain of its
  patches: the two never stack.
- Parameters of modules with child layers (Wan's blocks.N.modulation and head.modulation, where lightx2v's .diff_m
  differences go; Comfy-Org/ComfyUI issue #18184). Core's load walks only modules none of whose children hold
  parameters (ModelPatcher._load_list), so a patch on such a module's own parameter is accepted (add_patches) and left
  out when the model loads, with no warning. The pack does not apply it either (lightx2v reports its .diff_m differences
  have basically no effect on output): the merge adds it as any other patch, so a core that applies such patches (PR
  #18193 does) applies it once, and logs one console line per merge naming the first five.

ComfyUI is imported inside the functions.
"""

import functools
import logging
import math
import types
import uuid

import torch

from .lora_keys import first_names

CHUNK = 1 << 20  # elements per step of stochastic_round (the size of its temporaries)
# the stored dtypes a full load rounds a patched weight into to the nearest value; any other (float8, a quantized
# tensor) it rounds into stochastically
FLOATS = (torch.float64, torch.float32, torch.float16, torch.bfloat16)
_NO_SHAPE = types.SimpleNamespace(shape=None)  # the start of core's calculate_shape: None when no patch sets a shape


def merge(patcher, patches, strength, node, name):
    """`patches` (core's load_lora dict: a weight key, or (key, offset[, function]) for a slice, -> its patch) added
    onto `patcher`, a clone the caller made, at `strength`, in place; returns the keys a weight took, as core's
    add_patches does. Each weight's patches go into one Merged, or extend the Merged its patch list ends with; a
    "config" patch goes to add_patches as it is. Patches on parameters of modules with child layers, which ComfyUI
    0.47.0's load leaves out, get one console line naming the first five (`node`, `name`: the loader, the LoRA)."""
    config = {key: patch for key, patch in patches.items() if isinstance(patch, tuple) and patch[:1] == ("config",)}
    taken = list(patcher.add_patches(config, strength)) if config else []
    subs = {}  # weight key -> [(the key as given, core's patch tuple for it)]
    for key, patch in patches.items():
        if key in config:
            continue
        weight_key, offset, function = (key, None, None) if isinstance(key, str) else (key[0], key[1], key[2] if len(key) > 2 else None)
        subs.setdefault(weight_key, []).append((key, (strength, patch, 1.0, offset, function)))
    merged = _merged_class()
    extended, new = [], {}
    for weight_key, entries in subs.items():
        held = patcher.patches.get(weight_key, [])
        if held and _is_merged(held[-1]):
            old = held[-1][1]
            held[-1] = (1.0, merged(old.loaded_keys, (old.weights[0] + tuple(p for _, p in entries), old.weights[1])),
                        1.0, None, None)
            extended.append(weight_key)
        else:
            new[weight_key] = merged(set(), (tuple(p for _, p in entries), _stored_coarse(patcher.model, weight_key)))
    if extended:
        patcher.patches_uuid = uuid.uuid4()  # as add_patches marks a change: a loaded model patches again
    weights = set(extended) | set(patcher.add_patches(new, 1.0) if new else ())
    taken += [key for weight_key in subs if weight_key in weights for key, _ in subs[weight_key]]
    non_leaf = sorted(key for key in subs if key in weights and _non_leaf(patcher.model, key))
    if non_leaf:
        logging.info("[BCNodes] %s: %s: %d patches on parameters of modules with child layers (%s): ComfyUI 0.47.0 "
                     "leaves them out (core PR #18193 would apply them; lightx2v reports its .diff_m ones have basically "
                     "no effect on output)", node, name, len(non_leaf), first_names(non_leaf))
    return taken


def _is_merged(entry):
    """True for a patch-list entry a merge added: a Merged at strength 1, no model strength, offset or function."""
    return type(entry[1]) is _merged_class() and entry[0] == 1.0 and entry[2] == 1.0 and entry[3:] == (None, None)


def _stored_coarse(model, key):
    """True when the model stores `key`'s weight coarser than a float dtype (float8, one of core's quantized tensors),
    which a full load requantizes stochastically; False for a key the model has no weight at (add_patches refuses it)."""
    import comfy.model_patcher
    from comfy.quant_ops import QuantizedTensor

    try:
        weight = comfy.model_patcher.get_key_weight(model, key)[0]
    except AttributeError:
        return False
    return isinstance(weight, QuantizedTensor) or weight.dtype not in FLOATS


def stochastic_round(value, out, seed):
    """`value` (any float dtype) rounded into `out` (bfloat16 or float16, contiguous, `value`'s shape): each element to
    one of the two values of `out`'s dtype around it, the farther one with probability (distance to the nearer) /
    (step between them), so the element is kept on average; a generator seeded with `seed`, so one value and seed give
    one result. In steps of CHUNK elements, in float32."""
    info = torch.finfo(out.dtype)
    bits = round(-math.log2(info.eps))   # stored mantissa bits
    least = info.smallest_normal * info.eps  # the step below the normal range
    generator = torch.Generator(device=value.device)
    generator.manual_seed(seed)
    flat, target = value.reshape(-1), out.view(-1)
    for start in range(0, flat.numel(), CHUNK):
        part = flat[start:start + CHUNK].to(torch.float32, copy=True)  # worked on in place; `value` stays as it is
        # the step of `out`'s dtype at each element: 2^(e - 1 - bits) for |x| in [2^(e-1), 2^e) (frexp's exponent e)
        step = torch.ldexp(torch.ones_like(part), torch.frexp(part).exponent - (bits + 1)).clamp_(min=least)
        noise = torch.rand(part.shape, generator=generator, device=part.device)
        target[start:start + CHUNK] = part.div_(step).add_(noise).floor_().mul_(step)


@functools.cache
def _merged_class():
    """Merged, made on first use (ComfyUI is imported here)."""
    import comfy.lora
    import comfy.model_management
    import comfy.utils
    from comfy.weight_adapter.base import WeightAdapterBase

    class Merged(WeightAdapterBase):
        """One weight's patches from the pack's merges, as core's patch tuples (strength, patch, strength_model, offset,
        function), and whether the model stores the weight coarser than a float dtype: `weights` = (patches,
        stochastic). Core calls it with the weight it patches, as it calls an adapter, and rebuilds it as
        type(self)(loaded_keys, weights) with the tensors moved (comfy.lora.prefetch_prepared_value)."""

        name = "bcnodes_merged"

        def __init__(self, loaded_keys, weights):
            self.loaded_keys, self.weights = loaded_keys, weights

        def calculate_shape(self, key):
            """The shape a patch sets (a set weight or a padded difference of another shape), else None."""
            return comfy.lora.calculate_shape(self.weights[0], _NO_SHAPE, key)

        def calculate_weight(self, weight, key, strength, strength_model, offset, function,
                             intermediate_dtype=torch.float32, original_weight=None):
            """The patches on `weight` (core's calculate_weight on them), summed at the LoRA compute dtype and rounded
            once into `weight` when `weight` is coarser than it."""
            patches, stochastic = self.weights
            if strength != 1.0:
                patches = tuple((s * strength, *rest) for s, *rest in patches)
            compute = comfy.model_management.lora_compute_dtype(weight.device)
            if not weight.is_floating_point() or torch.finfo(weight.dtype).eps <= torch.finfo(compute).eps:
                return comfy.lora.calculate_weight(patches, weight, key, intermediate_dtype, original_weight)
            wide = comfy.lora.calculate_weight(patches, weight.to(compute), key, torch.float32, original_weight)
            if stochastic:
                stochastic_round(wide, weight, comfy.utils.string_to_seed(key))
            else:
                weight.copy_(wide)
            return weight

    return Merged


def _non_leaf(model, key):
    """True when `key` names a parameter of a module that has child modules holding parameters: core's load never walks
    such a module (ModelPatcher._load_list's test, by name), so it never applies a patch on its own parameters."""
    import comfy.utils

    path, _, param = key.rpartition(".")
    module = comfy.utils.get_attr(model, path) if path else model
    own = dict(module.named_parameters(recurse=False))
    return param in own and any(name not in own for name, _ in module.named_parameters())

