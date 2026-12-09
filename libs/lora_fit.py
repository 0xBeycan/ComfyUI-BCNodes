"""Whether each of core's LoRA patches fits the weight it goes on: the shape of what the patch adds (or sets) against
the model's live weight, a slice of a fused weight against that slice.

Core checks less. A LoRA's, LoHa's or LoKr's difference is reshaped to the weight's shape (`.reshape(weight.shape)`,
comfy/weight_adapter/*.py as of ComfyUI 0.47.0): a difference of another shape with as many elements (3072 x 3072
onto a 1536 x 6144 weight) is added scrambled, one with another number of elements is left out with an "ERROR lora"
line, a .diff of another shape with a "WARNING SHAPE MISMATCH" line, and the run reports success. In bypass mode the
adapter runs beside its layer and the sampler stops ("mat1 and mat2 shapes cannot be multiplied"). A LoRA whose keys
match a model's by name but whose shapes are another model's does that: the Qwen-Image Lightning LoRA on Krea 2,
whose to_q / to_k / to_v / to_out.0 core's Krea 2 key map points at wq / wk / wv / wo.

What each patch must fit, read from core's adapters (comfy/weight_adapter/*.py, comfy/lora.py):
- LoRA: up @ down is (out, in), a conv down's kernel and a Tucker mid's kernel folded into `in`: `out` is the weight's
  first dimension and `in` as many elements as its other dimensions. A reshape_weight (core's conversion of BFL's
  Flux control LoRAs) pads the weight to its shape first: the difference fits that shape, which widens the weight.
- LoHa: (w1a @ w1b) * (w2a @ w2b), or its CP form (t1, t2 carry the kernel), as LoRA.
- LoKr: kron(w1, w2), each factor whole or a product (w2 in CP form with t2), as LoRA.
- OFT / BOFT: the blocks turn the weight's rows: blocks x block size is the weight's first dimension.
- diff: the weight's shape; a padded one (pad_weight) widens it.
- set: the weight's shape, or one that widens it (core's conversion of MOSS-Image's control adapter widens its
  video_embedder).
A shape widens the weight when it has as many dimensions and none is smaller. GLoRA is not checked: which of its two
layouts core applies depends on the weight itself.

ComfyUI is imported inside the functions.
"""

import math

import torch


def misfits(model, patches):
    """[(key, the patch's shape, the weight's shape)] for each of `patches` (core's load_lora dict: a weight key, or
    (key, (dim, start, size)[, function]) for a slice, -> its patch) that does not fit `model`'s live weight (the
    BaseModel; a quantized weight's shape is its values' shape), in the dict's order; the weight's shape of a slice is
    the slice's. A key the model has no weight at is left to core's add_patches, which refuses it."""
    import comfy.utils

    found = []
    for key, patch in patches.items():
        weight_key, offset = (key, None) if isinstance(key, str) else (key[0], key[1])
        try:
            target = tuple(comfy.utils.get_attr(model, weight_key).shape)
        except AttributeError:
            continue
        if offset is not None:
            dim, _, size = offset
            target = target[:dim] + (size,) + target[dim + 1:]
        shape = _misfit(patch, target)
        if shape is not None:
            found.append((weight_key, shape, target))
    return found


def _misfit(patch, target):
    """The shape `patch` brings when it does not fit a weight of shape `target`, else None (also for a patch this does
    not check: GLoRA, a config patch, a type core adds later)."""
    from comfy.weight_adapter import BOFTAdapter, LoHaAdapter, LoKrAdapter, LoRAAdapter, OFTAdapter

    if isinstance(patch, LoRAAdapter):
        up, down, _, mid, _, reshape = patch.weights
        shape = (up.shape[0], *down.shape[1:]) if mid is None else (up.shape[0], down.shape[1], *mid.shape[2:])
        if reshape is not None:
            reshape = tuple(int(n) for n in reshape)
            return None if _widens(reshape, target) and _flat_fit(shape, reshape) else shape
        return None if _flat_fit(shape, target) else shape
    if isinstance(patch, LoHaAdapter):
        w1a, w1b, _, w2a, w2b, t1, t2, _ = patch.weights
        try:
            shape = tuple(torch.broadcast_shapes(_product(w1a, w1b, t1), _product(w2a, w2b, t2)))
        except RuntimeError:  # the two products do not multiply
            return _product(w1a, w1b, t1)
        return None if _flat_fit(shape, target) else shape
    if isinstance(patch, LoKrAdapter):
        w1, w2, _, w1_a, w1_b, w2_a, w2_b, t2, _ = patch.weights
        first = tuple(w1.shape) if w1 is not None else (w1_a.shape[0], w1_b.shape[1])
        second = tuple(w2.shape) if w2 is not None else _product(w2_a, w2_b, t2)
        if len(second) == 4:  # core gives w1 the kernel's two dimensions (unsqueeze(2) twice)
            first += (1, 1)
        # torch.kron: the factor with fewer dimensions gets leading ones, each dimension the product
        first, second = (1,) * (len(second) - len(first)) + first, (1,) * (len(first) - len(second)) + second
        shape = tuple(a * b for a, b in zip(first, second))
        return None if _flat_fit(shape, target) else shape
    if isinstance(patch, (OFTAdapter, BOFTAdapter)):
        blocks = patch.weights[0]
        return None if blocks.shape[-3] * blocks.shape[-1] == target[0] else tuple(blocks.shape)
    if isinstance(patch, tuple) and len(patch) == 2 and patch[0] in ("diff", "set"):
        data = patch[1]
        shape = tuple(data[0].shape)
        widens = patch[0] == "set" or (len(data) > 1 and isinstance(data[1], dict) and data[1].get("pad_weight"))
        return None if shape == target or (widens and _widens(shape, target)) else shape
    return None


def _product(a, b, t=None):
    """The shape of core's a @ b, or of its CP form with the core tensor `t` (einsum "i j k l, j r, i p -> p r k l")."""
    return (a.shape[0], b.shape[1]) if t is None else (a.shape[1], b.shape[1], *t.shape[2:])


def _flat_fit(shape, target):
    """True when a difference of `shape` reshapes onto a weight of `target` row for row: the same first dimension, and
    as many elements in the others (a conv kernel flattened into the input dimension, or kept)."""
    return shape[0] == target[0] and math.prod(shape[1:]) == math.prod(target[1:])


def _widens(shape, target):
    """True when `shape` has `target`'s dimensions, none smaller: the weight padded (or replaced) to it."""
    return len(shape) == len(target) and all(a >= b for a, b in zip(shape, target))
