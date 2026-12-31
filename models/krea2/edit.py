"""Reference images for Krea 2 edit LoRAs trained with ai-toolkit's kv_cache model kwarg, on core's Krea 2 model.
Derived from ostris/ComfyUI-Krea2-Ostris-Edit, Copyright (c) 2026 Ostris, LLC, MIT License (the license text is in
THIRD_PARTY_NOTICES).

Without kv_cache core's model does the work itself: reference latents with the reference method index_timestep_zero
are appended to the image tokens (RoPE axis-0 index 1, 2, 3 ..., each its own y / x grid from 0) and modulated at
timestep 0 (comfy.ldm.krea2.model). REF_METHOD is that method.

With kv_cache the reference tokens attend only to each other, so their keys and values in every block are the same at
every step: one reference-only pass at timestep 0 records each block's keys and values after RoPE (precompute), and
every denoising call runs core's own forward without the references, each block's attention given those keys and
values as extra keys (Append). Both go through core's attn1_patch hook, which hands the patch q, k, v before RoPE: the
patch applies RoPE itself and returns pe None, so core's attention runs as it does (grouped heads, the attention
override, the output patches). RefKV, a DIFFUSION_MODEL wrapper, does this for a call with reference latents; Reset, an
OUTER_SAMPLE wrapper, empties the cache when a run starts and when it ends, so a LoRA or weight change between runs
never meets an old cache and the cache is not held after the run. The cache is keyed by the references' content and
the batch size (cond and uncond with other references keep their own).

RefKV's `keep`: the first `keep` references are left to core's own pass (they attend to the whole sequence, RoPE
index 1 .. keep), for a LoRA trained without kv_cache sharing the call with one trained with it (Krea 2 Sampler: the
style image beside the pose map); the rest are cached, RoPE index keep + 1, ...
"""

import torch

from .patched_calls import PatchingWrapper, remove
from .patched_calls import put_on as put_wrapper_on

REF_METHOD = "index_timestep_zero"
WRAPPER_KEY = "bcnodes_krea2_ref_kv_cache"


def _roped(q, k, pe):
    from comfy.ldm.flux.math import apply_rope

    return apply_rope(q, k, pe) if pe is not None else (q, k)


class Capture:
    """attn1_patch of the reference-only pass: RoPE applied here, the keys and values kept (before the grouped
    heads are repeated)."""

    def __init__(self):
        self.kv = None

    def __call__(self, q, k, v, pe=None, attn_mask=None, extra_options=None):
        q, k = _roped(q, k, pe)
        self.kv = (k, v)
        return {"q": q, "k": k, "v": v, "pe": None}


class Append:
    """attn1_patch of a denoising call: RoPE applied here, then each block's cached reference keys and values after
    its own."""

    def __init__(self, kv):
        self.kv = kv

    # extra_options is required: the cache is per block (its block_index), and core's Krea 2 attention always passes it
    def __call__(self, q, k, v, pe=None, attn_mask=None, *, extra_options: dict):
        q, k = _roped(q, k, pe)
        ref_k, ref_v = self.kv[extra_options["block_index"]]
        return {"q": q, "k": torch.cat((k, ref_k.to(k.dtype)), dim=2), "v": torch.cat((v, ref_v.to(v.dtype)), dim=2),
                "pe": None}


def _with_patch(transformer_options, patch):
    options = transformer_options.copy()
    patches = dict(options.get("patches", {}))
    patches["attn1_patch"] = [*patches.get("attn1_patch", []), patch]
    options["patches"] = patches
    return options


def precompute(dit, x, timesteps, ref_latents, transformer_options, first_index=1):
    """Each block's (keys, values) of the reference tokens alone at timestep 0: the references as core packs them
    (its process_img, index first_index, first_index + 1, ...), repeated to the call's batch, through core's blocks."""
    import comfy.utils
    from comfy.ldm.flux.layers import timestep_embedding

    batch = x.shape[0] * (x.shape[2] if x.ndim == 5 else 1)
    tokens, positions = [], []
    for index, ref in enumerate(ref_latents, first_index):
        if ref.ndim == 5:
            ref = ref.reshape(ref.shape[0] * ref.shape[2], ref.shape[1], *ref.shape[-2:])
        ref = comfy.utils.repeat_to_batch_size(ref.to(x.device, x.dtype), batch)
        tok, pos, _, _ = dit.process_img(ref, index=index)
        tokens.append(tok)
        positions.append(pos)
    h = dit.first(torch.cat(tokens, dim=1))
    t0 = dit.tmlp(timestep_embedding(torch.zeros_like(timesteps), dit.tdim).unsqueeze(1).to(h.dtype))
    vec, freqs = dit.tproj(t0), dit.pe_embedder(torch.cat(positions, dim=1))
    options = {k: v for k, v in transformer_options.items() if k != "patches"}
    kv = []
    for i, block in enumerate(dit.blocks):
        capture = Capture()
        h = block(h, vec, freqs, None, transformer_options={**_with_patch(options, capture), "block_index": i})
        kv.append(capture.kv)
    return kv


def fingerprint(ref_latents, batch):
    """The cache key: the batch size and each reference's shape and two sums (core rebuilds the reference tensors
    for every step, so they are not the same objects)."""
    key = [batch]
    for ref in ref_latents:
        r = ref.float()
        key.append((tuple(ref.shape), float(r.sum()), float(r.square().sum())))
    return tuple(key)


class Cache:
    """The cached keys and values of one patched model, by device and fingerprint: core's multi-GPU sampling runs the
    same wrappers on each device's thread, each with its own copy of the model."""

    def __init__(self):
        self.kv = {}


class RefKV(PatchingWrapper):
    """The DIFFUSION_MODEL wrapper: (executor, x, timesteps, context, attention_mask, ref_latents, transformer_options,
    **kwargs), as SingleStreamDiT.forward. A call with reference latents runs without the cached ones (all but the
    first `keep`; a negative `keep`: the last -keep), their keys and values appended in every block; the others go to
    core's own pass. With a `window` (libs/step_window.Window), a call outside its steps runs as it is."""

    def __init__(self, cache, keep=0, window=None):
        self.cache, self.keep, self.window = cache, keep, window

    def split(self, ref_latents, transformer_options):
        """A call's references as (core's own pass's, the cached ones), the latter empty when there are none or the call
        is outside the window."""
        refs = list(ref_latents or ())
        keep = self.keep if self.keep >= 0 else max(0, len(refs) + self.keep)
        if refs[keep:] and self.window is not None:
            from ...libs.step_window import call_sigmas

            if not self.window.on(*call_sigmas(transformer_options)):
                return refs, []
        return refs[:keep], refs[keep:]

    def adds_patches(self, ref_latents, transformer_options):
        return bool(self.split(ref_latents, transformer_options)[1])

    def __call__(self, executor, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={},
                 **kwargs):
        joint, cached = self.split(ref_latents, transformer_options)
        if not cached:
            return executor(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)
        key = (x.device, *fingerprint(cached, x.shape[0] * (x.shape[2] if x.ndim == 5 else 1)))
        kv = self.cache.kv.get(key)
        if kv is None:
            kv = self.cache.kv[key] = precompute(executor.class_obj, x, timesteps, cached, transformer_options,
                                                 len(joint) + 1)
        return executor(x, timesteps, context, attention_mask, joint or None,
                        _with_patch(transformer_options, Append(kv)), **kwargs)


def put_on(patcher, kv_cache, keep=0, window=None):
    """Krea 2 Ostris Edit Model Patch's work on `patcher`, a clone the caller made, in place: core's reference method
    REF_METHOD as the model's default, and with `kv_cache` the RefKV (its `keep` and `window`) and Reset wrappers (any
    earlier ones of this patch removed). Krea 2 Ostris Edit Model Patch, Krea 2 Control and Krea 2 Sampler (pose)."""
    from comfy.patcher_extension import WrappersMP

    patcher.add_object_patch("diffusion_model.default_ref_method", REF_METHOD)
    remove(patcher, WRAPPER_KEY)
    patcher.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, WRAPPER_KEY)
    if kv_cache:
        cache = Cache()
        put_wrapper_on(patcher, WRAPPER_KEY, RefKV(cache, keep, window))
        patcher.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, WRAPPER_KEY, Reset(cache))


class Reset:
    """The OUTER_SAMPLE wrapper: the cache emptied when a sampler run starts and when it ends, also on error."""

    def __init__(self, cache):
        self.cache = cache

    def __call__(self, executor, *args, **kwargs):
        self.cache.kv.clear()
        try:
            return executor(*args, **kwargs)
        finally:
            self.cache.kv.clear()
