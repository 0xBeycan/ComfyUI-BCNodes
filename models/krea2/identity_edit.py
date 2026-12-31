"""In-context edit references for Krea 2 Identity Edit LoRAs, on core's Krea 2 model.

Derived from lbouaraba/comfyui-krea2edit v2.0.0 (https://github.com/lbouaraba/comfyui-krea2edit, commit 13ef60f),
Apache License, Version 2.0 (the license text is in THIRD_PARTY_NOTICES). Changed from the original: the model call
runs through core's own forward (the original rebuilt it in its wrapper), with the references after the target tokens
instead of before them; a reference-boost mask is cropped with its reference; reference latents in the conditioning
and a Krea 2 Ostris Edit kv_cache on the same model are errors (the original dropped the former); the references are
counted in core's memory estimate before sampling (the original left them out), and a latent side that is not a
multiple of the patch (padded differently from the original) is a warning at each sampler run; a reference's latents
are paired with the latents of the batch (the original paired them with the call's rows, which change with core's cond
/ uncond batching); a boost mask that selects no token is an error (the original boosted nothing).

The LoRA is trained on [text | references | target]: the VAE latents of the references as clean tokens beside the
noisy target, every token modulated by the current timestep, told apart by the RoPE positions alone (text at 0,
reference i on frame i = 1, 2, ..., the target on frame 0) and only the target's tokens out. Core's Krea 2 forward
appends reference latents after the target with its "index" reference method: frame i, the same timestep, the target
out. Attention sees every token with its position and nothing else of the order, and every other operation is per
token, so [text | target | references] gives the same target output (up to floating-point summation order); core's
own forward keeps the model's patches, wrappers, LoRAs, offloading and quantized weights as they are.

Edit, a DIFFUSION_MODEL wrapper, hands core the references of each call and, through that call's own options:
  - a post_input patch writing the references' positions: from 0 on the target's grid (core's), or for fit
    references (pixel path, fit mode: never resized to the target) stride 1 at the fractional centre offset; then each
    reference's placement (aligned, beside the canvas, one shared centre);
  - with a boost other than 1, an attn1 patch adding log(boost) to the target -> reference attention logits (the
    whole reference, or the region a mask gives on the last one), which multiplies that attention before
    normalisation.

Prepare, a PREPARE_SAMPLING wrapper, runs once at each sampler run's start: the references in core's memory estimate,
and the warning for a latent side core pads.
"""

import logging
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .edit import WRAPPER_KEY as OSTRIS_KV_CACHE_KEY
from .patched_calls import PatchingWrapper

WRAPPER_KEY = "bcnodes_krea2_identity_edit"
REF_METHOD = "index"  # core's: references on frames 1, 2, ..., modulated by the call's timestep
REF_POSITIONS = ["aligned (trained)", "beside (right of target)", "bag of features"]
FIT_MODES = ["fit", "crop (legacy)"]
CROP_TOL = 0.08  # fit: a source within 8 % of the target's aspect is centre-cropped to fill the target exactly
FULL = (0.0, 0.0, 1.0, 1.0)


@dataclass
class Reference:
    """One reference: its latent in the model's latent space (process_latent_in), and the part of its source it shows
    as (top, left, height, width) fractions of the source's height and width."""
    latent: torch.Tensor
    box: tuple = FULL


@dataclass
class Settings:
    """Edit's settings. sources: (latent height, width) -> [Reference], the references for a call; sizes: (latent
    height, width) -> [(h, w)], their latent sizes without making them. native: they are fit references (stride-1
    positions at the centre, never resized). The last reference takes position and boost, the others position_a and
    boost_a; mask (MASK) limits the last one's boost to a region of its source."""
    sources: object
    sizes: object
    native: bool
    position: str
    position_a: str
    boost: float
    boost_a: float
    mask: torch.Tensor | None = None


def centre_crop(height, width, target_h, target_w):
    """(y0, x0, h, w): the centre crop of a height x width source to the target's aspect."""
    s = max(target_h / height, target_w / width)
    ch, cw = min(height, int(round(target_h / s))), min(width, int(round(target_w / s)))
    return (height - ch) // 2, (width - cw) // 2, ch, cw


def pixel_plan(height, width, latent_h, latent_w, fit_mode):
    """A source image's crop (y0, x0, h, w) and resize (h, w) for a target latent of latent_h x latent_w: crop mode
    and a near-matched fit fill the target's pixels after a centre crop; a fit of another aspect is fitted inside,
    each side floored to 16 px (at most the target's), the source centre-cropped so the fitted side lands on that grid
    exactly."""
    px_h, px_w = latent_h * 8, latent_w * 8
    if fit_mode == "fit":
        sc = min(px_h / height, px_w / width)
        if height * sc >= px_h * (1 - CROP_TOL) and width * sc >= px_w * (1 - CROP_TOL):
            return centre_crop(height, width, px_h, px_w), (px_h, px_w)
        nh = min(max(16, int(height * sc) // 16 * 16), max(16, px_h // 16 * 16))
        nw = min(max(16, int(width * sc) // 16 * 16), max(16, px_w // 16 * 16))
        ch, cw = min(height, max(1, int(round(nh / sc)))), min(width, max(1, int(round(nw / sc))))
        return ((height - ch) // 2, (width - cw) // 2, ch, cw), (nh, nw)
    return centre_crop(height, width, px_h, px_w), (px_h, px_w)


def box_of(crop, height, width, outer=FULL):
    """The crop (y0, x0, h, w) of a height x width source as fractions, inside the box `outer` the source shows."""
    top, left, bh, bw = outer
    y0, x0, ch, cw = crop
    return top + bh * y0 / height, left + bw * x0 / width, bh * ch / height, bw * cw / width


def fit_latent(latent, box, height, width):
    """A reference latent (N, C, h, w) of another size than the target's height x width: centre-cropped to the
    target's aspect, then resized bilinearly (float32 out). -> (latent, the crop's box)."""
    sh, sw = latent.shape[-2:]
    crop = centre_crop(sh, sw, height, width)
    y0, x0, ch, cw = crop
    out = F.interpolate(latent[..., y0:y0 + ch, x0:x0 + cw].float(), size=(height, width), mode="bilinear")
    return out, box_of(crop, sh, sw, box)


def grid_ids(frame, grid_h, grid_w, offset_h=0.0, offset_w=0.0):
    """(grid_h x grid_w, 3) RoPE positions: the frame, then y and x from the offsets, stride 1."""
    ids = torch.zeros(grid_h, grid_w, 3, dtype=torch.float32)
    ids[..., 0] = frame
    ids[..., 1] = (torch.arange(grid_h, dtype=torch.float32) + offset_h)[:, None]
    ids[..., 2] = (torch.arange(grid_w, dtype=torch.float32) + offset_w)[None, :]
    return ids.reshape(grid_h * grid_w, 3)


def place(ids, positions, height, width):
    """Each reference's placement on the y / x axes (the frame axis kept): aligned as it is; beside: shifted right of
    the target and of the references placed beside before it, its layout kept; bag of features: every token at the
    target's centre."""
    out, x0 = [], float(width)
    for ref, position in zip(ids, positions):
        if position.startswith("aligned"):
            out.append(ref)
            continue
        ref = ref.clone()
        if position.startswith("beside"):
            ref[..., 2] = ref[..., 2] - ref[..., 2].min() + x0
            x0 = float(ref[..., 2].max()) + 1.0
        elif position.startswith("bag"):
            ref[..., 1] = (height - 1) / 2.0
            ref[..., 2] = (width - 1) / 2.0
        else:
            raise ValueError(f"Krea 2 Edit Model Patch: unknown reference position {position!r}; use one of "
                             f"{', '.join(REF_POSITIONS)}.")
        out.append(ref)
    return out


def reference_ids(grids, grid_h, grid_w, native, positions):
    """The positions of each reference's tokens (frame i for the i-th): from 0, or (native) stride 1 at the centre
    offset in the target's grid_h x grid_w; then placed."""
    ids = []
    for i, (gh, gw) in enumerate(grids, 1):
        offset = (max(0.0, (grid_h - gh) / 2), max(0.0, (grid_w - gw) / 2)) if native else (0.0, 0.0)
        ids.append(grid_ids(i, gh, gw, *offset))
    return place(ids, positions, grid_h, grid_w)


def boosted_columns(grid, box, mask):
    """A reference's token indices its boost applies to: all of them, or with a mask (in the reference's source
    pixels) the tokens whose area-averaged mask over the reference's box is above 1/2."""
    gh, gw = grid
    if mask is None:
        return torch.arange(gh * gw)
    m = mask[:1]
    if m.ndim == 2:
        m = m[None]
    mh, mw = m.shape[-2:]
    top, left, bh, bw = box
    y0, x0 = int(round(top * mh)), int(round(left * mw))
    y1, x1 = max(y0 + 1, int(round((top + bh) * mh))), max(x0 + 1, int(round((left + bw) * mw)))
    m = F.interpolate(m[None, :, y0:y1, x0:x1].float(), size=(gh, gw), mode="area")[0, 0]
    return torch.nonzero(m.reshape(-1) > 0.5, as_tuple=True)[0]


class Bias:
    """The attn1 patch of a boost: an additive (1, 1, L, L) bias, log(boost) on the target rows at each reference's
    boosted columns, built at the call's first block (the text is the sequence less the image tokens) and kept for
    the others. The sequence is core's [text | target | references]."""

    def __init__(self, boosts, columns, target, lengths):
        self.boosts, self.columns, self.target, self.lengths = boosts, columns, target, lengths
        self.bias = None

    def build(self, length, device, dtype):
        text = length - self.target - sum(self.lengths)
        bias = torch.zeros(1, 1, length, length, device=device, dtype=dtype)
        offset = text + self.target
        for boost, cols, n in zip(self.boosts, self.columns, self.lengths):
            if boost != 1.0:
                bias[:, :, text:text + self.target, offset + cols.to(device)] = math.log(max(boost, 1e-4))
            offset += n
        return bias

    def __call__(self, q, k, v, pe=None, attn_mask=None, extra_options=None):
        if self.bias is None:
            self.bias = self.build(q.shape[2], q.device, q.dtype)
        return {"attn_mask": self.bias if attn_mask is None else attn_mask + self.bias}


def call_sizes(sizes, native, height, width, patch):
    """The latent size (h, w) Edit hands core for each reference of `sizes` at a height x width latent: the target's
    padded size (fitted to it) unless native, its own otherwise; padded to the patch size."""
    def pad(n):
        return -(-n // patch) * patch

    return [(pad(h), pad(w)) if native else (pad(height), pad(width)) for h, w in sizes]


def to_frames(latent):
    """(B, C, T, H, W) -> (B x T, C, H, W), as core's Krea 2 forward; 4-D as it is."""
    if latent.ndim == 5:
        b, c, t, h, w = latent.shape
        return latent.reshape(b * t, c, h, w)
    return latent


class Edit(PatchingWrapper):
    """The DIFFUSION_MODEL wrapper: (executor, x, timesteps, context, attention_mask, ref_latents, transformer_options,
    **kwargs), as SingleStreamDiT.forward. Each call: the references for the call's latent size, fitted to the target's
    padded size (unless native), padded to the patch size (replicate), handed to core with the method "index"; the
    positions and the boost through patches on the call's own options. The call's rows are core's chunks
    (cond_or_uncond: cond, uncond, batched together when memory allows), each the whole latent batch: a reference with
    one latent per latent of the batch gives latent i its own in every chunk; one with another count gives every
    latent its first (a console line once per sampler run when it holds several; Prepare starts the run). A boost mask
    that selects no token of its reference is an error: the boost would change nothing."""

    def __init__(self, settings):
        self.settings = settings
        self.warned = False

    def adds_patches(self, ref_latents, transformer_options):
        return True

    def __call__(self, executor, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={},
                 **kwargs):
        from comfy.ldm.common_dit import pad_to_patch_size
        from comfy.patcher_extension import WrappersMP

        if ref_latents:
            raise ValueError("Krea 2 Edit Model Patch: the conditioning carries reference latents (ReferenceLatent, "
                             "Text Encode Krea 2 Ostris Edit); this patch takes its references from its own inputs. "
                             "Encode the prompt with Krea 2 Edit Grounded Encode or a plain text encode.")
        if transformer_options.get("wrappers", {}).get(WrappersMP.DIFFUSION_MODEL, {}).get(OSTRIS_KV_CACHE_KEY):
            raise ValueError("Krea 2 Edit Model Patch: the model also carries Krea 2 Ostris Edit Model Patch's "
                             "kv_cache, which is for ai-toolkit edit LoRAs; use one of the two patches.")
        s = self.settings
        patch = executor.class_obj.patch
        frames = x.shape[0] * (x.shape[2] if x.ndim == 5 else 1)
        chunks = len(transformer_options.get("cond_or_uncond") or [0])
        chunks = chunks if frames % chunks == 0 else 1
        height, width = x.shape[-2:]
        grid_h, grid_w = -(-height // patch), -(-width // patch)
        latents, grids, boxes = [], [], []
        for ref in s.sources(height, width):
            src, box = to_frames(ref.latent).to(x.device, x.dtype), ref.box
            if src.shape[0] == frames // chunks and src.shape[0] > 1:  # one per latent: the same in every chunk
                src = src.repeat(chunks, 1, 1, 1) if chunks > 1 else src
            else:  # one, or another count: its first for every row
                if src.shape[0] > 1 and not self.warned:
                    self.warned = True
                    logging.warning("[BCNodes] Krea 2 Edit Model Patch: a reference holds %d latents and the batch %d: "
                                    "every latent gets the reference's first. Give the reference one latent, or one per "
                                    "latent.", src.shape[0], frames // chunks)
                src = src[:1].expand(frames, *src.shape[1:])
            if not s.native and tuple(src.shape[-2:]) != (grid_h * patch, grid_w * patch):
                src, box = fit_latent(src, box, grid_h * patch, grid_w * patch)
                src = src.to(x.dtype)
            src = pad_to_patch_size(src, (patch, patch), padding_mode="replicate")
            latents.append(src)
            grids.append((src.shape[-2] // patch, src.shape[-1] // patch))
            boxes.append(box)
        n = len(latents)
        positions = [s.position_a] * (n - 1) + [s.position]
        boosts = [s.boost_a] * (n - 1) + [s.boost]
        target = grid_h * grid_w
        ids = torch.cat(reference_ids(grids, grid_h, grid_w, s.native, positions), dim=0)

        def place_references(args):
            img_ids = args["img_ids"]
            refs = ids.to(img_ids.device, img_ids.dtype)[None].expand(img_ids.shape[0], -1, -1)
            args["img_ids"] = torch.cat((img_ids[:, :target], refs), dim=1)
            return args

        patches = dict(transformer_options.get("patches", {}))
        patches["post_input"] = [*patches.get("post_input", []), place_references]
        if any(b != 1.0 for b in boosts):
            columns = [boosted_columns(g, b, s.mask if i == n - 1 else None)
                       for i, (g, b) in enumerate(zip(grids, boxes))]
            if s.boost != 1.0 and columns[-1].numel() == 0:
                raise ValueError("Krea 2 Edit Model Patch: ref_boost_mask selects no token of the last reference: its "
                                 "region is empty, covers no token by more than half, or is outside the part of the "
                                 "source the reference shows (top {:.2f}, left {:.2f}, height {:.2f}, width {:.2f} of "
                                 "the source), so ref_boost {:g} would change nothing. Move or grow the mask, or "
                                 "change fit_mode.".format(*boxes[-1], s.boost))
            patches["attn1_patch"] = [*patches.get("attn1_patch", []),
                                      Bias(boosts, columns, target, [gh * gw for gh, gw in grids])]
        options = {**transformer_options, "patches": patches}
        return executor(x, timesteps, context, attention_mask, latents, options,
                        **{**kwargs, "ref_latents_method": REF_METHOD})


class Prepare:
    """The PREPARE_SAMPLING wrapper: (executor, model, noise_shape, conds, ...), as core's prepare_sampling, once at the
    start of each sampler run, before core loads the model. Built on the model's Edit, which it lets warn again in
    this run (the Edit lives in the patched model ComfyUI caches, so a run queued again reuses it).

    - A latent side that is not a multiple of the patch (an output side not a multiple of 16 px): a warning. Core pads
      the target by wrapping around, the original by repeating the edge, and the padded row or column is attended to
      by every token, so the output differs from the original's.
    - Core's memory estimate (comfy/sampler_helpers.py estimate_memory) counts the noisy latent and the conditioning's
      reference latents, not the references Edit adds inside each model call. While the executor runs, the model's
      memory_required counts them too, as Krea 2 counts its "ref_latents": each reference's latent at the size Edit
      hands core, once per latent of the estimate's batch (as the noisy latent is counted), so partial loading is
      decided for the sequence the model runs. The override is the model's own attribute for that call only; the one
      before it (none, or another pack's) is put back when the executor returns or raises."""

    def __init__(self, edit):
        self.edit = edit
        self.settings = edit.settings

    def __call__(self, executor, model, noise_shape, conds, *args, **kwargs):
        s, real = self.settings, model.model
        self.edit.warned = False
        patch = real.diffusion_model.patch
        height, width = noise_shape[-2:]
        if height % patch or width % patch:
            logging.warning("[BCNodes] Krea 2 Edit Model Patch: the output is %dx%d px, a side not a multiple of %d "
                            "px: core pads that side of the latent by wrapping around where the original node repeats "
                            "the edge, so the output differs from the original's. Round the size to a multiple of %d "
                            "px.",
                            width * 8, height * 8, patch * 8, patch * 8)
        refs = call_sizes(s.sizes(height, width), s.native, height, width, patch)
        before = real.__dict__.get("memory_required")
        estimate = real.memory_required

        def memory_required(input_shape, cond_shapes={}):
            latents = input_shape[0] * math.prod(input_shape[2:-2])
            added = [[latents, input_shape[1], h, w] for h, w in refs]
            return estimate(input_shape, {**cond_shapes, "ref_latents": [*cond_shapes.get("ref_latents", []), *added]})

        real.memory_required = memory_required
        try:
            return executor(model, noise_shape, conds, *args, **kwargs)
        finally:
            if before is None:
                del real.memory_required
            else:
                real.memory_required = before
