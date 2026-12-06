"""Kandinsky Image Upscale: Kandinsky ImageSR 2.0 (kandinskylab) on each image of an IMAGE batch, as the official
pipeline runs one image (kandinskylab/kandinsky-image-sr, src/kandinsky_image_sr/pipeline.py,
KandinskyImageSRPipeline.__call__ with one tile per transformer call, as its baked bundle requires):

  1. the image as float32 (libs/image.float_frame), NaN or inf refused, clamped to 0..1, replicate-padded to one LQ
     tile (the 1024 px output tile / scale) when smaller, and cut into LQ tiles int(lq x (1 - overlap)) apart, the
     last one flush with the edge (models/kandinsky_imagesr/tiling.py);
  2. each tile bicubic-resized to 1024 px (align_corners False; at x1 as it is), clamped, encoded by core's VAE (the
     posterior's mode, which core's encode returns) and scaled by 0.3611, no shift;
  3. one transformer call per tile at the creativity's baked timestep t gives the velocity v; the latent becomes
     lq - t v;
  4. each latent divided by 0.3611 and decoded by core's VAE ((x + 1) / 2 clamped to 0..1, as the official
     clamp(-1, 1) then (x + 1) / 2), weighted by its boundary-aware Hann window and added up; the sum divided by
     the summed windows and cropped to the input's size x scale. At overlap 0 the tiles abut; the official windows
     leave black seams there, this node weights a side without overlap flat (models/kandinsky_imagesr/tiling.py).

The tiles of one image go through each step together (every encode, then every transformer call, then every
decode), so ComfyUI swaps the VAE and the transformer at most twice per image, not per tile; between the steps the
latents wait on ComfyUI's intermediate device (1 MiB per tile). The blend runs on the CPU, into the output frame
itself when the output is float32, else into one float32 frame of the output's size that is then rounded into it.

attention "comfyui" runs core's attention as ComfyUI was started; "sage" the pack's SageAttention kernel as Patch
Sage Attention applies it with its defaults (mode auto, qk_quant auto, nan_guard on, triton_cache on: TRITON_CACHE_DIR
when set, else user/BCNodes/triton_cache, libs/sage_attention.triton_cache_folder): a
libs/sage_attention.SageOverride as the transformer's optimized_attention_override, its nan_guard sums checked once
per transformer call (SageOverride.apply_model), its kernel line and call counts logged at the run's start and end.
"""

import logging

import torch
import torch.nn.functional as F

from ..libs.image import float_frame, output_dtype
from ..models.kandinsky_imagesr import config, loader, tiling, weights

PREFIX = "[BCNodes] Kandinsky Image Upscale:"
ATTENTION = ("comfyui", "sage")
# Output rows divided by the blend weights at a time: the weights of a band, never the whole map.
BAND_ROWS = 1024


def upscale(image, model, vae, factor, creativity, overlap, attention):
    """`image` (B, H, W, 3) in 0..1 -> (B, H x factor, W x factor, 3) on the CPU, in the input's dtype when half
    precision (libs/image.output_dtype), float32 otherwise. `model` and `vae`: file names in ComfyUI's
    diffusion_models and vae folders (the defaults downloaded when missing); factor 1, 2 or 4; creativity 0..8;
    overlap in [0, 1); attention one of ATTENTION."""
    import comfy.model_management as mm
    import comfy.utils

    if image.shape[-1] != 3:
        raise ValueError(f"Kandinsky Image Upscale takes RGB images; this one has {image.shape[-1]} channels: drop the "
                         f"alpha channel first.")
    t = config.timestep(factor, creativity)
    device = mm.get_torch_device()
    _check_device(device)
    override = _sage(device) if attention == "sage" else None
    dit = loader.dit(weights.path(weights.MODEL_FOLDER, model))
    index = config.timestep_index(dit.model.baked_timesteps, t)
    batch, height, width = image.shape[:3]
    tiles = tiling.plan(height, width, factor, overlap, dit.model.baked_latent_size * config.VAE_FACTOR)
    first_stage = loader.vae(weights.path(weights.VAE_FOLDER, vae))

    cells = len(tiles.cells)
    logging.info("%s x%d, creativity %d (timestep %g), %d tile(s) per image, overlap %g, attention %s", PREFIX, factor,
                 creativity, t, cells, overlap, attention)
    latent = dit.model.baked_latent_size
    latents = torch.empty((cells, first_stage.latent_channels, latent, latent), device=mm.intermediate_device())
    out = torch.empty((batch, height * factor, width * factor, 3), dtype=output_dtype(image))
    blend = None if out.dtype == torch.float32 else torch.empty(out.shape[1:])
    options = {} if override is None else {"optimized_attention_override": override}
    progress = comfy.utils.ProgressBar(batch * cells * 3)
    if override is not None:
        override.start_run()
    try:
        for i in range(batch):
            _encode(first_stage, _padded(image[i], tiles.lq_tile, i), tiles, latents, progress)
            mm.load_models_gpu([dit])
            _predict(dit, latents, t, index, options, override, progress)
            frame = out[i] if blend is None else blend
            _blend(first_stage, latents, tiles, frame, progress)
            if blend is not None:
                out[i].copy_(blend)
    finally:
        if override is not None:
            override.end_run()
    return out


def _check_device(device):
    """The official model runs on CUDA with native bfloat16 only."""
    if device.type != "cuda":
        raise RuntimeError(f"Kandinsky Image Upscale needs a CUDA GPU with bfloat16 (NVIDIA Ampere or newer); ComfyUI "
                           f"runs on {device}: run it on such a GPU.")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"Kandinsky Image Upscale needs native bfloat16, which {torch.cuda.get_device_name(device)} "
                           f"lacks: run it on an NVIDIA Ampere or newer GPU.")


def _sage(device):
    """Patch Sage Attention's override with its defaults; RuntimeError, with how to fix it, when the kernel cannot
    run here."""
    from ..libs.sage_attention import SageOverride, checked, triton_cache_folder

    return SageOverride(checked("auto", "auto", device, triton_cache_folder()), None, nan_guard=True, verbose=False)


def _padded(frame, lq_tile, i):
    """Image `i` (H, W, 3) as the official image_to_tensor and pad_to_min_tile give it: (1, 3, H', W') float32 in
    0..1, replicate-padded to at least lq_tile on each side."""
    x = float_frame(frame)
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"image {i} of the batch holds NaN or infinity: fix the node that made it.")
    return tiling.pad_to_min_tile(x.clamp(0.0, 1.0).movedim(-1, 0).unsqueeze(0), lq_tile)[0]


def _encode(first_stage, padded, tiles, latents, progress):
    """Each tile's scaled latent into `latents`, row by row."""
    import comfy.model_management as mm

    for k, (row, col) in enumerate(tiles.cells):
        mm.throw_exception_if_processing_interrupted()
        top, left = tiles.tops[row], tiles.lefts[col]
        pixels = padded[:, :, top:top + tiles.lq_tile, left:left + tiles.lq_tile]
        if tiles.factor != 1:
            pixels = F.interpolate(pixels, size=(tiles.tile, tiles.tile), mode="bicubic", align_corners=False)
        encoded = first_stage.encode(pixels.clamp(0.0, 1.0).movedim(1, -1))
        latents[k] = encoded[0].float() * config.VAE_SCALING_FACTOR
        progress.update(1)


def _predict(dit, latents, t, index, options, override, progress):
    """Each latent lq replaced by (lq - t v) / 0.3611, the decoder's input: v from one transformer call in bfloat16
    (through the Sage override's nan_guard check when it runs)."""
    import comfy.model_management as mm

    model = dit.model
    for k in range(latents.shape[0]):
        mm.throw_exception_if_processing_interrupted()
        lq = latents[k:k + 1].to(dit.load_device)
        x = lq.unsqueeze(2).to(loader.COMPUTE_DTYPE)
        if override is None:
            velocity = model(x, index, transformer_options=options)
        else:
            velocity = override.apply_model(model, x, index, transformer_options=options)
        corrected = lq - t * velocity.squeeze(2).float()
        latents[k:k + 1].copy_(corrected / config.VAE_SCALING_FACTOR)
        progress.update(1)


def _blend(first_stage, latents, tiles, frame, progress):
    """The decoded tiles window-weighted into `frame` (H x factor, W x factor, 3) float32 on the CPU, the parts past
    it (the padding) left out, then divided by the summed windows (tiles.rows x tiles.cols, positive at every
    pixel, so no floor), a band of rows at a time."""
    import comfy.model_management as mm

    frame.zero_()
    height, width = frame.shape[:2]
    for k, (row, col) in enumerate(tiles.cells):
        mm.throw_exception_if_processing_interrupted()
        decoded = first_stage.decode(latents[k:k + 1])[0].to(frame.device, torch.float32)
        top, left = tiles.tops[row] * tiles.factor, tiles.lefts[col] * tiles.factor
        h, w = min(tiles.tile, height - top), min(tiles.tile, width - left)
        frame[top:top + h, left:left + w].addcmul_(decoded[:h, :w], tiles.window(row, col)[:h, :w, None])
        progress.update(1)
    for start in range(0, height, BAND_ROWS):
        rows = tiles.rows[start:start + BAND_ROWS]
        frame[start:start + BAND_ROWS].div_((rows[:, None] * tiles.cols[None, :]).unsqueeze(-1))
