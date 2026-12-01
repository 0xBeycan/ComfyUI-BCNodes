"""The SeedVR2 VAE: its latent channels, its working set (core's figures), the check that a VAE is the
SeedVR2 one, the tiling a tile_size runs (0, auto: the one computing the least that fits the card), where
the causal caches stay, and the VRAM room made before it runs."""

import logging

import torch

from .tiling import spans

LATENT_CHANNELS = 16
# What the driver never hands out with no model loaded (the CUDA context, the libraries' handles): an RTX
# 5090 had 30.7 of its 31.36 GiB free with every model unloaded. tile_size 0 (auto) fits the working set
# into the card's total less this.
CONTEXT_BYTES = 768 * 2 ** 20
TILE_STEP = 32  # the tile_size widget's step; an auto tile's sides are values it could hold
MIN_TILE = 64  # the tile_size widget's smallest tile


def working_set(kind, dtype):
    """(fixed, per_pixel): the bytes a SeedVR2 VAE pass ("encode" or "decode") in `dtype` needs, a fixed part plus
    a part per pixel of its largest frame tile, with the causal caches in host memory. These are core's own
    figures (comfy/ldm/seedvr/constants.py, fitted on an RTX 5090 under cudaMallocAsync for the fp16 channels-last
    path, times core's eager factor for another dtype), the ones core's VAE Encode / Decode size with. The figures
    this pack had measured on core 0.37's VAE were 5-6x what 0.44's VAE uses: a 1088x1920 frame was cut into 2 and
    3 tiles that ran at 4.2-4.6 GiB."""
    from comfy.ldm.seedvr import constants
    from comfy.ldm.seedvr.vae import _eager_factor

    if kind == "encode":
        fixed, per_pixel, eager = (constants.SEEDVR2_ENCODE_FIXED_BYTES, constants.SEEDVR2_ENCODE_BYTES_PER_PIXEL,
                                   constants.SEEDVR2_EAGER_ENCODE_FACTOR)
    else:
        fixed, per_pixel, eager = (constants.SEEDVR2_DECODE_FIXED_BYTES, constants.SEEDVR2_DECODE_BYTES_PER_FRAME_PIXEL,
                                   constants.SEEDVR2_EAGER_DECODE_FACTOR)
    factor = _eager_factor(dtype, eager)
    return int(fixed * factor), int(per_pixel * factor)


def vram_budget(device):
    """The card's total less CONTEXT_BYTES: what a VAE pass may take once make_room_for_vae has unloaded the rest."""
    import comfy.model_management as mm

    return mm.get_total_memory(device) - CONTEXT_BYTES


def cache_placement(fixed, per_pixel, tile_pixels, dtype, device, label):
    """(the VRAM to make room for, whether the causal caches stay on the GPU) for a pass over tiles of `tile_pixels`.

    Core 0.44 parks the caches in pinned host memory whenever it can pin them (vae.py _offload_caches_for), and every
    slice then copies them over PCIe: at 1088x1920 on an RTX 5090 the decode ran 0.54 s per frame against 0.34 with
    the caches on the GPU (the encode 0.24 against 0.15), the output identical, for about 8 GiB more VRAM. They stay
    on the GPU when the working set with them (core's cache bytes per pixel on top) fits vram_budget, on the fp16
    path that figure is fitted on; otherwise core's choice stands."""
    from comfy.ldm.seedvr.constants import SEEDVR2_CACHE_BYTES_PER_FRAME_PIXEL

    budget = vram_budget(device)
    with_caches = fixed + (per_pixel + SEEDVR2_CACHE_BYTES_PER_FRAME_PIXEL) * tile_pixels
    on_gpu = dtype == torch.float16 and with_caches <= budget
    logging.info("%s: causal caches %s (%.1f GiB with them on the GPU, %.1f GiB budget)", label,
                 "on the GPU" if on_gpu else "where core puts them", with_caches / 2 ** 30, budget / 2 ** 30)
    return (with_caches if on_gpu else fixed + per_pixel * tile_pixels), on_gpu


def vae_model(vae):
    model = getattr(vae, "first_stage_model", None)
    if type(model).__name__ != "VideoAutoencoderKLWrapper":
        raise ValueError(f"SeedVR2 VAE Encode/Decode: needs the SeedVR2 VAE, got {type(model).__name__}")
    return model


def _free_vram(device):
    """Free VRAM in bytes as the driver reports it, after handing cached blocks back.

    ComfyUI's get_free_memory adds `reserved - active` from torch.cuda.memory_stats,
    and under the cudaMallocAsync backend (ComfyUI's default on CUDA) `active` stays
    0, so everything the pool holds — live model weights included — reads as free.
    After a trim, mem_get_info is honest under both allocators."""
    import comfy.model_management as mm

    mm.soft_empty_cache()
    if device.type == "cuda":
        return torch.cuda.mem_get_info(device)[0]
    return mm.get_free_memory(device)


def tile_for(tile_size, height, width, overlap, axis, cell, fixed, per_pixel, device, label):
    """The tiling a VAE flow runs: ((rows, overlap), (columns, overlap)) in its grid's cells (`cell` pixels
    a side: 1 for the encoder, 8 for the decoder's latent) on a `height` x `width` pixel frame.

    A typed `tile_size` is the same on both axes, its overlap cut by `axis` (tiling.encode_axis /
    decode_axis), as before. 0 (auto) picks the tile sides (multiples of TILE_STEP) that compute the fewest
    pixels (every tile in full, overlaps counted again) with a working set, `fixed` + `per_pixel` x the
    largest tile's pixels, inside the card's total less CONTEXT_BYTES; then the fewest tiles, then the
    smallest working set. The overlap stays the one given: a side that does not cover the frame is at least
    twice it. Without such a tiling, the largest square tile that fits, as a typed one would run."""
    if tile_size != 0:
        square = axis(tile_size, overlap)
        return square, square
    budget = vram_budget(device)

    def sides(length):
        """Per tile count along an axis of `length` pixels, the smallest side with that count:
        (side, count, pixels its tiles cover together, pixels of its largest tile)."""
        best = {}
        for side in range(max(MIN_TILE, -(-length // TILE_STEP) * TILE_STEP), MIN_TILE - 1, -TILE_STEP):
            if side < length and side < 2 * overlap:
                break
            row = spans(length // cell, side // cell, overlap // cell)
            best[len(row)] = (side, len(row), sum(end - start for start, end in row) * cell, min(length // cell, side // cell) * cell)
        return best.values()

    chosen = None
    for rows in sides(height):
        for cols in sides(width):
            working_set = fixed + per_pixel * rows[3] * cols[3]
            key = (rows[2] * cols[2], rows[1] * cols[1], working_set)
            if working_set <= budget and (chosen is None or key < chosen[0]):
                chosen = (key, rows, cols)
    if chosen is not None:
        (computed, count, working_set), rows, cols = chosen
        logging.info("%s: tile_size auto -> %dx%d (%d x %d tiles on a %dx%d frame, %.2f Mpx computed, %.1f GiB of %.1f GiB)",
                     label, cols[0], rows[0], cols[1], rows[1], width, height, computed / 1e6, working_set / 2 ** 30, budget / 2 ** 30)
        return (rows[0] // cell, overlap // cell), (cols[0] // cell, overlap // cell)

    tile = max(MIN_TILE, -(-max(height, width) // TILE_STEP) * TILE_STEP)

    def square_set(t):
        return fixed + per_pixel * min(height, t) * min(width, t)

    while tile > MIN_TILE and square_set(tile) > budget:
        tile -= TILE_STEP
    if square_set(tile) > budget:
        logging.warning("%s: even a %d tile needs %.1f GiB, more than the %.1f GiB this card gives: it may run out of memory",
                        label, tile, square_set(tile) / 2 ** 30, budget / 2 ** 30)
    logging.info("%s: tile_size auto -> %d (no tiling keeping the overlap %d fits; %dx%d frame, %.1f GiB of %.1f GiB)", label,
                 tile, overlap, width, height, square_set(tile) / 2 ** 30, budget / 2 ** 30)
    square = axis(tile, overlap)
    return square, square


def make_room_for_vae(vae, needed):
    """Load the VAE with `needed` bytes of VRAM free for its working set.

    ComfyUI's load_models_gpu will not evict one "dynamic" model (the DiT) for
    another (the VAE): free_memory(for_dynamic=True) skips them
    (comfy/model_management.py). At 1080p the decoder's working set plus a
    resident DiT does not fit a 32 GB card, so when the free VRAM is short
    everything is unloaded first; the DiT is staged in RAM and comes back on
    demand, the VAE is reloaded right here."""
    import comfy.model_management as mm

    free = _free_vram(vae.device)
    if free < needed:
        mm.unload_all_models()
        after = _free_vram(vae.device)
        logging.info("SeedVR2 VAE: %.1f GiB free, working set needs %.1f GiB -> unloaded all models, %.1f GiB free now",
                     free / 2 ** 30, needed / 2 ** 30, after / 2 ** 30)
    else:
        logging.info("SeedVR2 VAE: %.1f GiB free, working set needs %.1f GiB -> models stay", free / 2 ** 30, needed / 2 ** 30)
    mm.load_models_gpu([vae.patcher], memory_required=needed, force_full_load=vae.disable_offload)
