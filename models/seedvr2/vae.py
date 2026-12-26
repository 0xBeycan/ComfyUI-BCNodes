"""The SeedVR2 VAE: its latent channels, its working set (core's figures), the check that a VAE is the
SeedVR2 one, the tiling a tile_size runs (0, auto: the one computing the least that fits the card), the VRAM
room made before it runs, and the one place the pack reaches core's VAE internals (comfy/ldm/seedvr/vae.py,
ComfyUI 0.47.0, which carry no version promise): a pass's plan (plan_encode, plan_decode) and its slice loop
(run_pass). tests/unit/pipelines/test_pipe_seedvr2_core_vae.py runs them on core's real VAE."""

import logging
from typing import NamedTuple

import torch

from ..shared import memory
from .tiling import spans

LATENT_CHANNELS = 16
# What the driver never hands out with no model loaded (the CUDA context, the libraries' handles): an RTX
# 5090 had 30.7 of its 31.36 GiB free with every model unloaded. tile_size 0 (auto) fits the working set
# into the card's total less this.
CONTEXT_BYTES = 768 * 2 ** 20
TILE_STEP = 32  # the tile_size widget's step; an auto tile's sides are values it could hold
MIN_TILE = 64  # the tile_size widget's smallest tile
# Slices between allocator-pool trims in a pass whose caches are not compiled: fragmentation built up over
# ~100 slices in the run that showed it; a trim costs a free/re-alloc of the working set. A compiled pass
# needs none: its activations die with their slice.
TRIM_EVERY = 16
# A decode slice of one latent with the decoder's spatial-only tail run at once and the causal caches compiled on
# the device: device memory measured on an RTX 5090 (ComfyUI 0.47.0, fp16, comfy compiler on, VAE weights
# included): 7.40 GiB at 544x960, 27.04 GiB at 1088x1920 (453 frames; 26.6 at 61), flat in clip length. Core's
# plan keeps the frame-at-a-time tail there on a 32 GB card (its figures ask ~30 GiB / 0.8 for this slice); the
# one-latent slice decoded those 453 frames in 133 s against core's 154 s, nearer an fp32 decode (74.2 against
# 72.6 dB PSNR).
FAST_TAIL_FIXED_BYTES = 900 * 2 ** 20
FAST_TAIL_BYTES_PER_PIXEL = 13_500
FAST_TAIL_MARGIN_BYTES = 2 ** 30


class Plan(NamedTuple):
    """A pass's plan: `split` frames per slice (pixel frames for the encoder, latent frames for the decoder),
    `chunk` frames per run through the spatial-only head (encoder) or tail (decoder), None for a slice at once,
    and where the causal caches live: in host memory (`offload`), or on the device under core's memory compiler
    (`compiled`), else on the device."""

    split: int
    chunk: int | None
    offload: bool
    compiled: bool

    def describe(self, unit, part):
        caches = "compiled on the GPU" if self.compiled else "in host memory" if self.offload else "on the GPU"
        return f"{self.split} {unit} per slice, {part} {'at once' if self.chunk is None else 'a frame at a time'}, caches {caches}"


def plan_encode(model, vae, frames, tile_h, tile_w):
    """Core's slicing_encode plan for `frames` frames in tiles of tile_h x tile_w pixels, its own arithmetic on
    core's figures and core's _plan_pass: the plan core's VAE Encode runs on such a tile, so the latent is core's."""
    from comfy.ldm.seedvr import constants as K
    from comfy.ldm.seedvr.vae import _eager_factor, _plan_pass

    device, dtype, tdf = vae.device, vae.vae_dtype, model.temporal_downsample_factor
    area = tile_h * tile_w
    free = vae.patcher.get_free_memory(device)
    slice_bytes = area * K.SEEDVR2_ENCODE_SLICE_BYTES_PER_PIXEL * _eager_factor(dtype, K.SEEDVR2_EAGER_ENCODE_FACTOR)
    short_tail = (frames - 1) % tdf / tdf  # joins the slice before it
    working = model.comfy_memory_used_encode((1, 3, frames, tile_h, tile_w), dtype) + short_tail * slice_bytes
    slice_latents, cache = _plan_pass(device, free, area, -(-(frames - 1) // tdf), working, slice_bytes,
                                      area * K.SEEDVR2_ENCODE_TAIL_BYTES_PER_PIXEL + K.SEEDVR2_ENCODE_TAIL_FIXED_BYTES, dtype)
    cache.free()
    plan = Plan(max(model.slicing_sample_min_size, tdf, slice_latents * tdf), None if slice_latents else 1, cache.offload,
                cache.compiled)
    logging.info("SeedVR2 VAE Encode: %s (%.1f GiB free)", plan.describe("frames", "head"), free / 2 ** 30)
    return plan


def plan_decode(model, vae, latents, tile_h, tile_w, free=None):
    """Core's slicing_decode plan for `latents` latent frames in tiles of tile_h x tile_w latent cells, with one
    change: where core would run the tail a frame at a time, a slice of one latent with the tail at once and the
    caches compiled when its measured need (FAST_TAIL_*) fits the free memory, on the fp16 path core compiles.

    With `free` given it is a forecast (the RAM check of SeedVR2 Preprocess (Compact)): the plan for that free
    memory, no log line, and core's host-memory budget not asked (frame pixels 0 to _plan_pass, so no pinned memory
    is reclaimed for it); host_caches(plan) then says whether the caches would leave the device."""
    import comfy.model_management as mm
    import comfy.model_prefetch
    from comfy.ldm.seedvr import constants as K
    from comfy.ldm.seedvr.vae import _eager_factor, _plan_pass

    device, dtype = vae.device, vae.vae_dtype
    area = tile_h * tile_w * model.spatial_downsample_factor ** 2
    forecast = free is not None
    if not forecast:
        free = vae.patcher.get_free_memory(device)
    factor = _eager_factor(dtype, K.SEEDVR2_EAGER_DECODE_FACTOR)
    slice_latents, cache = _plan_pass(device, free, 0 if forecast else area, latents - 1,
                                      (area * K.SEEDVR2_DECODE_BYTES_PER_FRAME_PIXEL + K.SEEDVR2_DECODE_FIXED_BYTES) * factor,
                                      area * K.SEEDVR2_DECODE_SLICE_BYTES_PER_FRAME_PIXEL * factor,
                                      area * K.SEEDVR2_DECODE_TAIL_BYTES_PER_FRAME_PIXEL + K.SEEDVR2_DECODE_TAIL_FIXED_BYTES, dtype)
    cache.free()
    plan = Plan(max(model.slicing_latent_min_size, slice_latents), None if slice_latents else 1, cache.offload, cache.compiled)
    fast = FAST_TAIL_FIXED_BYTES + FAST_TAIL_BYTES_PER_PIXEL * area + FAST_TAIL_MARGIN_BYTES
    if (slice_latents == 0 and dtype == torch.float16 and mm.vram_state not in (mm.VRAMState.LOW_VRAM, mm.VRAMState.NO_VRAM)
            and comfy.model_prefetch.malloc_graph_enabled(device) and fast <= free - mm.extra_reserved_memory()):
        plan = Plan(max(model.slicing_latent_min_size, 1), None, False, True)
    if not forecast:
        logging.info("SeedVR2 VAE Decode: %s (%.1f GiB free)", plan.describe("latent(s)", "tail"), free / 2 ** 30)
    return plan


def host_caches(plan):
    """Whether a pass on `plan` may hold its causal caches in host RAM: they are neither compiled on the device nor
    unneeded (the whole clip in one slice), so core puts them in host memory when its RAM budget allows, as a forecast
    assumes it does; on the CPU every cache is in RAM anyway."""
    return not plan.compiled and (plan.offload or plan.chunk is not None)


def run_pass(model, kind, plan, device, slices, sliced, sink):
    """Core's slicing_encode / slicing_decode loop (`kind` "encode" or "decode") over `slices`, a list of (frames,
    make): make() gives the slice on the device and `frames` is its length (pixel frames for the encoder, latent
    frames for the decoder; the first slice's first frame counted). sink(i, output) takes each slice's output
    inside its slice; a device tensor it keeps past the slice is made under outliving().

    Unsliced, the one slice runs without a cache, as core runs a clip that fits a slice. Sliced, the slices share
    one causal cache, the first INITIALIZING it; a compiled plan runs them under one compiler scope with a scope
    per slice length (core's protocol); the cache is freed at the end."""
    import comfy.model_management as mm
    from comfy.ldm.seedvr.vae import CausalMemoryCache, MemoryState

    stage, run = (model.encoder, model._encode) if kind == "encode" else (model.decoder, model._decode)
    if not sliced:
        ((_, make),) = slices
        sink(0, run(make(), plan.chunk))
        return
    cache = CausalMemoryCache(offload=plan.offload, compiled=plan.compiled)
    try:
        with cache.scope(device):
            for i, (frames, make) in enumerate(slices):
                if not plan.compiled and i > 0 and i % TRIM_EVERY == 0:
                    mm.soft_empty_cache()  # the slice loop fragments the allocator pool; hand freed blocks back now and then
                cache.next_slice(device, stage, frames)
                state = MemoryState.INITIALIZING if i == 0 else MemoryState.ACTIVE
                sink(i, run(make(), plan.chunk, memory_state=state, memory_cache=cache))
            cache.next_slice(device)
    finally:
        cache.free()


def outliving():
    """The context a device tensor that outlives its slice (a tile's blend weight) is made in: outside core's memory
    compiler, which hands a slice's memory to the next slice, as core keeps a slice's output (vae.py
    slicing_encode). Nothing changes outside a compiled pass."""
    import comfy.model_prefetch

    return comfy.model_prefetch.pause_malloc_graph()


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
    every other model on the VAE's device is freed first (free_others to
    1e30, unload_all_models' own target: the tile plans, vram_budget, count on
    the whole card, and the free figure is the driver's, _free_vram); the DiT
    is staged in RAM and comes back on demand, the VAE stays loaded."""
    import comfy.model_management as mm

    free = _free_vram(vae.device)
    if free < needed:
        memory.free_others(vae.device, [vae.patcher], 1e30)
        after = _free_vram(vae.device)
        logging.info("SeedVR2 VAE: %.1f GiB free, working set needs %.1f GiB -> unloaded the other models, %.1f GiB free now",
                     free / 2 ** 30, needed / 2 ** 30, after / 2 ** 30)
    else:
        logging.info("SeedVR2 VAE: %.1f GiB free, working set needs %.1f GiB -> models stay", free / 2 ** 30, needed / 2 ** 30)
    mm.load_models_gpu([vae.patcher], memory_required=needed, force_full_load=vae.disable_offload)
