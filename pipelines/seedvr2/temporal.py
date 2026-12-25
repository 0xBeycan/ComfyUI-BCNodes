"""Temporal Split / Merge — ComfyUI's Split SeedVR2 Latent / Merge SeedVR2 Latents pair with every chunk full length.

Core's Split steps through the clip by `chunk - overlap` and leaves the last chunk whatever frames remain (201
frames in chunks of 33 with an overlap of one latent frame: the last chunk 9 frames), and a short chunk shimmers
(pipelines/seedvr2/chunk_size.py). This Split steps the same way but aligns the last chunk to the end of the clip
(start = total - chunk), so it is full length and shares more frames with the one before it. With uniform steps
(the clip ends where a step ends) the chunks are core's.

Merge crossfades where two chunks share exactly `overlap` latent frames with core's weights, so with uniform steps
it equals core's Merge bit for bit. Where the end-aligned last chunk shares L > overlap frames, the earlier chunk's
frames are kept for the first L - overlap shared frames and the crossfade runs over the last `overlap` only: the
window where two samplings blend is as short as anywhere else in the clip.
"""

import logging
from typing import TypedDict

import torch

from . import require_seedvr2_latent

SPLIT = "BC_SeedVR2TemporalSplit"
MERGE = "BC_SeedVR2TemporalMerge"


class ChunkPlan(TypedDict):
    """SEEDVR2_CHUNK_PLAN: Temporal Split -> Temporal Merge, in latent frames."""

    starts: list[int]  # each chunk's first latent frame, in order
    chunk: int  # every chunk's length
    overlap: int  # the crossfade length, clamped to chunk - 1
    total: int  # the clip's latent frames


def crossfade_weights(overlap, device, dtype):
    """The earlier chunk's weights across a crossfade of `overlap` latent frames (the later chunk's: 1 - w): a Hann fade
    over the middle third, flat shoulders on the outer thirds. ComfyUI's _seedvr2_chunk_crossfade_weights
    (comfy_extras/nodes_seedvr.py, GPL-3.0), the same operations, so the merge equals core's bit for bit."""
    ramp = torch.linspace(0.0, 1.0, steps=overlap, device=device, dtype=dtype)
    ramp = ((ramp - 1.0 / 3.0) / (1.0 / 3.0)).clamp(0.0, 1.0)
    return 0.5 + 0.5 * torch.cos(torch.pi * ramp)


def plan_chunks(total, frames_per_chunk, overlap):
    """-> ChunkPlan for a clip of `total` latent frames in chunks of `frames_per_chunk` pixel frames (4n+1)."""
    if frames_per_chunk < 1 or (frames_per_chunk - 1) % 4:
        raise ValueError(f"{SPLIT}: frames_per_chunk must be a 4n+1 pixel-frame count (1, 5, 9, ... 33, ...), got {frames_per_chunk}")
    if overlap < 0:
        raise ValueError(f"{SPLIT}: temporal_overlap must be 0 or more, got {overlap}")
    chunk = (frames_per_chunk - 1) // 4 + 1
    if chunk >= total:
        return ChunkPlan(starts=[0], chunk=total, overlap=0, total=total)
    overlap = min(overlap, chunk - 1)
    starts = list(range(0, total - chunk, chunk - overlap)) + [total - chunk]
    return ChunkPlan(starts=starts, chunk=chunk, overlap=overlap, total=total)


def split(latent, frames_per_chunk, temporal_overlap):
    """-> (the chunk latents, the plan): each chunk a copy of `latent` with its slice of frames."""
    z = require_seedvr2_latent(latent, SPLIT)
    plan = plan_chunks(z.shape[2], frames_per_chunk, temporal_overlap)
    chunks = []
    for start in plan["starts"]:
        chunk = latent.copy()
        chunk["samples"] = z[:, :, start:start + plan["chunk"]].contiguous()
        chunks.append(chunk)
    if len(chunks) > 1:
        shared = plan["starts"][-2] + plan["chunk"] - plan["starts"][-1]
        logging.info("%s: %d latent frames -> %d chunks of %d (%d pixel frames), overlap %d; the last chunk ends with the "
                     "clip and shares %d latent frames with the one before", SPLIT, plan["total"], len(chunks), plan["chunk"],
                     4 * (plan["chunk"] - 1) + 1, plan["overlap"], shared)
    return (chunks, plan)


def merge(latents, plan):
    """-> (latent,): the sampled chunks back into one latent of the plan's length (the module doc's crossfade)."""
    if not latents or plan is None:
        raise ValueError(f"{MERGE}: connect latents (the sampled chunks) and plan, both from SeedVR2 Temporal Split")
    if len(latents) != len(plan["starts"]):
        raise ValueError(f"{MERGE}: got {len(latents)} chunks, the plan has {len(plan['starts'])}: connect the sampled "
                         "chunks of the SeedVR2 Temporal Split whose plan this is")
    chunks = [entry["samples"] for entry in latents]
    first, size = chunks[0], plan["chunk"]
    for i, chunk in enumerate(chunks):
        if chunk.ndim != 5 or chunk.shape[2] != size or chunk.shape[:2] != first.shape[:2] or chunk.shape[3:] != first.shape[3:]:
            raise ValueError(f"{MERGE}: chunk {i} is {tuple(chunk.shape)}, expected (B, C, {size}, H, W) as chunk 0 "
                             f"{tuple(first.shape)}: connect the sampler's output for the Split's chunks, in order")
    out = latents[0].copy()
    out.pop("noise_mask", None)
    if len(chunks) == 1:
        out["samples"] = first
        return (out,)
    b, c, _, h, w = first.shape
    merged = torch.empty((b, c, plan["total"], h, w), device=first.device, dtype=first.dtype)
    merged[:, :, :size] = first
    filled = size
    for start, chunk in zip(plan["starts"][1:], chunks[1:]):
        shared = filled - start
        fade = min(plan["overlap"], shared)
        kept = shared - fade  # the earlier chunk's frames, left as they are
        if fade:
            w_prev = crossfade_weights(fade, chunk.device, chunk.dtype).view(1, 1, fade, 1, 1)
            merged[:, :, start + kept:filled] = merged[:, :, start + kept:filled] * w_prev + chunk[:, :, kept:shared] * (1.0 - w_prev)
        merged[:, :, filled:start + size] = chunk[:, :, shared:]
        filled = start + size
    out["samples"] = merged
    return (out,)
