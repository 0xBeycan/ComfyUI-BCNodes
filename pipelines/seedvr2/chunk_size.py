"""Chunk Size — the frames per chunk the SeedVR2 temporal Split gets (this pack's, or ComfyUI's Split SeedVR2
Latent in its `manual` mode): the largest 4n+1 chunk whose DiT working set fits the card, at most the clip, held
at or above a minimum chunk below which the output shimmers.

The working set is the DiT's law (models/seedvr2/dit.py): a fixed part plus a part per latent frame
per megapixel of the DiT's frame, the latter times 1 + safety_margin. The card is ComfyUI's total for
its torch device (on CUDA the driver's total, the "device limit" of an out-of-memory message), not the
free memory when the node runs: what is loaded then (the VAE, a DiT from the last run) is unloaded or
evicted by the time the sampler needs the room, so the pick is the same on every run of a card.
Split SeedVR2 Latent's own `auto` budgets the free memory with a law fitted on the 3B and ran out of
memory on both cards measured (281 frames at 1080p on a 96 GB card).

The minimum: a chunk shorter than about 33 pixel frames gives an output whose fine texture crawls from frame to
frame (shimmer); 33 with an overlap of one latent frame was clean in a side-by-side comparison, longer chunks
better. `safe` is the pick at safety_margin, `raw` the pick at safety_margin 0 (the law's line itself):

  - the clip fits one chunk at `safe` or at `raw`: one chunk, the minimum does not apply (no seam);
  - `safe` >= the minimum: `safe`;
  - `safe` < the minimum <= `raw`: `raw`, the longest chunk that fits at margin 0, with a warning (the chunk is at
    the edge of the card);
  - `raw` < the minimum: with quality_lock an error saying what to change; without it `safe` and a warning.
"""

import logging

from ...models.seedvr2.dit import FIXED_GIB, GIB_PER_MPX_LATENT_FRAME
from . import require_seedvr2_latent

GIB = 2 ** 30
NODE = "BC_SeedVR2ChunkSize"
MIN_FRAMES_PER_CHUNK = 33


def pixel_frames(latent_frames):
    """Pixel frames of a chunk of `latent_frames` latent frames (4n+1), 0 for none."""
    return 4 * (latent_frames - 1) + 1 if latent_frames >= 1 else 0


def at_least_4n1(frames):
    """The smallest 4n+1 at or above `frames` (35 -> 37, 30 -> 33, 1 or less -> 1)."""
    return pixel_frames(max(0, frames - 1 + 3) // 4 + 1)


def frames_per_chunk(latent, safety_margin, min_frames_per_chunk=MIN_FRAMES_PER_CHUNK, quality_lock=True):
    """-> (frames,): the 4n+1 pixel frames per chunk of `latent`, by the table in the module doc."""
    import comfy.model_management as mm

    z = require_seedvr2_latent(latent, NODE)
    if safety_margin < 0:
        raise ValueError(f"{NODE}: safety_margin must be 0 or more, got {safety_margin}")
    minimum = at_least_4n1(min_frames_per_chunk)
    if minimum != min_frames_per_chunk:
        logging.info("%s: min_frames_per_chunk %d rounded up to %d (a chunk is 4n+1 frames)", NODE, min_frames_per_chunk, minimum)
    b, _, t_latent, h, w = z.shape
    clip = pixel_frames(t_latent)
    device = mm.get_torch_device()
    total = mm.get_total_memory(device)
    mpx = b * h * w * 64 / 1e6  # the DiT's pixels per frame: 8 x 8 per latent cell, as core's own sizing counts them
    line = GIB_PER_MPX_LATENT_FRAME * mpx
    safe, raw = (pixel_frames(int((total / GIB - FIXED_GIB) // (line * (1 + margin)))) for margin in (safety_margin, 0.0))
    card = f"{total / GIB:.2f} GiB on {device}, {mpx:.2f} Mpx per frame"
    if clip <= safe or clip <= raw:
        if clip > safe:
            logging.warning("%s: %s: the whole clip (%d frames) runs as one chunk only above safety_margin %.2f, at the "
                            "edge of the card's memory, and may run out of memory", NODE, card, clip, safety_margin)
        logging.info("%s: %s -> the whole clip, %d frames, in one chunk", NODE, card, clip)
        return (clip,)
    if safe >= minimum:
        frames = safe
    elif minimum <= raw:
        frames = raw
        logging.warning("%s: %s: the longest chunk under safety_margin %.2f is %d frames, below the minimum %d; using %d "
                        "frames, the longest without the margin, at the edge of the card's memory: it may run out of "
                        "memory", NODE, card, safety_margin, safe, minimum, raw)
    elif quality_lock:
        shorten = f", or shorten the clip to {raw} frames so it runs as one chunk" if raw else ""
        raise ValueError(f"{NODE}: {card}: this card holds at most {raw} frames per chunk, and below {minimum} frames per "
                         f"chunk the output shimmers. Lower upscale_factor or max_resolution, use a card with more memory "
                         f"(e.g. an RTX PRO 6000 for 4K){shorten}; or turn quality_lock off to run with shorter chunks")
    else:
        frames = max(safe, 1)
        logging.warning("%s: %s: %d frames per chunk, below the minimum %d (quality_lock off): the output may shimmer "
                        "(fine texture crawling from frame to frame)%s", NODE, card, frames, minimum,
                        "" if safe else "; the card holds no latent frame under safety_margin, so 1 frame, which may run "
                                        "out of memory: lower the resolution")
    logging.info("%s: %s, safety_margin %.2f -> %d frames per chunk (the clip has %d)", NODE, card, safety_margin, frames, clip)
    return (frames,)
