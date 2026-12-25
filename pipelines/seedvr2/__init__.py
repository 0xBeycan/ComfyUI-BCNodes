"""SeedVR2 streaming flows, one module per node: resize, encode, decode, postprocess, compact,
framing (Resize's downscale factor from the face size), chunk_size (the frames per chunk the card holds),
temporal (the temporal Split / Merge pair); progress is their progress bar and log.
The constants and the IMAGE-batch and latent checks they share live here.

The encode, decode and post-process nodes follow ComfyUI's own
comfy/ldm/seedvr/vae.py and comfy_extras/nodes_seedvr.py (GPL-3.0) step for
step; what they change is where the frames live, not what is computed (the
decode's one exception, a faster slice where the card holds it, is
models/seedvr2/vae.py plan_decode). Encode and decode unload every other model
first when the free VRAM is below the VAE's working set (ComfyUI will not evict
one dynamic model for another).
"""

import torch

from ...models.seedvr2.vae import LATENT_CHANNELS

FRAMES_PER_CHUNK = 4


def require_image_batch(x, message):
    """ValueError(message) unless `x` is a non-empty 4-D tensor (an IMAGE batch)."""
    if not isinstance(x, torch.Tensor) or x.ndim != 4 or x.shape[0] == 0:
        raise ValueError(message)


def require_seedvr2_latent(latent, node):
    """-> latent["samples"]; ValueError naming `node` unless it is a SeedVR2 video latent (B, 16, T, H, W)."""
    z = latent.get("samples") if isinstance(latent, dict) else None
    if not isinstance(z, torch.Tensor) or z.ndim != 5 or z.shape[1] != LATENT_CHANNELS:
        got = tuple(z.shape) if isinstance(z, torch.Tensor) else type(latent).__name__
        raise ValueError(f"{node}: expected a SeedVR2 latent (B, {LATENT_CHANNELS}, T, H, W), got {got}; "
                         "connect the latent of SeedVR2 Preprocess (Compact) or SeedVR2 VAE Encode")
    return z
