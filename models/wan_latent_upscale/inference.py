"""upscale(samples, path): the LATENT_UPSCALE entry "Wan 2.1 2x"."""

import torch

from .loader import load

CHANNELS = 16
# The forward's peak, in float32 channel maps of the input's B x F x H x W (no_grad, hidden 128, ffn 512): inside a
# DiCoBlock3d at F.gelu(conv4(y)), its input (kept by the caller's loop), x, y (128 each), conv4's output and the
# GELU's (512 each).
WORKING_MAPS = 3 * 128 + 2 * 512


@torch.no_grad()
def upscale(samples, path):
    """A Wan 2.1 latent, (B, 16, F, H, W) or (B, 16, H, W) -> the same with H and W doubled by the weights file at
    path, in the input's dtype on ComfyUI's intermediate device. The whole clip in one call, as the model was
    trained: the convolutions are per frame, the channel attention pools each batch item whole, frames included.
    ComfyUI is asked for the call's working memory (WORKING_MAPS) when it loads the model."""
    import comfy.model_management as mm

    if samples.shape[1] != CHANNELS:
        raise ValueError(f"Wan 2.1 2x takes {CHANNELS}-channel latents (Wan 2.1, Wan 2.2 A14B, Qwen-Image); "
                         f"this latent has {samples.shape[1]}.")
    x = samples if samples.ndim == 5 else samples.unsqueeze(2)
    model, device = load(path, WORKING_MAPS * 4 * x.shape[0] * x.shape[2] * x.shape[3] * x.shape[4])
    out = model(x.to(device=device, dtype=torch.float32))
    if samples.ndim == 4:
        out = out.squeeze(2)
    return out.to(device=mm.intermediate_device(), dtype=samples.dtype)
