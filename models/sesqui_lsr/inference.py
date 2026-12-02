"""upscale(samples, height, width): a Wan 2.1 latent resized by SesquiLSR's upscaler."""

import torch

from .loader import CHANNELS, load


@torch.no_grad()
def upscale(samples, height, width):
    """A Wan 2.1 latent as a sampler returns it (not normalised again), (B, 16, H, W) or (B, 16, T, H, W) -> the same
    at `height` x `width`, frame by frame in float32 on the compute device, in the input's dtype and device. The
    working memory asked for is SesquiLSR's own figure: 128 x 4 x 16 bytes per pixel of the larger of 4 x the input and
    the output."""
    if samples.ndim not in (4, 5) or samples.shape[1] != CHANNELS:
        raise ValueError("sesquilsr_wan21 expects [B, 16, H, W] or [B, 16, T, H, W] latents; this one is "
                         f"{list(samples.shape)}.")
    working_pixels = max(4 * samples.shape[-2] * samples.shape[-1], height * width)
    patcher = load(working_pixels * 128 * 4 * 16)
    model, device = patcher.model, patcher.load_device
    frames = samples.movedim(1, -3).reshape(-1, CHANNELS, *samples.shape[-2:])
    out = torch.empty((frames.shape[0], CHANNELS, height, width), device=samples.device, dtype=samples.dtype)
    for i in range(frames.shape[0]):
        frame = frames[i:i + 1].to(device=device, dtype=torch.float32)
        out[i:i + 1] = model(frame, (height, width)).to(device=samples.device, dtype=samples.dtype)
    if samples.ndim == 5:
        out = out.reshape(samples.shape[0], samples.shape[2], CHANNELS, height, width).movedim(2, 1)
    return out
