"""Krea 2 Control Image Encode's flow: a control image (a depth map, or another control) as the control latent of a
Krea 2 control LoRA, for one latent's size.

Each image of the batch is its own control (a video VAE such as Krea 2's would read a batch as frames of one video):
frame by frame it is resized to the latent's pixel size (cover, centre crop, bicubic; libs/resize), clipped to 0..1,
made grey (ITU-R BT.601 luma, as PIL's "L") or kept RGB, min-max normalised over the frame ((x - min) / (max - min +
1e-6), the official depth map's normalisation) or not, inverted or not, a grey frame repeated to three channels (the
official depth control), and VAE-encoded. The official depth control is Depth-Anything-V2 inverse depth (near = white),
normalised, encoded by Krea 2's own VAE: grayscale, per_image_minmax, invert off for a near-white depth map.
apply_depth puts that control and its LoRA on a model (Krea 2 Control's depth mode, Krea 2 Sampler).
"""

import torch

CHANNEL_MODES = ("grayscale", "rgb")
NORMALIZE_MODES = ("per_image_minmax", "none")
LUMA = (0.299, 0.587, 0.114)
EPS = 1e-6


def prepare(frame, channel_mode, normalize, invert):
    """One (H, W, C) float32 frame in 0..1 -> the (H, W, 3) image the VAE encodes. `frame` is not changed."""
    rgb = frame[..., :3] if frame.shape[-1] >= 3 else frame[..., :1].expand(*frame.shape[:-1], 3)
    if channel_mode == "grayscale":
        x = (rgb * torch.tensor(LUMA, dtype=rgb.dtype, device=rgb.device)).sum(-1, keepdim=True)
    else:
        x = rgb.clone()
    x.clamp_(0.0, 1.0)
    if normalize == "per_image_minmax":
        low, high = x.min(), x.max()
        x.sub_(low).div_(high - low + EPS)
    if invert:
        x.neg_().add_(1.0)
    return x.expand(*x.shape[:-1], 3)


def encode(vae, image, latent, channel_mode, normalize, invert):
    """{"samples": the control latent}: one VAE encode per image of `image` (B, H, W, C), at `latent`'s pixel size."""
    from ..libs.image import float_frame
    from ..libs.resize import resize_image

    scale = vae.spacial_compression_encode()
    height, width = latent["samples"].shape[-2] * scale, latent["samples"].shape[-1] * scale
    out = None
    for i in range(image.shape[0]):
        frame, _, _, _ = resize_image(image[i:i + 1], None, width, height, "bicubic", "crop", "0, 0, 0", "center", 1,
                                      torch.device("cpu"), want_mask=False)
        pixels = prepare(float_frame(frame[0]), channel_mode, normalize, invert)
        encoded = vae.encode(pixels[None])
        if out is None:
            out = torch.empty((image.shape[0], *encoded.shape[1:]), dtype=encoded.dtype, device=encoded.device)
        out[i] = encoded[0]
    return {"samples": out}


def depth_latent(vae, depth_map, latent):
    """`depth_map` (near = white) encoded at `latent`'s size with the depth defaults (grayscale, per-image min-max, not
    inverted): the depth control's latent."""
    return encode(vae, depth_map, latent, "grayscale", "per_image_minmax", False)


def apply_depth(patcher, path, name, strength, vae, depth_map, latent, node, window=None, control_latent=None):
    """The depth control on `patcher`, a clone the node made, in place: the control LoRA file at `path` (`name` in
    messages) at `strength`, and `depth_map`'s depth_latent as the control latent at 1 (`control_latent`, when the
    caller has it); with a `window` (libs/step_window) only in its steps. Krea 2 Control and Krea 2 Sampler."""
    from ..models.krea2.control import attach, set_control

    attach(patcher, path, name, strength, node, window)
    set_control(patcher, depth_latent(vae, depth_map, latent) if control_latent is None else control_latent, 1.0)

