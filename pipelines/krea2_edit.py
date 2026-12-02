"""Text Encode Krea 2 Ostris Edit's flow: a prompt with up to three reference images for a Krea 2 edit LoRA trained
with ai-toolkit. Derived from ostris/ComfyUI-Krea2-Ostris-Edit, Copyright (c) 2026 Ostris, LLC, MIT License (the license
text is in THIRD_PARTY_NOTICES).

Each image goes to the Qwen3-VL text encoder downscaled (never upscaled) to 384 x 384 pixels in all, behind a
"Picture N: <|vision_start|><|image_pad|><|vision_end|>" placeholder before the prompt, in Krea 2's own template (the
LoRAs were trained on the base text-to-image system prompt). With a VAE each image is also VAE-encoded, downscaled to
1 megapixel with its sides snapped to 16 (the latent grid then splits into 2 x 2 patches), as a reference latent. Both
sizes are the ai-toolkit krea2 training's. The conditioning carries the reference latents and core's reference method
index_timestep_zero (models/krea2/edit.py REF_METHOD), so core's Krea 2 model takes them as the training did.
"""

import math

import torch

VLM_MAX_PIXELS = 384 * 384
REF_LATENT_MAX_PIXELS = 1024 * 1024
REF_SNAP = 16


def fit_size(height, width, max_pixels, snap=1):
    """(h, w) of a height x width image downscaled (never upscaled) to fit max_pixels, its aspect kept, each side
    rounded to a multiple of `snap` (at least `snap`)."""
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
    return max(round(height * scale / snap) * snap, snap), max(round(width * scale / snap) * snap, snap)


def fitted(image, sizes):
    """An IMAGE (B, H, W, C) at each (h, w) of `sizes`, float32, frame by frame (a half frame read through
    libs/image.float_frame): core's area resize, a copy at the image's own size."""
    import comfy.utils

    from ..libs.image import float_frame

    b, h, w, c = image.shape
    outs = [torch.empty((b, sh, sw, c), dtype=torch.float32, device=image.device) for sh, sw in sizes]
    for i in range(b):
        frame = float_frame(image[i])
        for out, (sh, sw) in zip(outs, sizes):
            if (sh, sw) == (h, w):
                out[i] = frame
            else:
                out[i] = comfy.utils.common_upscale(frame.movedim(-1, 0)[None], sw, sh, "area", "disabled")[0].movedim(0, -1)
    return outs


def encode(clip, prompt, vae, images):
    """The conditioning of `prompt` with `images` (IMAGE tensors, None for an empty slot): the vision placeholders and
    images for the text encoder and, with a VAE, the reference latents and their method."""
    import node_helpers
    from comfy.text_encoders.krea2 import KREA2_TEMPLATE

    from ..models.krea2.edit import REF_METHOD

    images_vl, ref_latents, image_prompt = [], [], ""
    for image in images:
        if image is None:
            continue
        h, w = image.shape[1], image.shape[2]
        sizes = [fit_size(h, w, VLM_MAX_PIXELS)] + ([fit_size(h, w, REF_LATENT_MAX_PIXELS, REF_SNAP)] if vae is not None else [])
        vl, *ref = fitted(image, sizes)
        images_vl.append(vl)
        if ref:
            ref_latents.append(vae.encode(ref[0][:, :, :, :3]))
        image_prompt += f"Picture {len(images_vl)}: <|vision_start|><|image_pad|><|vision_end|>"
    tokens = clip.tokenize(image_prompt + prompt, images=images_vl, llama_template=KREA2_TEMPLATE)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    if ref_latents:
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": ref_latents}, append=True)
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents_method": REF_METHOD})
    return conditioning
