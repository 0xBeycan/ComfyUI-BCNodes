"""Text Encode Krea 2 Ostris Edit's flow: a prompt with up to three reference images for a Krea 2 edit LoRA trained
with ai-toolkit. Derived from ostris/ComfyUI-Krea2-Ostris-Edit, Copyright (c) 2026 Ostris, LLC, MIT License (the license
text is in THIRD_PARTY_NOTICES).

Each image goes to the Qwen3-VL text encoder downscaled (never upscaled) to 384 x 384 pixels in all, behind a
"Picture N: <|vision_start|><|image_pad|><|vision_end|>" placeholder before the prompt, in Krea 2's own template (the
LoRAs were trained on the base text-to-image system prompt). With a VAE each image is also VAE-encoded, downscaled to
1 megapixel with its sides snapped to 16 (the latent grid then splits into 2 x 2 patches), as a reference latent. Both
sizes are the ai-toolkit krea2 training's. An image marked in `keep_size` is a reference latent at its own size (sides
snapped to 16): a spatial control, such as a pose map drawn at the latent's pixel size, then lines up with the latent
being sampled (core gives every reference the y / x grid of the image tokens from 0, so a reference smaller than the
latent covers only its top-left part). The conditioning carries the reference latents and core's reference method
index_timestep_zero (models/krea2/edit.py REF_METHOD), so core's Krea 2 model takes them as the training did. An input
holding a batch of images is an error: Krea 2's VAE reads a batch as the frames of one video, and core's text encoder
takes a batch's first image only.
"""

import math

VLM_MAX_PIXELS = 384 * 384
REF_LATENT_MAX_PIXELS = 1024 * 1024
REF_SNAP = 16


def fit_size(height, width, max_pixels, snap=1):
    """(h, w) of a height x width image downscaled (never upscaled) to fit max_pixels, its aspect kept, each side
    rounded to a multiple of `snap` (at least `snap`)."""
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
    return max(round(height * scale / snap) * snap, snap), max(round(width * scale / snap) * snap, snap)


def encode(clip, prompt, vae, images, keep_size=(), names=()):
    """The conditioning of `prompt` with `images` (IMAGE tensors, None for an empty slot): the vision placeholders and
    images for the text encoder and, with a VAE, the reference latents and their method. `keep_size`: one flag per
    image (missing ones False); a True image's reference latent keeps its own size. `names`: the caller's node and
    input of each slot, for the error of a batch ("Picture N" without)."""
    import node_helpers
    from comfy.text_encoders.krea2 import KREA2_TEMPLATE

    from ..libs.image import fitted
    from ..models.krea2.edit import REF_METHOD

    for n, (i, image) in enumerate(((i, image) for i, image in enumerate(images) if image is not None), 1):
        if image.shape[0] > 1:
            where = names[i] if i < len(names) else f"Krea 2 edit encode: Picture {n}"
            raise ValueError(f"{where} holds {image.shape[0]} images; a reference takes one image (Krea 2's VAE would "
                             "read the batch as the frames of one video, and the text encoder sees its first image "
                             "only). Link one image per input.")
    images_vl, ref_latents, image_prompt = [], [], ""
    for i, image in enumerate(images):
        if image is None:
            continue
        h, w = image.shape[1], image.shape[2]
        ref_pixels = h * w if i < len(keep_size) and keep_size[i] else REF_LATENT_MAX_PIXELS
        sizes = [fit_size(h, w, VLM_MAX_PIXELS)] + ([fit_size(h, w, ref_pixels, REF_SNAP)] if vae is not None else [])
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
