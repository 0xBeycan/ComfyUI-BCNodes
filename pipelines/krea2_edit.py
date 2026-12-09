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
index_timestep_zero (models/krea2/edit.py REF_METHOD), so core's Krea 2 model takes them as the training did. A batch
is encoded frame by frame: core's text encoder takes one image per picture, and Krea 2's VAE would read a batch as the
frames of one video. Frame i is the prompt with image i of every input (an input with one image in every frame),
text-encoded on its own; the frames' conditionings are joined into a batch, and each image is VAE-encoded on its own,
a reference latent per input with a latent per image: core gives sampled latent i item i of both.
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
    images for the text encoder and, with a VAE, the reference latents and their method; a batch frame by frame.
    `keep_size`: one flag per image (missing ones False); a True image's reference latent keeps its own size. `names`:
    the caller's node and input of each slot, for the error of batches of two sizes ("Picture N" without)."""
    import node_helpers
    from comfy.text_encoders.krea2 import KREA2_TEMPLATE

    from ..libs.image import fitted
    from ..libs.sampling import encode_each
    from ..models.krea2.edit import REF_METHOD

    linked = [(i, image) for i, image in enumerate(images) if image is not None]
    batches = [(names[i] if i < len(names) else f"Krea 2 edit encode: Picture {n}", image.shape[0])
               for n, (i, image) in enumerate(linked, 1) if image.shape[0] > 1]
    if len({count for _, count in batches}) > 1:
        (first, count), *rest = batches
        raise ValueError(f"{first} holds {count} images and {' and '.join(f'{where} holds {n}' for where, n in rest)}: "
                         "frame i takes image i of every batch, so link batches of one size (an input with one image "
                         "serves every frame).")
    frames = batches[0][1] if batches else 1
    images_vl, ref_latents, image_prompt = [], [], ""
    for i, image in linked:
        h, w = image.shape[1], image.shape[2]
        ref_pixels = h * w if i < len(keep_size) and keep_size[i] else REF_LATENT_MAX_PIXELS
        sizes = [fit_size(h, w, VLM_MAX_PIXELS)] + ([fit_size(h, w, ref_pixels, REF_SNAP)] if vae is not None else [])
        vl, *ref = fitted(image, sizes)
        images_vl.append(vl)
        if ref:
            ref_latents.append(encode_each(vae, ref[0][:, :, :, :3]))
        image_prompt += f"Picture {len(images_vl)}: <|vision_start|><|image_pad|><|vision_end|>"
    conditionings = []
    for f in range(frames):
        frame_vl = [vl if vl.shape[0] == 1 else vl[f:f + 1] for vl in images_vl]
        tokens = clip.tokenize(image_prompt + prompt, images=frame_vl, llama_template=KREA2_TEMPLATE)
        conditionings.append(clip.encode_from_tokens_scheduled(tokens))
    conditioning = conditionings[0] if frames == 1 else _joined(conditionings)
    if ref_latents:
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": ref_latents}, append=True)
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents_method": REF_METHOD})
    return conditioning


def _joined(conditionings):
    """One conditioning from one per frame (the same prompt and encoder, so the same entries and token counts): each
    entry's cond and the tensors beside it (pooled output, attention mask) joined into a batch, item i frame i's; any
    other value the first frame's."""
    import torch

    out = []
    for entries in zip(*conditionings):
        meta = {key: torch.cat([entry[1][key] for entry in entries]) if isinstance(value, torch.Tensor) else value
                for key, value in entries[0][1].items()}
        out.append([torch.cat([entry[0] for entry in entries]), meta])
    return out
