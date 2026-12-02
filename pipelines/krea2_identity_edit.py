"""Krea 2 Edit's flows: the model patch's references (Krea 2 Edit Model Patch) and the grounded prompt (Krea 2 Edit
Grounded Encode).

Derived from lbouaraba/comfyui-krea2edit v2.0.0 (https://github.com/lbouaraba/comfyui-krea2edit, commit 13ef60f),
Apache License, Version 2.0 (the license text is in THIRD_PARTY_NOTICES). Changed from the original: source_latent is
optional (no reference at all is an error); an image is read frame by frame (a half frame through libs/image's
float_frame); a custom system prompt goes through core's system_prompt argument, so braces in it are text (the
original's template formatting failed on them).

  - patch: a clone of the model with models/krea2/identity_edit's Edit wrapper. The references: the latents
    (process_latent_in) as they are, or on the pixel path (vae + source_image) each image fitted to the call's latent
    size in pixels (models/krea2/identity_edit.pixel_plan, bicubic with antialias) and VAE-encoded once per size;
    with target_latent the encode runs here, before sampling, so the VAE is not loaded inside the sampler run.
  - grounded_encode: the prompt with the images in Qwen3-VL's user turn (Krea 2's template, one vision block per
    image), each image's longer side at most grounding_px (core's area resize).
"""

import logging

import torch

PATCH = "[BCNodes] Krea 2 Edit Model Patch:"
VISION = "<|vision_start|><|image_pad|><|vision_end|>"


def encode_reference(image, vae, latent_h, latent_w, fit_mode, process_latent_in):
    """An IMAGE (B, H, W, C) as a reference for a target latent of latent_h x latent_w: cropped and resized by
    pixel_plan (float32, RGB, clamped to [0, 1]), VAE-encoded, process_latent_in. -> Reference with the crop's box."""
    import torch.nn.functional as F

    from ..libs.image import float_frame
    from ..models.krea2.identity_edit import Reference, box_of, pixel_plan

    b, height, width = image.shape[:3]
    crop, (nh, nw) = pixel_plan(height, width, latent_h, latent_w, fit_mode)
    y0, x0, ch, cw = crop
    pixels = torch.empty((b, nh, nw, 3), dtype=torch.float32, device=image.device)
    for i in range(b):
        frame = float_frame(image[i, y0:y0 + ch, x0:x0 + cw, :3]).float().movedim(-1, 0)[None]
        pixels[i] = F.interpolate(frame, size=(nh, nw), mode="bicubic", antialias=True)[0].movedim(0, -1)
    return Reference(process_latent_in(vae.encode(pixels.clamp_(0.0, 1.0))), box_of(crop, height, width))


class Sources:
    """The references of each model call: the latents as they are, or on the pixel path the images encoded for the
    call's latent size, each size once (cached on this patch, dropped with it)."""

    def __init__(self, process_latent_in, latents, vae, images, fit_mode):
        self.process_latent_in, self.latents = process_latent_in, latents
        self.vae, self.images, self.fit_mode = vae, images, fit_mode
        self.cache, self.primed, self.warned = {}, None, False

    def encoded(self, height, width):
        key = (height, width)
        if key not in self.cache:
            self.cache[key] = [encode_reference(image, self.vae, height, width, self.fit_mode, self.process_latent_in)
                               for image in self.images]
        return self.cache[key]

    def __call__(self, height, width):
        if not self.images:
            return self.latents
        if self.primed is not None and self.primed != (height, width) and not self.warned:
            self.warned = True
            logging.warning("%s target_latent is %dx%d px, the sampler runs at %dx%d px: the source images are "
                            "encoded inside the run. Link the latent the sampler samples.", PATCH,
                            self.primed[1] * 8, self.primed[0] * 8, width * 8, height * 8)
        return self.encoded(height, width)


def patch(model, source_latent, source_latent_b, ref_boost, ref_boost_a, ref_boost_mask, vae, source_image,
          source_image_b, fit_mode, target_latent, ref_position, ref_position_a):
    """-> a clone of `model` (Krea 2) with the Edit wrapper on the references the inputs give."""
    from comfy.model_base import Krea2
    from comfy.patcher_extension import WrappersMP

    from ..models.krea2.identity_edit import WRAPPER_KEY, Edit, Reference, Settings

    if not isinstance(model.model, Krea2):
        raise ValueError(f"Krea 2 Edit Model Patch: the model is {type(model.model).__name__}, not Krea 2. Link a "
                         "Krea 2 model (Turbo or Raw).")
    pixel = vae is not None and source_image is not None
    if not pixel:
        if source_latent is None:
            raise ValueError("Krea 2 Edit Model Patch: no reference. Link source_latent (the source image through "
                             "VAE Encode), or vae and source_image.")
        if fit_mode == "fit":
            logging.warning("%s fit_mode fit needs vae and source_image (the pixel path); the source latents take "
                            "the crop path.", PATCH)
    process_latent_in = model.model.process_latent_in
    latents = [] if pixel else [Reference(process_latent_in(latent["samples"]))
                                for latent in (source_latent, source_latent_b) if latent is not None]
    images = [image for image in (source_image, source_image_b) if image is not None] if pixel else []
    sources = Sources(process_latent_in, latents, vae, images, fit_mode)
    if pixel and target_latent is not None:
        sources.primed = tuple(target_latent["samples"].shape[-2:])
        sources.encoded(*sources.primed)
    elif pixel:
        logging.info("%s link target_latent (the latent the sampler samples) to encode the source images before "
                     "sampling; without it the VAE is loaded inside the sampler run.", PATCH)
    settings = Settings(sources, pixel and fit_mode == "fit", ref_position, ref_position_a, ref_boost, ref_boost_a,
                        ref_boost_mask)
    patched = model.clone()
    patched.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, Edit(settings))
    return patched


def grounding_image(image, grounding_px):
    """An IMAGE's RGB for the text encoder: its longer side brought to grounding_px when longer (core's area resize,
    frame by frame, float32), as it is otherwise; grounding_px 0 keeps every size."""
    from ..libs.image import fitted

    height, width = image.shape[1:3]
    if grounding_px and max(height, width) > grounding_px:
        s = grounding_px / max(height, width)
        return fitted(image[..., :3], [(round(height * s), round(width * s))])[0]
    return image[..., :3]


def grounded_encode(clip, prompt, image, image_b, grounding_px, system_prompt):
    """The prompt's conditioning: without `image` a plain encode with Krea 2's template; with it the images (image,
    then image_b) in the user turn before the prompt, and system_prompt (stripped, when not empty) in place of the
    template's system turn."""
    if image is None:
        return clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    from comfy.text_encoders.krea2 import KREA2_TEMPLATE

    images = [grounding_image(i, grounding_px) for i in (image, image_b) if i is not None]
    template = KREA2_TEMPLATE.replace("{}", VISION * len(images) + "{}")
    tokens = clip.tokenize(prompt, images=images, llama_template=template, system_prompt=system_prompt.strip())
    return clip.encode_from_tokens_scheduled(tokens)
