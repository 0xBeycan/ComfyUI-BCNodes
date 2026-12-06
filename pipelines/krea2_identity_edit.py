"""Krea 2 Edit's flows: the model patch's references (Krea 2 Edit Model Patch) and the grounded prompt (Krea 2 Edit
Grounded Encode).

Derived from lbouaraba/comfyui-krea2edit v2.0.0 (https://github.com/lbouaraba/comfyui-krea2edit, commit 13ef60f),
Apache License, Version 2.0 (the license text is in THIRD_PARTY_NOTICES). Changed from the original: source_latent is
optional (no reference at all is an error); an input the node would not use is an error that says what to link (the
original ignored it: source_latent / source_latent_b beside the pixel path, a pixel path missing vae or source_image,
source_image_b without it, target_latent without it, fit_mode fit on latents, ref_boost_mask with ref_boost 1, the
first reference's dials with one reference; image_b without image, system_prompt or grounding_px without an image); an
image input holding a batch is an error (the original encoded a source batch as one video with Krea 2's VAE, and core's
text encoder takes a batch's first image only); an
image is read frame by frame (a half frame through libs/image's float_frame); a custom system prompt goes through core's
system_prompt argument, so braces in it are text (the original's template formatting failed on them).

  - patch: a clone of the model with models/krea2/identity_edit's Edit and Prepare wrappers. The references: the latents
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
GROUNDING_PX = 768  # Krea 2 Edit Grounded Encode's default: the longest side given to Qwen3-VL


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

    def sizes(self, height, width):
        """The references' latent sizes (h, w) for a height x width latent, without encoding: the latents' own, or on
        the pixel path each image's fitted pixels / 8 (Krea 2's VAE)."""
        from ..models.krea2.identity_edit import pixel_plan

        if not self.images:
            return [tuple(ref.latent.shape[-2:]) for ref in self.latents]
        return [tuple(side // 8 for side in pixel_plan(*image.shape[1:3], height, width, self.fit_mode)[1])
                for image in self.images]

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
    """-> a clone of `model` (Krea 2) with the Edit and Prepare wrappers on the references the inputs give. An input
    the patch would not use is an error."""
    from comfy.model_base import Krea2
    from comfy.patcher_extension import WrappersMP

    from ..models.krea2.identity_edit import REF_POSITIONS, WRAPPER_KEY, Edit, Prepare, Reference, Settings

    def fail(message):
        raise ValueError(f"Krea 2 Edit Model Patch: {message}")

    if not isinstance(model.model, Krea2):
        fail(f"the model is {type(model.model).__name__}, not Krea 2. Link a Krea 2 model (Turbo or Raw).")
    if source_image is not None and vae is None:
        fail("source_image is linked without vae; the pixel path needs both. Link Krea 2's VAE to vae, or unlink "
             "source_image and link source_latent.")
    if vae is not None and source_image is None:
        fail("vae is linked without source_image; the pixel path needs both. Link the source image to source_image, "
             "or unlink vae.")
    pixel = vae is not None
    if pixel:
        batches = [f"{name} holds {image.shape[0]} images" for name, image in (("source_image", source_image),
                                                                              ("source_image_b", source_image_b))
                   if image is not None and image.shape[0] > 1]
        if batches:
            fail(f"{' and '.join(batches)}; a reference takes one image (Krea 2's VAE would read the batch as the frames "
                 "of one video). Link one image per input.")
        unused = [name for name, value in (("source_latent", source_latent), ("source_latent_b", source_latent_b))
                  if value is not None]
        if unused:
            one = len(unused) == 1
            fail(f"{' and '.join(unused)} {'is' if one else 'are'} not used on the pixel path (vae + source_image), "
                 "where the images are the references (a second one as source_image_b). Unlink "
                 f"{'it' if one else 'them'}, or unlink vae and source_image to sample from the latents.")
    else:
        if source_image_b is not None:
            fail("source_image_b is linked without vae and source_image; it is the pixel path's second image. Link "
                 "vae and source_image, or give the second reference as source_latent_b.")
        if source_latent is None:
            fail("source_latent_b is linked without source_latent. Link the first reference (the scene) to "
                 "source_latent, or move this one to source_latent." if source_latent_b is not None else
                 "no reference. Link source_latent (the source image through VAE Encode), or vae and source_image.")
        if target_latent is not None:
            fail("target_latent is for the pixel path (vae + source_image), which encodes the source images at its "
                 "size. Unlink it, or link vae and source_image.")
        if fit_mode == "fit":
            fail("fit_mode fit needs the pixel path (vae + source_image); source latents are centre-cropped to the "
                 "output's aspect. Set fit_mode to crop (legacy), or link vae and source_image.")
    if ref_boost_mask is not None and ref_boost == 1.0:
        fail("ref_boost_mask limits ref_boost to a region of the last reference, and ref_boost is 1.0 (off). Set "
             "ref_boost, or unlink ref_boost_mask.")
    if (source_image_b if pixel else source_latent_b) is None:
        dials = [name for name, on in (("ref_boost_a", ref_boost_a != 1.0),
                                       ("ref_position_a", ref_position_a != REF_POSITIONS[0])) if on]
        if dials:
            fail(f"{' and '.join(dials)} {'is' if len(dials) == 1 else 'are'} for the first of two references, and "
                 f"there is one. Link a second reference ({'source_image_b' if pixel else 'source_latent_b'}), or set "
                 f"ref_boost_a back to 1.0 and ref_position_a to {REF_POSITIONS[0]}.")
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
    settings = Settings(sources, sources.sizes, pixel and fit_mode == "fit", ref_position, ref_position_a, ref_boost,
                        ref_boost_a, ref_boost_mask)
    patched, edit = model.clone(), Edit(settings)
    for kind, wrapper in ((WrappersMP.DIFFUSION_MODEL, edit), (WrappersMP.PREPARE_SAMPLING, Prepare(edit))):
        patched.remove_wrappers_with_key(kind, WRAPPER_KEY)
        patched.add_wrapper_with_key(kind, WRAPPER_KEY, wrapper)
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
    template's system turn. An input the encode would not use is an error."""
    if image is None:
        unused = [message for on, message in (
            (image_b is not None, "image_b is linked without image: link the first image (the scene) to image, or "
                                  "move this one to image"),
            (bool(system_prompt.strip()), "system_prompt is set without image; it replaces the system turn of the "
                                          "grounded prompt only: link image, or clear system_prompt"),
            (grounding_px != GROUNDING_PX, f"grounding_px is {grounding_px} without image; it sizes the images for the "
                                           f"text encoder: link image, or set it back to {GROUNDING_PX}")) if on]
        if unused:
            raise ValueError("Krea 2 Edit Grounded Encode: " + "; ".join(unused) + ".")
        return clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    from comfy.text_encoders.krea2 import KREA2_TEMPLATE

    batches = [f"{name} holds {i.shape[0]} images" for name, i in (("image", image), ("image_b", image_b))
               if i is not None and i.shape[0] > 1]
    if batches:
        raise ValueError(f"Krea 2 Edit Grounded Encode: {' and '.join(batches)}; the text encoder takes one image per "
                         "input (the first of a batch only). Link one image per input.")
    images = [grounding_image(i, grounding_px) for i in (image, image_b) if i is not None]
    template = KREA2_TEMPLATE.replace("{}", VISION * len(images) + "{}")
    tokens = clip.tokenize(prompt, images=images, llama_template=template, system_prompt=system_prompt.strip())
    return clip.encode_from_tokens_scheduled(tokens)
