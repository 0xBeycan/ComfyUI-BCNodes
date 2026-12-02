"""BC_Krea2Sampler (Krea 2 Sampler)

The whole Krea 2 generation in one node, the prompt encoded once whatever is on: Krea 2 Shift (auto), the style
reference LoRA, the depth or pose control, Text Encode Krea 2 Ostris Edit's encode (a plain Krea 2 encode without a
reference), core's KSampler, VAE Decode and VAE DeGrid. A node that picks a flow and calls each feature's existing
pipelines and models (as Krea 2 Control does); nothing of theirs is restated here.

A control (depth or pose: its LoRA and its map) runs the first control_end of the steps; the rest runs on the second
clone (the shift and the style LoRA only) with the style-only conditioning. The control LoRAs were trained at about 1
megapixel: run to the end above that, they overcook the texture and colour (depth) and saturate it (pose), while the
first steps already fix the composition. Pose runs with the Ostris edit kv_cache on the pose map only (the LoRA was
trained with it; without it the pose map leaks into the image; the style image, Picture 1 when both are on, stays in
core's own pass, as the style LoRA was trained) and its reference latent at the latent's own size (core gives a reference the y /
x grid of the image from 0, so a 1 megapixel map behind a larger latent lands in its top-left part). Pose's photo is
fitted to the latent's size (cover, centre crop) before the detection, as Depth Anything fits it for depth.

The outputs feed a detailer (Face Detailer, say): `model` is that second clone, `positive` the positive with the style
reference only (no pose map), `negative` its negative. With pose on, that positive is an encode of its own, run only
when the control hands over to it, or `positive` or (below cfg 2) `negative` is linked.
"""

from .common import LINK_INPUTS, drop_unwanted, heavy_wanted, wants

NODE = "Krea 2 Sampler"
PREFIX = f"[BCNodes] {NODE}:"
PRESETS = ("turbo", "raw")  # web/js/krea2_sampler.js fills steps and cfg from it: turbo 8 / 1.0, raw 52 / 4.5
CONTROLS = ("none", "depth", "pose")
NEGATIVE_CFG = 2.0  # below it the negative is the positive zeroed out (Krea 2 Shift's auto turbo side)
DEPTH_RESOLUTION = 518  # Depth Anything's default: the short side V2 was trained at
DEGRID = ("auto", 0.02, True)  # VAE DeGrid's defaults: mode, limit, skip_when_clean
CONTROL_END = 0.5  # the share of the steps the control runs (claude-tests A/B on Turbo 8 steps, 1664x2496 and 832x1248)


def _one_image(image, name, needed_by, what):
    """Stop when `image`, needed by `needed_by`, is missing or holds more than one image."""
    if image is None:
        raise ValueError(f"{NODE}: {needed_by} needs {name}: connect {what}.")
    if image.shape[0] != 1:
        raise ValueError(f"{NODE}: {name} holds {image.shape[0]} images; one image expected.")


class Krea2Sampler:
    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers

        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The Krea 2 model (Raw or Turbo). Not changed: the node samples a "
                                    "clone with Krea 2 Shift (auto) and the enabled LoRAs."}),
                "clip": ("CLIP", {"tooltip": "Krea 2's text encoder (Qwen3-VL)."}),
                "vae": ("VAE", {"tooltip": "Krea 2's VAE: decodes the result, encodes the depth map and the reference "
                                "images."}),
                "latent": ("LATENT", {"tooltip": "The latent to sample, such as an Empty Latent Image; the depth and "
                                      "pose maps are made at its pixel size."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True,
                                 "tooltip": "The noise seed, as KSampler's."}),
                "preset": (list(PRESETS), {"default": "turbo", "tooltip":
                           "Fills steps and cfg when changed: turbo 8 steps at cfg 1.0 (Krea 2 Turbo), raw 52 steps at "
                           "cfg 4.5 (Krea 2 Raw, the official guidance 3.5 as ComfyUI's cfg). Loading a workflow keeps "
                           "its saved steps and cfg; the sampler always uses steps and cfg."}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 10000, "tooltip": "Sampling steps, as KSampler's."}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip":
                        "As KSampler's. Below 2: Krea 2 Shift's turbo side (mu 1.15) and the negative is the positive "
                        "zeroed out (the negative prompt is not used). 2 or more: the raw side (mu from the latent's "
                        "size) and the negative prompt encoded."}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "control": (list(CONTROLS), {"default": "none", "tooltip":
                            "none: control_image is ignored. depth: Depth Anything V2 Small makes the depth map "
                            "(near = white) of control_image at the latent's size, and the depth control LoRA "
                            "samples beside it. pose: Pose Detection's pose map (ViTPose-H, its defaults) of "
                            "control_image fitted to the latent's size (cover, centre crop), as a reference image of "
                            "the pose LoRA at that size, with the Ostris edit kv_cache. The LoRA files are downloaded "
                            "into models/loras/krea2 when missing."}),
                "control_strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01, "tooltip":
                                     "The depth or pose LoRA's strength."}),
                "control_end": ("FLOAT", {"default": CONTROL_END, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip":
                                "The share of the steps the control (its LoRA and its map) runs: steps x control_end, "
                                "rounded, at least 1. The first steps set the composition and the pose; the rest run "
                                "without the control, which keeps the texture and colour of a run without it. 1 runs "
                                "the control to the end (the control LoRAs were trained at about 1 megapixel; above "
                                "that, to the end, they overcook the image). Not used when control is none."}),
                "style": ("BOOLEAN", {"default": False, "tooltip":
                          "On: the style reference LoRA at style_strength, with style_image as a reference image. "
                          "Off: style_image is ignored."}),
                "style_strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01, "tooltip":
                                   "The style reference LoRA's strength."}),
                "degrid": ("BOOLEAN", {"default": True, "tooltip":
                           "VAE DeGrid on the decoded image at its defaults (auto, limit 0.02, clean images left "
                           "unchanged)."}),
                "positive": ("STRING", {"multiline": True, "dynamicPrompts": True, "tooltip":
                             "The prompt, encoded once with the enabled references (style image, then pose map, as "
                             "Picture 1, 2)."}),
                "negative": ("STRING", {"multiline": True, "dynamicPrompts": True, "tooltip":
                             "Used at cfg 2 or more (a plain encode, no references); ignored below it."}),
            },
            "optional": {
                "control_image": ("IMAGE", {"tooltip": "One image, preprocessed by the node: a photo for depth, a "
                                            "photo of the person for pose. Needed by depth and pose; none ignores it."}),
                "style_image": ("IMAGE", {"tooltip": "One style reference image. Needed when style is on; ignored "
                                          "when it is off."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "LATENT", "MODEL", "CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("image", "latent", "model", "positive", "negative")
    # nodes/common.py: image not decoded, positive and negative not encoded when nothing links them
    HEAVY_OUTPUTS = ("image", "positive", "negative")
    OUTPUT_TOOLTIPS = ("The decoded image (VAE DeGrid on it when degrid is on).", "The sampled latent.",
                       "For a detailer: the input model with Krea 2 Shift and the style LoRA (no control).",
                       "For a detailer: the positive with the style reference only (no pose map).",
                       "For a detailer: that positive's negative (zeroed out below cfg 2).")
    FUNCTION = "sample"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea 2 sampler", "krea2", "ksampler", "sampler", "depth", "pose", "style"]
    DESCRIPTION = ("Krea 2 generation in one node: Krea 2 Shift (auto), the optional depth or pose control and style "
                   "reference, the prompt encoded once, KSampler, VAE Decode and VAE DeGrid. The control runs the first "
                   "control_end of the steps. preset fills steps and cfg (turbo 8 / 1.0, raw 52 / 4.5). The model, "
                   "positive and negative outputs carry the style only, for a detailer.")

    def sample(self, model, clip, vae, latent, seed, preset, steps, cfg, sampler_name, scheduler, control,
               control_strength, control_end, style, style_strength, degrid, positive, negative, control_image=None,
               style_image=None, prompt_graph=None, unique_id=None):
        import logging

        from ..libs.sampling import decode, ksampler, undecoded, zero_out
        from ..models.krea2.shift import TURBO_MU, put_on, run_mu
        from ..models.krea2.weights import FILES, lora_path
        from ..pipelines.krea2_edit import encode
        from ..pipelines.lora import add_lora, lora_patches, put_patches

        if control != "none":
            what = "a photo to take the depth from" if control == "depth" else "a photo of the person"
            _one_image(control_image, "control_image", f"control {control}", f"{what}, or set control to none")
        if style:
            _one_image(style_image, "style_image", "style", "the style reference image, or turn style off")
        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        ratio = vae.spacial_compression_encode()
        latent_height, latent_width = latent["samples"].shape[-2:]
        height, width = latent_height * ratio, latent_width * ratio

        # two clones of the input: the one sampled, and the model output (shift and style only)
        sampling, output_model = model.clone(), model.clone()
        for patched in (sampling, output_model):
            put_on(patched, "auto", TURBO_MU)
        notes, references = [], []
        if style:
            path = lora_path("style", NODE)
            patches, _ = lora_patches(sampling, path, NODE, FILES["style"], log_clean=True)
            for patched in (sampling, output_model):
                put_patches(patched, patches, style_strength)
            notes.append(f"style at {style_strength:g} (LoRA {path})")
        if style:
            references.append(("style image", style_image))
        if control == "pose":
            import torch

            from ..libs.resize import resize_image
            from ..models.krea2.edit import put_on as put_kv_cache
            from ..models.pose.loader import load_pose_models
            from ..pipelines.pose import pose_detection

            path = lora_path("pose", NODE)
            # the kv_cache for the pose map only: the style image (trained without it) stays in core's own pass
            put_kv_cache(sampling, True, keep=len(references))
            add_lora(sampling, path, control_strength, NODE, FILES["pose"], log_clean=True, with_metadata=False)
            detector, vitpose = load_pose_models()
            # the photo fitted to the latent's pixel size (cover, centre crop, as the depth map), the map drawn at it
            photo = resize_image(control_image, None, width, height, "bicubic", "crop", "0, 0, 0", "center", 1,
                                 torch.device("cpu"), want_mask=False)[0]
            references.append(("pose map", pose_detection(photo, detector, vitpose)[0]))
            notes.append(f"pose at {control_strength:g} (LoRA {path}, kv_cache)")
        if control == "depth":
            from ..pipelines.depth_anything import estimate
            from ..pipelines.krea2_control import apply_depth

            path = lora_path("depth", NODE)
            depth_map = estimate(control_image, "v2-small", DEPTH_RESOLUTION, (height, width))
            apply_depth(sampling, path, FILES["depth"], control_strength, vae, depth_map, latent, NODE)
            notes.append(f"depth at {control_strength:g} (LoRA {path})")

        cond = encode(clip, positive, vae if references else None, tuple(image for _, image in references),
                      keep_size=tuple(name == "pose map" for name, _ in references))
        zeroed = cfg < NEGATIVE_CFG
        if zeroed and negative.strip():
            logging.info("%s cfg %g is below %g: the negative is the positive zeroed out, the negative prompt is not "
                         "used", PREFIX, cfg, NEGATIVE_CFG)
        uncond = zero_out(cond) if zeroed else encode(clip, negative, None, ())
        # the control's steps; the rest on the second clone with the style-only conditioning
        control_steps = steps if control == "none" else max(1, min(steps, round(steps * control_end)))
        handover = control_steps < steps
        # the style-only conditioning (stage two's, the detailer outputs'): the sampling one unless it holds the pose map
        plain_cond, plain_uncond = cond, uncond
        if control == "pose" and (handover or wants(wanted, "positive") or (zeroed and wants(wanted, "negative"))):
            plain_cond = encode(clip, positive, vae, (style_image,)) if style else encode(clip, positive, None, ())
            plain_uncond = zero_out(plain_cond) if zeroed else uncond
        mu, side = run_mu("auto", TURBO_MU, cfg, latent_height, latent_width)
        order = ", ".join(f"Picture {i} {name}" for i, (name, _) in enumerate(references, 1)) or "none"
        span = "" if control == "none" else f"; control for steps 1-{control_steps} of {steps}"
        logging.info("%s preset %s, steps %d, cfg %g; shift auto -> %s, mu %.4f; %s%s; references: %s; degrid %s",
                     PREFIX, preset, steps, cfg, side, mu, ", ".join(notes) or "no control, no style", span, order,
                     "on" if degrid else "off")

        if handover:
            first = ksampler(sampling, seed, steps, cfg, sampler_name, scheduler, cond, uncond, latent,
                             last_step=control_steps)
            sampled = ksampler(output_model, seed, steps, cfg, sampler_name, scheduler, plain_cond, plain_uncond, first,
                               disable_noise=True, start_step=control_steps, force_full_denoise=True)
        else:
            sampled = ksampler(sampling, seed, steps, cfg, sampler_name, scheduler, cond, uncond, latent)
        if wants(wanted, "image"):
            image = decode(vae, sampled)
            if degrid:
                from ..libs.degrid import degrid as remove_grid
                from ..libs.degrid import report_text

                image, _, reports = remove_grid(image, *DEGRID, False)
                logging.info("%s %s", PREFIX, report_text(reports, DEGRID[0]))
        else:
            image = undecoded(vae, sampled)

        out_positive = plain_cond if wants(wanted, "positive") else []
        out_negative = plain_uncond if wants(wanted, "negative") else []
        return drop_unwanted(type(self), (image, sampled, output_model, out_positive, out_negative), wanted)


NODE_CLASS_MAPPINGS = {
    "BC_Krea2Sampler": Krea2Sampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_Krea2Sampler": "Krea 2 Sampler",
}
