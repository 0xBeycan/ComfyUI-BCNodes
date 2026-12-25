"""BC_Krea2Sampler (Krea 2 Sampler)

The whole Krea 2 generation in one node and one sampler run: Krea 2 Shift (auto), the style
reference LoRA, the depth or pose control, Text Encode Krea 2 Ostris Edit's encode (a plain Krea 2 encode without a
reference), core's KSampler, VAE Decode and VAE DeGrid. A node that picks a flow and calls each feature's existing
pipelines and models (as Krea 2 Control does); nothing of theirs is restated here.

One sampler run, the features in step windows (libs/step_window: each resolved against the run's own schedule at
every model call): a control (depth or pose: its LoRA and its map) runs the first control_end of the steps, the style
reference (its LoRA and its image) steps style_start to style_end. A feature in part of the steps runs beside the
weights on libs/bypass_lora's engine, at its strength inside its window and 0 outside, and the prompt is encoded once
for each set of references the steps use, the call's own picked by CondSwitch; a feature in every step is merged and
the run is the one the node made before the windows. The control LoRAs were trained at about 1 megapixel: run to the
end above that, they overcook the texture and colour (depth) and saturate it (pose), while the first steps already fix
the composition. Pose runs with the Ostris edit kv_cache on the pose map only (the LoRA was
trained with it; without it the pose map leaks into the image; the style image, Picture 1 when both are on, stays in
core's own pass, as the style LoRA was trained) and its reference latent at the latent's own size (core gives a reference the y /
x grid of the image from 0, so a 1 megapixel map behind a larger latent lands in its top-left part). Pose's photo is
fitted to the latent's size (cover, centre crop) before the detection, as Depth Anything fits it for depth.

The outputs feed a detailer (Face Detailer, say): `model` is a second clone with the shift and the style LoRA merged
at style_strength (no window, no control), `positive` the positive with the style reference only (no pose map),
`negative` its negative. That positive is the sampling one's for those steps when the run uses it, otherwise an encode
of its own, run only when `positive` or (below cfg 2) `negative` is linked.
"""

from .common import LINK_INPUTS, LastResult, drop_unwanted, heavy_wanted, wants

NODE = "Krea 2 Sampler"
PREFIX = f"[BCNodes] {NODE}:"
PRESETS = ("turbo", "raw")  # web/js/krea2_sampler.js fills steps and cfg from it: turbo 8 / 1.0, raw 52 / 4.5
CONTROLS = ("none", "depth", "pose")
NEGATIVE_CFG = 2.0  # below it the negative is the positive zeroed out (Krea 2 Shift's auto turbo side)
DEPTH_RESOLUTION = 518  # Depth Anything's default: the short side V2 was trained at
DEGRID = ("auto", 0.02, True)  # VAE DeGrid's defaults: mode, limit, skip_when_clean
CONTROL_END = 0.5  # the share of the steps the control runs (claude-tests A/B on Turbo 8 steps, 1664x2496 and 832x1248)
REFS_KEY = "bcnodes_krea2_refs"  # a sampling cond's (style image, pose map) tag, for CondSwitch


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
                            "into models/loras/krea_2 when missing."}),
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
                "style_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                                "The share of the steps before the style reference (its LoRA and its image) starts: "
                                "steps x style_start, rounded. 0: from the first step. Not used when style is off."}),
                "style_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                              "The share of the steps after which the style reference stops: steps x style_end, "
                              "rounded. 1: to the last step. Must leave at least one step after style_start."}),
                "degrid": ("BOOLEAN", {"default": True, "tooltip":
                           "VAE DeGrid on the decoded image at its defaults (auto, limit 0.02, clean images left "
                           "unchanged)."}),
                "positive": ("STRING", {"multiline": True, "dynamicPrompts": True, "tooltip":
                             "The prompt, encoded with the enabled references (style image, then pose map, as "
                             "Picture 1, 2): once, or once for each set of references the steps use when a feature "
                             "runs in part of the steps."}),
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
                   "reference, the prompt encoding, KSampler, VAE Decode and VAE DeGrid, in one sampler run. The "
                   "control runs the first control_end of the steps, the style style_start to style_end. preset fills "
                   "steps and cfg (turbo 8 / 1.0, raw 52 / 4.5). The model, positive and negative outputs carry the "
                   "style only, for a detailer.")

    def sample(self, model, clip, vae, latent, seed, preset, steps, cfg, sampler_name, scheduler, control,
               control_strength, control_end, style, style_strength, style_start, style_end, degrid, positive, negative,
               control_image=None, style_image=None, prompt_graph=None, unique_id=None):
        import logging

        from ..libs.bypass_lora import Row, add_bypass
        from ..libs.reuse import step as reuse_step
        from ..libs.sampling import decode, ksampler, undecoded, zero_out
        from ..libs.step_window import CondSwitch, Window
        from ..models.krea2.shift import TURBO_MU, put_on, run_mu
        from ..models.krea2.weights import FILES, lora_path
        from ..pipelines.krea2_edit import encode
        from ..pipelines.lora import lora_patches, put_patches

        if control != "none":
            what = "a photo to take the depth from" if control == "depth" else "a photo of the person"
            _one_image(control_image, "control_image", f"control {control}", f"{what}, or set control to none")
        # the steps each feature runs: the control's [0, steps x control_end), the style's [x start, x end)
        control_window = Window(0, steps if control == "none" else max(1, min(steps, round(steps * control_end))), steps)
        style_window = Window(round(steps * style_start), round(steps * style_end), steps)
        if style:
            _one_image(style_image, "style_image", "style", "the style reference image, or turn style off")
            if style_window.last <= style_window.first:
                raise ValueError(f"{NODE}: style_start {style_start:g} and style_end {style_end:g} leave no step of "
                                 f"{steps} to the style (steps {style_window.first + 1} to {style_window.last}): set "
                                 "style_end above style_start, or turn style off.")
        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        ratio = vae.spacial_compression_encode()
        latent_height, latent_width = latent["samples"].shape[-2:]
        height, width = latent_height * ratio, latent_width * ratio

        # two clones of the input: the one sampled, and the model output (shift and style only)
        sampling, output_model = model.clone(), model.clone()
        for patched in (sampling, output_model):
            put_on(patched, "auto", TURBO_MU)
        notes, pose_map, depth_map = [], None, None
        if style:
            path = lora_path("style", NODE)
            patches, _ = lora_patches(sampling, path, NODE, FILES["style"])
            put_patches(output_model, patches, style_strength, NODE, FILES["style"])
            if style_window.whole:
                put_patches(sampling, patches, style_strength, NODE, FILES["style"])
            else:
                add_bypass(sampling, patches, Row(NODE, FILES["style"], style_strength,
                                                  style_window.strength(style_strength)))
            notes.append(f"style at {style_strength:g} (LoRA {path})")
        # a window that is not the whole run: the feature beside the weights, on in its steps only
        partial = None if control_window.whole else control_window
        control_path = None
        if control != "none":
            control_path = lora_path(control, NODE)
            control_map = reuse_step(_LAST_MAP, (control_image,), (control, height, width),
                               lambda: _control_map(control, control_image, height, width),
                               f"{NODE}: {control} map reused (inputs unchanged)")
            if control == "pose":
                pose_map = control_map
                notes.append(f"pose at {control_strength:g} (LoRA {control_path}, kv_cache)")
            else:
                depth_map = control_map
                notes.append(f"depth at {control_strength:g} (LoRA {control_path})")

        def refs_at(step):
            """(style image, pose map) in the conditioning of `step`."""
            return (style and style_window.first <= step < style_window.last,
                    control == "pose" and step < control_window.last)

        def encoded(tag):
            images = ((style_image,) if tag[0] else ()) + ((pose_map,) if tag[1] else ())
            return encode(clip, positive, vae if images else None, images,
                          keep_size=((False,) if tag[0] else ()) + ((True,) if tag[1] else ()))

        # the sets of references the steps use, in step order
        tags = tuple(dict.fromkeys(refs_at(step) for step in range(steps)))
        zeroed = cfg < NEGATIVE_CFG
        if zeroed and negative.strip():
            logging.info("%s cfg %g is below %g: the negative is the positive zeroed out, the negative prompt is not "
                         "used", PREFIX, cfg, NEGATIVE_CFG)

        def encode_all():
            """(the encode of each tag, the sampling conditioning, its negative): the prompt encoded once for each set
            of references the steps use; several: each cond tagged, the call's own picked by CondSwitch."""
            variants = {tag: encoded(tag) for tag in tags}
            if len(variants) == 1:
                (cond,) = variants.values()
            else:
                cond = [[c, {**meta, REFS_KEY: tag}] for tag, variant in variants.items() for c, meta in variant]
            return variants, cond, zero_out(cond) if zeroed else encode(clip, negative, None, ())

        style_input = style_image if style else None
        variants, cond, uncond = reuse_step(_LAST_ENCODE, (clip, vae, style_input, pose_map),
                                      (positive, tags, zeroed, None if zeroed else negative), encode_all,
                                      f"{NODE}: prompt encode reused (inputs unchanged)")
        # the style-only conditioning (the detailer outputs'): the sampling one of those steps, else its own encode
        plain = (style, False)
        plain_cond = variants.get(plain)
        if plain_cond is None and (wants(wanted, "positive") or (zeroed and wants(wanted, "negative"))):
            plain_cond = reuse_step(_LAST_PLAIN, (clip, vae, style_input), (positive, style), lambda: encoded(plain),
                              f"{NODE}: style-only encode reused (inputs unchanged)")
        plain_uncond = (zero_out(plain_cond) if plain_cond is not None else None) if zeroed else uncond
        mu, side = run_mu("auto", TURBO_MU, cfg, latent_height, latent_width)
        order = " | ".join(", ".join(f"Picture {i} {name}" for i, name in enumerate(
            [name for name, on in zip(("style image", "pose map"), tag) if on], 1)) or "none" for tag in variants)
        span = "" if control == "none" else f"; control for steps 1-{control_window.last} of {steps}"
        if style and not style_window.whole:
            span += f"; style for steps {style_window.first + 1}-{min(style_window.last, steps)} of {steps}"
        logging.info("%s preset %s, steps %d, cfg %g; shift auto -> %s, mu %.4f; %s%s; references: %s; degrid %s",
                     PREFIX, preset, steps, cfg, side, mu, ", ".join(notes) or "no control, no style", span, order,
                     "on" if degrid else "off")

        def sample_now():
            """The control on the sampling clone, then core's KSampler."""
            if control == "pose":
                from ..models.krea2.edit import put_on as put_kv_cache
                from ..pipelines.lora import add_bypass_lora, add_lora

                # the kv_cache for the pose map (the last reference) only: the style image (trained without it) stays
                # in core's own pass
                put_kv_cache(sampling, True, keep=-1, window=partial)
                if partial is None:
                    add_lora(sampling, control_path, control_strength, NODE, FILES["pose"], with_metadata=False)
                else:
                    add_bypass_lora(sampling, control_path, control_strength, NODE, FILES["pose"],
                                    with_metadata=False, schedule=partial.strength(control_strength))
            if control == "depth":
                from ..pipelines.krea2_control import apply_depth

                apply_depth(sampling, control_path, FILES["depth"], control_strength, vae, depth_map, latent, NODE, partial)
            if len(variants) > 1:
                from comfy.patcher_extension import WrappersMP

                sampling.add_wrapper_with_key(WrappersMP.CALC_COND_BATCH, REFS_KEY,
                                              CondSwitch(REFS_KEY, lambda sigma, run: refs_at(_step(sigma, run))))
            return ksampler(sampling, seed, steps, cfg, sampler_name, scheduler, cond, uncond, latent)

        # the sampling clone is built from these: the model, the control (its map, encoded by the VAE for depth),
        # the style and the step windows the conditioning switches on
        sample_key = (seed, steps, cfg, sampler_name, scheduler, control, control_strength,
                      None if control == "none" else control_end, style,
                      (style_strength, style_start, style_end) if style else None)
        sampled = reuse_step(_LAST_SAMPLED, (model, latent, cond, uncond, vae, depth_map), sample_key, sample_now,
                       f"{NODE}: sampling reused (inputs unchanged)")
        if wants(wanted, "image"):
            image = reuse_step(_LAST_DECODE, (vae, sampled), (), lambda: decode(vae, sampled),
                         f"{NODE}: decode reused (inputs unchanged)")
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


def _control_map(control, control_image, height, width):
    """The control's map of `control_image` at height x width px: pose, Pose Detection's map (ViTPose-H, its defaults)
    of the photo fitted to that size (cover, centre crop, as the depth map); depth, Depth Anything V2 Small's (near =
    white) at that size."""
    if control == "depth":
        from ..pipelines.depth_anything import estimate

        return estimate(control_image, "v2-small", DEPTH_RESOLUTION, (height, width))
    import torch

    from ..libs.resize import resize_image
    from ..models.pose.loader import load_pose_models
    from ..pipelines.pose import pose_detection

    detector, vitpose = load_pose_models()
    photo = resize_image(control_image, None, width, height, "bicubic", "crop", "0, 0, 0", "center", 1,
                         torch.device("cpu"), want_mask=False)[0]
    return pose_detection(photo, detector, vitpose)[0]


# The last step results (nodes/common.LastResult): the control map (control_image, control, the latent's size), the
# prompt encodes (the CLIP, the VAE, the reference images, the prompt texts, the sets of references the steps use), the
# style-only encode, the sampled latent (the model, the latent, the conditioning, the control, the style, the sampler
# widgets) and its decode (the VAE). degrid and preset decide none: they re-run the node and reuse all of them.
_LAST_MAP = LastResult()
_LAST_ENCODE = LastResult()
_LAST_PLAIN = LastResult()
_LAST_SAMPLED = LastResult()
_LAST_DECODE = LastResult()


def _step(sigma, run_sigmas):
    """The step of a call (libs/step_window.step_of); outside a sampler run, an error."""
    from ..libs.step_window import step_of

    if run_sigmas is None:
        raise RuntimeError(f"{NODE}: the conditioning was asked outside a sampler run.")
    return step_of(sigma, run_sigmas)


NODE_CLASS_MAPPINGS = {
    "BC_Krea2Sampler": Krea2Sampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_Krea2Sampler": "Krea 2 Sampler",
}
