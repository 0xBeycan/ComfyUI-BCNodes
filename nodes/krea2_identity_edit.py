"""BC_Krea2EditModelPatch (Krea 2 Edit Model Patch), BC_Krea2EditGroundedEncode (Krea 2 Edit Grounded Encode)

Reference images for Krea 2 Identity Edit LoRAs. Derived from lbouaraba/comfyui-krea2edit v2.0.0
(https://github.com/lbouaraba/comfyui-krea2edit, commit 13ef60f), Apache License, Version 2.0 (the license text is in
THIRD_PARTY_NOTICES); the inputs, their defaults and the tooltips' content are the original's, the tooltips also naming
the inputs this port stops on when they would not be used (the original ignored them).

The model patch: a clone whose every model call sees the source image(s) as clean reference tokens beside the noisy
target (models/krea2/identity_edit.py, pipelines/krea2_identity_edit.py). The grounded encode: the edit instruction
encoded with the source image(s) in Qwen3-VL's prompt, as the LoRA is trained. Separate from the Krea 2 Ostris Edit
nodes, which are for ai-toolkit edit LoRAs.
"""


class Krea2EditModelPatch:
    @classmethod
    def INPUT_TYPES(cls):
        from ..models.krea2.identity_edit import FIT_MODES, REF_POSITIONS

        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The Krea 2 model, with the Identity Edit LoRA (a model-only LoRA "
                                    "loader). The input model is not changed; the output is a patched clone."}),
            },
            "optional": {
                "source_latent": ("LATENT", {"tooltip": "The source image through VAE Encode: the reference (RoPE "
                                             "frame 1). Not needed with vae + source_image, which take its place."}),
                "source_latent_b": ("LATENT", {"tooltip": "A second reference (the person in two-image edits): RoPE "
                                               "frame 2, the order the LoRA is trained on: scene first, person "
                                               "second."}),
                "ref_boost": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1000.0, "step": 0.01, "round": 0.001,
                                        "tooltip": "Reference fidelity: multiplies the target's attention to the LAST "
                                        "reference (the person in two-image edits, the only one otherwise). 1.0 = "
                                        "off, above 1 pulls harder toward the reference's appearance, below 1 "
                                        "loosens it. The best value depends on the LoRA."}),
                "ref_boost_a": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1000.0, "step": 0.01, "round": 0.001,
                                          "tooltip": "The same for the FIRST reference (the scene in two-image "
                                          "edits). 1.0 = off; with one reference it stays 1.0 (another value is an "
                                          "error)."}),
                "fit_mode": (FIT_MODES, {"default": FIT_MODES[0], "tooltip":
                             "How a source image fits an output of another aspect ratio: fit = resampled to the "
                             "target's grid, placed at a centred offset, as the LoRA is trained (use this; needs vae + "
                             "source_image); crop (legacy) = centre-cropped to the target's aspect, then resized (v1 / "
                             "v1.1 geometry, older weights only; source latents always take it)."}),
                "ref_boost_mask": ("MASK", {"tooltip": "A region of the (last) reference's source image to boost, "
                                            "e.g. the face; not linked = the whole reference. Needs ref_boost other "
                                            "than 1.0."}),
                "vae": ("VAE", {"tooltip": "Recommended with source_image: the pixel path, the source fitted in "
                                "pixels and encoded here for the size being sampled, sharp at any input / output "
                                "size."}),
                "source_image": ("IMAGE", {"tooltip": "The source as an IMAGE (with vae): takes the place of "
                                           "source_latent, fitted in pixels."}),
                "source_image_b": ("IMAGE", {"tooltip": "The second reference as an IMAGE (with vae and "
                                             "source_image)."}),
                "target_latent": ("LATENT", {"tooltip": "Recommended with vae + source_image (for them only): the "
                                             "latent the sampler samples. The sources are then encoded here, before "
                                             "sampling, instead of at the first step, where loading the VAE can "
                                             "push part of the diffusion model out of VRAM for the whole run."}),
                "ref_position": (REF_POSITIONS, {"default": REF_POSITIONS[0], "tooltip":
                                 "Where the LAST reference (the person in two-image edits, or the only image) sits in "
                                 "position space. aligned (trained) = pinned onto the output's layout, as the LoRA is "
                                 "trained. beside = next to the canvas: identity still flows, the layout pin is gone, "
                                 "so the person can be restaged more freely. bag of features = experimental, content "
                                 "without layout."}),
                "ref_position_a": (REF_POSITIONS, {"default": REF_POSITIONS[0], "tooltip":
                                   "The same for the FIRST reference (the scene in two-image edits); with one image it "
                                   "stays aligned (trained) (another value is an error). To put a person into a scene: "
                                   "scene aligned + person beside."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea 2 edit", "krea2", "identity edit", "krea2edit", "reference image"]
    DESCRIPTION = ("The source image(s) as clean reference tokens beside the noisy target at every model call, for a "
                   "Krea 2 Identity Edit LoRA: reference i on RoPE frame i, the target on frame 0, the current "
                   "timestep for all, only the target out. One or two references (scene, then person), each placed "
                   "aligned, beside or as a bag of features, with an optional attention boost.")

    def patch(self, model, source_latent=None, source_latent_b=None, ref_boost=1.0, ref_boost_a=1.0, fit_mode="fit",
              ref_boost_mask=None, vae=None, source_image=None, source_image_b=None, target_latent=None,
              ref_position="aligned (trained)", ref_position_a="aligned (trained)"):
        # as the pack's other MODEL nodes: nothing to patch
        if model is None:
            return (model,)
        from ..pipelines.krea2_identity_edit import patch

        return (patch(model, source_latent, source_latent_b, ref_boost, ref_boost_a, ref_boost_mask, vae, source_image,
                      source_image_b, fit_mode, target_latent, ref_position, ref_position_a),)


class Krea2EditGroundedEncode:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.krea2_identity_edit import GROUNDING_PX

        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "Krea 2's text encoder (CLIPLoader type krea2), a checkpoint with the "
                                  "Qwen3-VL vision weights."}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "The source image, in the prompt before the instruction. Not linked: "
                                    "a plain text encode."}),
                "image_b": ("IMAGE", {"tooltip": "A second reference (the person) for two-image edits, with image; the "
                                      "images in the order the LoRA is trained on: scene, person."}),
                "grounding_px": ("INT", {"default": GROUNDING_PX, "min": 0, "max": 4096, "step": 64, "tooltip":
                                 "The longest side given to Qwen3-VL; 0 = the image's own size. v1.2 is trained at "
                                 "384-768. Without an image it stays 768 (another value is an error)."}),
                "system_prompt": ("STRING", {"multiline": True, "default": "", "tooltip":
                                  "Advanced: replaces the system prompt (empty = the one the LoRA is trained with). "
                                  "Steers what the vision encoder attends to, e.g. facial identity detail. Needs an "
                                  "image (set without one, it is an error)."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea 2 edit", "krea2", "identity edit", "krea2edit", "grounded", "text encode"]
    DESCRIPTION = ("The edit instruction encoded with the source image(s) in Qwen3-VL's prompt, as a Krea 2 Identity "
                   "Edit LoRA is trained. With CFG above 1, encode the negative the same way: an empty prompt and the "
                   "same image(s).")

    def encode(self, clip, prompt, image=None, image_b=None, grounding_px=768, system_prompt=""):
        from ..pipelines.krea2_identity_edit import grounded_encode

        return (grounded_encode(clip, prompt, image, image_b, grounding_px, system_prompt),)


NODE_CLASS_MAPPINGS = {
    "BC_Krea2EditModelPatch": Krea2EditModelPatch,
    "BC_Krea2EditGroundedEncode": Krea2EditGroundedEncode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_Krea2EditModelPatch": "Krea 2 Edit Model Patch",
    "BC_Krea2EditGroundedEncode": "Krea 2 Edit Grounded Encode",
}
