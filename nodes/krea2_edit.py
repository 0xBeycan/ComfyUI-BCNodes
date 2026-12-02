"""BC_TextEncodeKrea2OstrisEdit (Text Encode Krea 2 Ostris Edit), BC_Krea2OstrisEditModelPatch (Krea 2 Ostris Edit Model
Patch)

Reference images for Krea 2 edit LoRAs trained with ai-toolkit. Derived from ostris/ComfyUI-Krea2-Ostris-Edit,
Copyright (c) 2026 Ostris, LLC, MIT License (the license text is in THIRD_PARTY_NOTICES).

The text encode node: prompt + up to three images -> a conditioning with the images in the Qwen3-VL prompt and, with a
VAE, as reference latents with core's reference method index_timestep_zero (pipelines/krea2_edit.py). The model patch:
a clone whose diffusion model takes reference latents by that method by default (for reference latents from other
nodes, such as ReferenceLatent) and, with kv_cache, the cached reference pass (models/krea2/edit.py).
"""


class TextEncodeKrea2OstrisEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "Krea 2's text encoder (CLIPLoader type krea2), a checkpoint with the "
                                  "Qwen3-VL vision weights."}),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "Krea 2's VAE. Linked: each image is also a reference latent (up to 1 "
                                "megapixel, sides a multiple of 16). Not linked: the images go to the text encoder "
                                "only."}),
                "image1": ("IMAGE", {"tooltip": "Picture 1. Each image goes to the text encoder at up to 384 x 384 "
                                     "pixels in all."}),
                "image2": ("IMAGE", {"tooltip": "Picture 2 (numbered after the linked images before it)."}),
                "image3": ("IMAGE", {"tooltip": "Picture 3 (numbered after the linked images before it)."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea 2 edit", "krea2", "ostris", "reference image", "text encode"]
    DESCRIPTION = ("A prompt with up to three reference images for a Krea 2 edit LoRA trained with ai-toolkit. Each "
                   "image goes to the Qwen3-VL text encoder as 'Picture N' (up to 384 x 384 pixels) and, with a VAE, "
                   "is a reference latent (up to 1 megapixel) that core's Krea 2 model takes at timestep 0 "
                   "(index_timestep_zero). For a LoRA trained with kv_cache add Krea 2 Ostris Edit Model Patch with "
                   "kv_cache on.")

    def encode(self, clip, prompt, vae=None, image1=None, image2=None, image3=None):
        from ..pipelines.krea2_edit import encode

        return (encode(clip, prompt, vae, (image1, image2, image3)),)


class Krea2OstrisEditModelPatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The Krea 2 model. The input model is not changed; the output is a "
                                    "patched clone."}),
                "kv_cache": ("BOOLEAN", {"default": False, "tooltip":
                             "Cache the reference tokens' attention keys and values: one pass at timestep 0 per "
                             "sampler run, reused at every step, so the references do not ride along in each step. "
                             "Only for a LoRA trained with ai-toolkit's kv_cache model option (its reference tokens "
                             "attend only to each other); leave off for other edit LoRAs."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea 2 edit", "krea2", "ostris", "reference latent", "kv cache"]
    DESCRIPTION = ("Reference latents on a Krea 2 model by core's index_timestep_zero method, as ai-toolkit trains "
                   "them, also from nodes that set no method (ReferenceLatent). kv_cache: the references' attention "
                   "keys and values computed once per sampler run and reused at every step; only for a LoRA trained "
                   "with ai-toolkit's kv_cache option.")

    def patch(self, model, kv_cache):
        # as the pack's other MODEL nodes: nothing to patch
        if model is None:
            return (model,)
        from comfy.model_base import Krea2
        from comfy.patcher_extension import WrappersMP

        from ..models.krea2.edit import REF_METHOD, WRAPPER_KEY, Cache, RefKV, Reset

        if not isinstance(model.model, Krea2):
            raise ValueError(f"Krea 2 Ostris Edit Model Patch: the model is {type(model.model).__name__}, not Krea 2. "
                             "Link a Krea 2 model (Raw or Turbo).")
        patched = model.clone()
        patched.add_object_patch("diffusion_model.default_ref_method", REF_METHOD)
        patched.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
        patched.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, WRAPPER_KEY)
        if kv_cache:
            cache = Cache()
            patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, RefKV(cache))
            patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, WRAPPER_KEY, Reset(cache))
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "BC_TextEncodeKrea2OstrisEdit": TextEncodeKrea2OstrisEdit,
    "BC_Krea2OstrisEditModelPatch": Krea2OstrisEditModelPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_TextEncodeKrea2OstrisEdit": "Text Encode Krea 2 Ostris Edit",
    "BC_Krea2OstrisEditModelPatch": "Krea 2 Ostris Edit Model Patch",
}
