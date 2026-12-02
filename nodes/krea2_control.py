"""BC_Krea2ControlLoRALoader (Krea 2 Control LoRA Loader), BC_Krea2ControlImageEncode (Krea 2 Control Image Encode),
BC_Krea2ControlApply (Krea 2 Control Apply)

Krea 2 control LoRAs with an expanded input projection (Patil/Krea-2-depth-controlnet's format; models/krea2/control.py
has the mechanism). The loader: the block LoRA at `strength` and the trained input projection as core weight patches
on a clone, and the wrapper that adds the control image inside each model call. The image encode: a control image
per image of the batch as a control latent for one latent's size (pipelines/krea2_control.py). The apply: the control
latent and its strength on a clone of the loader's model; sampling the loader's model without it stops.
"""


class Krea2ControlLoRALoader:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The Krea 2 model (Raw or Turbo). The input model is not changed; the "
                                    "output is a patched clone."}),
                "lora_name": (folder_paths.get_filename_list("loras"), {"tooltip":
                              "The control LoRA under models/loras, with its expanded input projection (first.weight, "
                              "first.bias), such as Patil's depth-control-lora.safetensors."}),
                "strength": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01, "tooltip":
                             "The block LoRA's strength, the official lora_scale: below 1 the structure is followed "
                             "more loosely, above 1 more tightly at some cost in quality. The input projection is the "
                             "trained one at any strength."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea 2 control", "krea2", "controlnet", "control lora", "depth"]
    DESCRIPTION = ("Loads a Krea 2 control LoRA (rank-r LoRA on every block plus an input projection for the noisy and "
                   "the control latent, such as Patil's depth control). The block LoRA and the trained projection go "
                   "on the model as core's weight patches, so offloading, low VRAM, quantized models and other LoRAs "
                   "keep working. Follow it with Krea 2 Control Apply: sampling without a control latent stops.")

    def load(self, model, lora_name, strength):
        # as the pack's other MODEL nodes: nothing to patch
        if model is None:
            return (model,)
        import comfy.utils
        import folder_paths
        from comfy.patcher_extension import WrappersMP

        from ..models.krea2.control import PREFIX, WRAPPER_KEY, Project, on_model, read

        present = on_model(model)
        if present is not None:
            raise ValueError(f"Krea 2 Control LoRA Loader: the model already has the control LoRA {present.name}; "
                             "one control LoRA per model.")
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        lora = read(comfy.utils.load_torch_file(path, safe_load=True), model.model, lora_name)
        patched = model.clone()
        if strength != 0:
            patched.add_patches(lora.blocks, strength)
        patched.add_patches({PREFIX + "first.weight": ("set", (lora.first_weight,)),
                             PREFIX + "first.bias": ("set", (lora.first_bias,))}, 1.0)
        patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, Project(lora.control_weight, lora_name))
        return (patched,)


class Krea2ControlImageEncode:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.krea2_control import CHANNEL_MODES, NORMALIZE_MODES

        return {
            "required": {
                "vae": ("VAE", {"tooltip": "Krea 2's VAE (the Qwen-Image / Wan 2.1 VAE)."}),
                "image": ("IMAGE", {"tooltip": "The control image, such as a depth map (near = white). Each image of "
                                    "a batch is its own control."}),
                "latent": ("LATENT", {"tooltip": "The latent the control is for: the image is resized to its pixel "
                                      "size (cover, centre crop)."}),
                "channel_mode": (list(CHANNEL_MODES), {"default": "grayscale", "tooltip":
                                 "grayscale: the image's luma repeated to RGB (a depth map, as the official depth "
                                 "control). rgb: the image's colours (a control trained on colour images)."}),
                "normalize": (list(NORMALIZE_MODES), {"default": "per_image_minmax", "tooltip":
                              "per_image_minmax: each image stretched to 0..1 by its own minimum and maximum, as the "
                              "official depth map. none: the values as they are."}),
                "invert": ("BOOLEAN", {"default": False, "tooltip":
                           "1 - value after normalising: for a depth map with near dark (the depth control wants "
                           "near white)."}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("control_latent",)
    FUNCTION = "encode"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea 2 control", "krea2", "controlnet", "depth", "control image"]
    DESCRIPTION = ("A control image as a Krea 2 control LoRA's control latent, for Krea 2 Control Apply: resized to "
                   "the latent's size, grey or RGB, normalised, inverted if asked, and VAE-encoded, each image of the "
                   "batch on its own. The defaults are the depth control's: grayscale, per-image min-max, not "
                   "inverted. For other controls use rgb and none.")

    def encode(self, vae, image, latent, channel_mode, normalize, invert):
        from ..pipelines.krea2_control import encode

        return (encode(vae, image, latent, channel_mode, normalize, invert),)


class Krea2ControlApply:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The model from Krea 2 Control LoRA Loader. The input model is not "
                                    "changed; the output is a clone carrying the control."}),
                "control_latent": ("LATENT", {"tooltip": "From Krea 2 Control Image Encode: one control image, or one "
                                              "per latent of the batch."}),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01, "tooltip":
                             "Scales the control latent's part of the input projection: 1 as trained, 0 no control "
                             "image (the block LoRA stays)."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea 2 control", "krea2", "controlnet", "apply control"]
    DESCRIPTION = ("Puts a control latent on a model from Krea 2 Control LoRA Loader: every model call of a sampler "
                   "then gets the control image's tokens beside the noisy ones, cond and uncond alike.")

    def apply(self, model, control_latent, strength):
        # as the pack's other MODEL nodes: nothing to patch
        if model is None:
            return (model,)
        from ..models.krea2.control import CONTROL_KEY, ControlLatent, on_model

        if on_model(model) is None:
            raise ValueError("Krea 2 Control Apply: the model has no Krea 2 control LoRA. Link the model from Krea 2 "
                             "Control LoRA Loader.")
        samples = control_latent["samples"].float()
        # Krea 2's latent format (Wan 2.1's) normalises a 5-D latent: an image latent as one frame
        latent = model.model.process_latent_in(samples if samples.ndim == 5 else samples.unsqueeze(2))
        frames = latent.movedim(2, 1).reshape(-1, latent.shape[1], *latent.shape[-2:])
        patched = model.clone()
        patched.model_options["transformer_options"][CONTROL_KEY] = ControlLatent(frames, strength)
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "BC_Krea2ControlLoRALoader": Krea2ControlLoRALoader,
    "BC_Krea2ControlImageEncode": Krea2ControlImageEncode,
    "BC_Krea2ControlApply": Krea2ControlApply,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_Krea2ControlLoRALoader": "Krea 2 Control LoRA Loader",
    "BC_Krea2ControlImageEncode": "Krea 2 Control Image Encode",
    "BC_Krea2ControlApply": "Krea 2 Control Apply",
}
