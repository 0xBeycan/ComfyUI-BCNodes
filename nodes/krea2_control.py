"""BC_Krea2ControlLoRALoader (Krea 2 Control LoRA Loader), BC_Krea2ControlImageEncode (Krea 2 Control Image Encode),
BC_Krea2ControlApply (Krea 2 Control Apply), BC_Krea2Control (Krea 2 Control)

Krea 2 control LoRAs with an expanded input projection (Patil/Krea-2-depth-controlnet's format; models/krea2/control.py
has the mechanism). The loader: the block LoRA at `strength` and the trained input projection as core weight patches
on a clone, and the wrapper that adds the control image inside each model call. The image encode: a control image
per image of the batch as a control latent for one latent's size (pipelines/krea2_control.py). The apply: the control
latent and its strength on a clone of the loader's model; sampling the loader's model without it stops.

Krea 2 Control: one node per mode, the LoRA its own (models/krea2/weights.py). depth: the three nodes' work on one
clone (the image encode at the depth defaults, the loader at `strength`, the apply at 1). pose: thedeoxen's in-context
pose LoRA as a model LoRA (pipelines/lora.py) with the Ostris edit kv_cache it was trained with (models/krea2/edit.py),
and the pose map, fitted to the latent's pixel size, as Picture 1 of Text Encode Krea 2 Ostris Edit
(pipelines/krea2_edit.py), its reference latent at that size (core gives a reference the y / x grid of the image from
0: a 1 megapixel map behind a larger latent lands in its top-left part). none: the model as it is. Every mode's conditioning comes from the Ostris Edit encode (with
no image: core's plain Krea 2 encode). The mode is chosen here and each branch calls its own pipelines: like
nodes/preflight.py, an exception to the one-pipeline-call rule (CLAUDE.md).
"""

from .common import LastResult, require_input

CONTROL_TYPES = ("depth", "pose", "none")
NODE = "Krea 2 Control"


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
        require_input(model, "Krea 2 Control LoRA Loader", "model", "MODEL")
        import folder_paths

        from ..models.krea2.control import attach

        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        patched = model.clone()
        attach(patched, path, lora_name, strength, "Krea 2 Control LoRA Loader")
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
        require_input(model, "Krea 2 Control Apply", "model", "MODEL")
        from ..models.krea2.control import on_model, set_control

        if on_model(model) is None:
            raise ValueError("Krea 2 Control Apply: the model has no Krea 2 control LoRA. Link the model from Krea 2 "
                             "Control LoRA Loader.")
        patched = model.clone()
        set_control(patched, control_latent, strength)
        return (patched,)


class Krea2Control:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The Krea 2 model (Raw or Turbo). depth and pose: the output is a "
                                    "clone with the mode's LoRA (the input model is not changed). none: the model as "
                                    "it is."}),
                "clip": ("CLIP", {"tooltip": "Krea 2's text encoder (CLIPLoader type krea2). Every mode encodes the "
                                  "prompt with it; pose also gives it the pose map as Picture 1, which needs a "
                                  "checkpoint with the Qwen3-VL vision weights."}),
                "vae": ("VAE", {"tooltip": "Krea 2's VAE. depth: encodes the depth map at the latent's size. pose: "
                                "encodes the pose map at the latent's size as the reference latent. none: not used."}),
                "latent": ("LATENT", {"tooltip": "The latent the sampler samples. depth and pose: the map is fitted "
                                      "to its size (cover, centre crop). none: not used."}),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "tooltip":
                           "The prompt, every mode. The CONDITIONING output is the sampler's positive."}),
                "control_type": (list(CONTROL_TYPES), {"default": "depth", "tooltip":
                                 "depth: the depth control LoRA (Patil's, an expanded input projection) with the "
                                 "depth map beside the noisy latent at every step. pose: the in-context pose LoRA "
                                 "(thedeoxen's) with the Ostris edit kv_cache and the pose map as a reference image "
                                 "at the latent's size. none: no control (the model "
                                 "unchanged, a plain text encode, control_image ignored). The LoRA is the pack's own "
                                 "file in models/loras/krea_2, downloaded when missing."}),
                "strength": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01, "tooltip":
                             "depth and pose: the LoRA's strength (depth: the official lora_scale, below 1 the "
                             "structure is followed more loosely, above 1 more tightly at some cost in quality). "
                             "none: not used."}),
            },
            "optional": {
                "control_image": ("IMAGE", {"tooltip": "Already preprocessed. depth: a depth map, near = white "
                                            "(Depth Anything). pose: a pose map, skeleton on black (Pose Detection). "
                                            "Needed by depth and pose; none ignores it, so it can stay linked."}),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING")
    RETURN_NAMES = ("model", "positive")
    FUNCTION = "apply"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea 2 control", "krea2", "controlnet", "depth", "pose", "openpose"]
    DESCRIPTION = ("Krea 2 control in one node: pick depth, pose or none and link the preprocessed control image. "
                   "depth: the depth control LoRA, the depth map encoded at the latent's size and added at every "
                   "model call, a plain text encode. pose: the in-context pose LoRA on the model, the prompt encoded "
                   "with the pose map as a reference image. none: the model unchanged and a plain text encode. Each "
                   "mode's LoRA is found in models/loras/krea_2 or downloaded there; only the selected mode loads or "
                   "encodes anything.")

    def apply(self, model, clip, vae, latent, prompt, control_type, strength, control_image=None):
        from ..libs.reuse import step
        from ..pipelines.krea2_edit import encode as encode_prompt

        def plain_encode():
            """The plain Krea 2 encode of the prompt (depth and none), kept on the CLIP and the prompt."""
            return step(_LAST_ENCODE, (clip, None, None), (prompt, None), lambda: encode_prompt(clip, prompt, None, ()),
                        f"{NODE}: prompt encode reused (inputs unchanged)")

        if control_type == "none":
            return (model, plain_encode())
        if control_image is None:
            what = "a depth map (near = white)" if control_type == "depth" else "a pose map (skeleton on black)"
            raise ValueError(f"{NODE}: control_type {control_type} needs control_image: connect {what}, or set "
                             "control_type to none.")
        if control_type == "pose" and control_image.shape[0] > 1:
            raise ValueError(f"{NODE}: control_type pose takes one control_image, and it holds {control_image.shape[0]} "
                             "images (the pose map is the edit encode's reference, which takes one image). Link one "
                             "image.")
        from ..models.krea2.weights import FILES, lora_path

        path, name = lora_path(control_type), FILES[control_type]
        patched = model.clone()
        if control_type == "depth":
            from ..pipelines.krea2_control import apply_depth, depth_latent

            control_latent = step(_LAST_CONTROL, (vae, control_image), tuple(latent["samples"].shape),
                                  lambda: depth_latent(vae, control_image, latent),
                                  f"{NODE}: depth map encode reused (inputs unchanged)")
            apply_depth(patched, path, name, strength, vae, control_image, latent, NODE, control_latent=control_latent)
            return (patched, plain_encode())
        import torch

        from ..libs.resize import resize_image
        from ..models.krea2.edit import put_on as put_kv_cache
        from ..pipelines.lora import add_lora

        put_kv_cache(patched, True)
        add_lora(patched, path, strength, NODE, name, with_metadata=False)
        scale = vae.spacial_compression_encode()
        height, width = latent["samples"].shape[-2] * scale, latent["samples"].shape[-1] * scale
        cond = step(_LAST_ENCODE, (clip, vae, control_image), (prompt, height, width), lambda: encode_prompt(
            clip, prompt, vae, (resize_image(control_image, None, width, height, "bicubic", "crop", "0, 0, 0", "center", 1,
                                             torch.device("cpu"), want_mask=False)[0],), keep_size=(True,)),
                    f"{NODE}: prompt encode reused (inputs unchanged)")
        return (patched, cond)


# Krea 2 Control's last encodes: the prompt's (the CLIP and the prompt; in pose also the VAE, control_image and the
# latent's size, the pose map's) and the depth map's (the VAE, control_image, the latent's size). strength, which only
# the LoRA reads, re-runs the node and reuses them; the prompt reuses the depth map's.
_LAST_ENCODE = LastResult()
_LAST_CONTROL = LastResult()


NODE_CLASS_MAPPINGS = {
    "BC_Krea2ControlLoRALoader": Krea2ControlLoRALoader,
    "BC_Krea2ControlImageEncode": Krea2ControlImageEncode,
    "BC_Krea2ControlApply": Krea2ControlApply,
    "BC_Krea2Control": Krea2Control,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_Krea2ControlLoRALoader": "Krea 2 Control LoRA Loader",
    "BC_Krea2ControlImageEncode": "Krea 2 Control Image Encode",
    "BC_Krea2ControlApply": "Krea 2 Control Apply",
    "BC_Krea2Control": "Krea 2 Control",
}
