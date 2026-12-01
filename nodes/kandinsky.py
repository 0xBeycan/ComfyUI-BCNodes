"""Kandinsky Image Upscale — Kandinsky ImageSR 2.0 (kandinskylab, MIT).

    BC_KandinskyImageUpscale (Kandinsky Image Upscale)

A prompt-free one-step super-resolution transformer with the FLUX.1 VAE: x2 / x4, or x1 to enhance at the same
size, tile by tile as the official pipeline runs it. The flow is pipelines/kandinsky_imagesr.py.
"""

import torch


class KandinskyImageUpscale:
    """IMAGE -> the IMAGE upscaled by Kandinsky ImageSR 2.0, image by image."""

    @classmethod
    def INPUT_TYPES(cls):
        from ..models.kandinsky_imagesr.weights import DEFAULT_MODEL, DEFAULT_VAE, MODEL_FOLDER, VAE_FOLDER, choices

        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The images to upscale (RGB), each in turn."}),
                "model": (choices(MODEL_FOLDER, DEFAULT_MODEL), {"default": DEFAULT_MODEL, "tooltip":
                          "The Kandinsky ImageSR 2.0 transformer under models/diffusion_models. The default, the official "
                          "INT8 ConvRot export, is downloaded when missing; the official bfloat16 file runs too."}),
                "vae": (choices(VAE_FOLDER, DEFAULT_VAE), {"default": DEFAULT_VAE, "tooltip":
                        "The FLUX.1 VAE the model was trained with, under models/vae; the default is downloaded when "
                        "missing."}),
                "scale": (["x1", "x2", "x4"], {"default": "x4", "tooltip":
                          "x2 / x4: the output is 2 / 4 times the input's width and height. x1: the image enhanced at "
                          "its own size."}),
                "creativity": ("INT", {"default": 4, "min": 0, "max": 8, "tooltip":
                               "How much detail the model may add: 0 stays closest to the input, 8 adds the most. The "
                               "official calibrated levels; each picks the model's one-step timestep for the scale."}),
                "overlap": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 0.95, "step": 0.01, "tooltip":
                            "How much neighbouring tiles overlap (the official 0.25). Overlapping tiles are blended with "
                            "Hann windows; more overlap means more tiles (slower). At 0 the tiles abut, each side "
                            "without overlap weighted flat."}),
                "attention": (["comfyui", "sage"], {"default": "comfyui", "tooltip":
                              "comfyui: ComfyUI's attention, as ComfyUI was started. sage: this pack's SageAttention "
                              "kernel, as Patch Sage Attention applies it with its defaults (mode auto, nan_guard on); "
                              "when it cannot run here the run stops with the reason and how to install it."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("The upscaled images, (B, H x scale, W x scale, 3), in the input's dtype when it is float16 or "
                       "bfloat16, float32 otherwise.",)
    FUNCTION = "upscale"
    CATEGORY = "BCNodes/image"
    SEARCH_ALIASES = ["BCNodes", "kandinsky", "imagesr", "image sr", "super resolution", "upscale", "upscaler",
                      "enhance"]
    DESCRIPTION = ("Upscales images with Kandinsky ImageSR 2.0 (kandinskylab): no prompt, one transformer step per "
                   "1024 px output tile, the FLUX.1 VAE. x2 / x4, or x1 to enhance an image at its own size; creativity "
                   "sets how much detail it adds. Tiles overlap and are blended as the official pipeline blends them. "
                   "Needs a CUDA GPU with bfloat16 (NVIDIA Ampere or newer). The default model and VAE are downloaded "
                   "on first use.")

    def upscale(self, image, model, vae, scale, creativity, overlap, attention):
        from ..libs.image import output_dtype
        from ..pipelines.kandinsky_imagesr import upscale

        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("Kandinsky Image Upscale: connect an image batch (B, H, W, 3)")
        factor = int(scale[1:])
        if image.shape[0] == 0:
            return (torch.empty((0, image.shape[1] * factor, image.shape[2] * factor, 3), dtype=output_dtype(image)),)
        return (upscale(image, model, vae, factor, creativity, overlap, attention),)


NODE_CLASS_MAPPINGS = {
    "BC_KandinskyImageUpscale": KandinskyImageUpscale,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_KandinskyImageUpscale": "Kandinsky Image Upscale",
}
