"""Camera Look: an image or a video as a chosen device would have recorded it.

    BC_CameraLook (Camera Look)
"""

from .common import DEVICES, compute_device, require_input


class CameraLook:
    """IMAGE in -> the same frames through the chosen camera's processing for the light in the picture, and its
    sensor noise; a single image as a photo, a video as the camera's video with its decisions held over each shot."""

    CATEGORY = "BCNodes/camera"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    SEARCH_ALIASES = ["BCNodes", "camera", "camera look", "phone", "iphone", "pixel", "galaxy", "photo realism",
                      "sensor noise"]
    DESCRIPTION = ("Make an image or a video look as if the chosen device had recorded it: its white balance, tone, "
                   "colour, noise reduction, sharpening and sensor noise for the light in the picture. Runs last, "
                   "after an upscaler; the size never changes. A video's decisions are held over each shot, and its "
                   "noise changes slowly instead of boiling.")

    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.camera.look import BATCH_MODES, BATCH_SEEDS, LIGHT_CHOICES
        from ..pipelines.camera.presets import NONE, names

        return {
            "required": {
                "image": ("IMAGE",),
                "camera": (names(), {"default": NONE, "tooltip": "The device. none: no device; only clean acts."}),
                "strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "The look: white balance, tone, colour, noise reduction, sharpening "
                                                  "and a photo's JPEG file. 0 none, 1 the camera's full processing. "
                                                  "Not the noise."}),
                "clean": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                    "tooltip": "Softens the over-sharp fine texture and halos an upscaler or a sampler "
                                               "leaves, keeping edges. 0 off."}),
                "noise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                    "tooltip": "Sensor noise: 1 the camera's own for the light, 0 none, 2 twice it."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffff,
                                 "tooltip": "The noise: the same seed gives the same noise."}),
                "batch_seed": (list(BATCH_SEEDS), {"default": "increment",
                                                   "tooltip": "increment: each frame its own noise. fixed: the same "
                                                              "noise on every frame."}),
            },
            "optional": {
                "light": (list(LIGHT_CHOICES), {"default": "auto", "advanced": True,
                                                "tooltip": "auto: read from the picture. Another value forces it."}),
                "batch": (list(BATCH_MODES), {"default": "auto", "advanced": True,
                                              "tooltip": "video: one shot. images: separate photos. auto: a new shot "
                                                         "wherever a frame differs clearly from the one before."}),
                "config": ("STRING", {"default": "", "multiline": True, "advanced": True,
                                      "tooltip": 'JSON merged over the camera\'s preset, e.g. {"sharpen": '
                                                 '{"amount": 0.3}}. Empty = the preset as it is.'}),
                "device": (DEVICES, {"default": "cpu", "advanced": True,
                                     "tooltip": "Where the frames are processed. The JPEG runs on the CPU."}),
            },
        }

    def apply(self, image, camera, strength, clean, noise, seed, batch_seed, light="auto", batch="auto", config="",
              device="cpu"):
        from ..pipelines.camera.look import camera_look

        if require_input(image, "Camera Look", "image", "IMAGE").shape[0] == 0:
            return (image,)
        return (camera_look(image, camera, strength, clean, noise, seed, batch_seed, light, batch, config,
                            compute_device(device)),)


NODE_CLASS_MAPPINGS = {
    "BC_CameraLook": CameraLook,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_CameraLook": "Camera Look",
}
