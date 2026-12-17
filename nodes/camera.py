"""Camera Look: an image as a chosen phone, camera or film camera would have recorded it.

    BC_CameraLook (Camera Look)
"""

from .common import DEVICES, compute_device, require_input


class CameraLook:
    """IMAGE in -> the same picture through the chosen camera's exposure, flash, lens, sensor, processing and file.
    The light of each frame is analysed here, and its depth comes from Depth Anything V2 Small when the camera needs
    it (the flash fires, or its lens blurs the background)."""

    CATEGORY = "BCNodes/camera"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    SEARCH_ALIASES = ["BCNodes", "camera", "camera look", "phone", "iphone", "device", "polaroid", "film camera",
                      "photo realism"]
    DESCRIPTION = ("Make an image look as if the chosen device had taken it: phones, old camera phones, full-frame and "
                   "compact cameras, film and instant cameras. The light in the picture decides the exposure, the noise "
                   "and the flash, as on the device itself. Cameras with a format of their own crop the picture to it, and "
                   "instant cameras add their print frame, so the size can change.")

    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.camera.presets import names
        from ..pipelines.camera.simulate import FLASH_CHOICES, LIGHT_CHOICES, VIEWS

        return {
            "required": {
                "image": ("IMAGE",),
                "camera": (names(), {"default": "phone/iphone14_main", "tooltip": "The device that takes the picture."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "0 = original, 1 = the full camera. The print frame and the file's "
                                                  "compression stay at any strength."}),
                "flash": (list(FLASH_CHOICES), {"default": "auto",
                                                "tooltip": "auto: the device's own rule for the light in the picture. "
                                                           "on / off: forced."}),
                "depth_of_field": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05,
                                             "tooltip": "Times the lens's own background blur; 0 = none. Phones have "
                                                        "none at any value."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffff,
                                 "tooltip": "Noise, grain, dust and light leak (deterministic). Each frame of a batch "
                                            "gets its own."}),
            },
            "optional": {
                "light": (list(LIGHT_CHOICES), {"default": "auto", "advanced": True,
                                                "tooltip": "auto: read from the picture. Any other value forces that "
                                                           "light; flash = the picture is already lit by a flash."}),
                "view": (list(VIEWS), {"default": "full frame", "advanced": True,
                                       "tooltip": "full frame: the image is the whole photo, scaled down. 100% crop: "
                                                  "the image is a piece of it at the sensor's own pixels, so its noise "
                                                  "is stronger."}),
                "config": ("STRING", {"default": "", "multiline": True, "advanced": True,
                                      "tooltip": "JSON merged over the camera's preset, e.g. "
                                                 '{"isp": {"sharp_amt": 0.3}}. Empty = the preset as it is.'}),
                "device": (DEVICES, {"default": "cpu", "advanced": True,
                                     "tooltip": "Device the frames are processed on. Colour and file compression always "
                                                "run on the CPU."}),
            },
        }

    def apply(self, image, camera, strength, flash, depth_of_field, seed, light="auto", view="full frame", config="",
              device="cpu"):
        from ..pipelines.camera.simulate import simulate
        from ..pipelines.depth_anything import estimate
        from ..pipelines.postfx import camera_look

        if require_input(image, "Camera Look", "image", "IMAGE").shape[0] == 0:
            return (image,)
        return (simulate(image, camera, seed, compute_device(device),
                         lambda frame: estimate(frame, "v2-small", 518)[0, ..., 0], camera_look, strength, flash, depth_of_field,
                         light, view, config),)


NODE_CLASS_MAPPINGS = {
    "BC_CameraLook": CameraLook,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_CameraLook": "Camera Look",
}
