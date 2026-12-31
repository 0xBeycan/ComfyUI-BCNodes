"""Depth Anything 3: one model at a time, loaded by ComfyUI core's loader as its Load Depth Anything 3 node does with
weight_dtype "default" (comfy.sd.load_diffusion_model on the geometry_estimation file), the ModelPatcher it returns
held by the model center (models/shared/center.py, this pack's kind KIND) and moved between devices by ComfyUI's model
management."""

import os

from ...libs.tensor_census import module_bytes
from .weights import FILES, weights_path

KIND = "bcnodes/depth_anything_3"


def unload():
    """Drops the held ModelPatcher (it loads again on its node's next run): {its model name: bytes of its weights}, {}
    when none was held."""
    from ..shared import center

    names = {file.replace("_fp16", ""): name for name, file in FILES.items()}
    return {names.get(os.path.basename(real).replace("_fp16", ""), os.path.basename(real)): module_bytes(patcher.model)
            for _, real, patcher in center.drop([KIND])}


def load(name):
    """The ModelPatcher of the model `name` (weights.FILES), built once; another model drops the held one first."""
    from ..shared import center

    def build(path):
        import comfy.model_management as mm
        import comfy.sd

        if unload():  # the center builds only a file it does not hold: a model it held is another one
            mm.soft_empty_cache()
        return comfy.sd.load_diffusion_model(path)

    return center.load(KIND, weights_path(name), build)
