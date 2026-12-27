"""Depth Anything V2 Small: the module in a ModelPatcher the model center holds (models/shared/center.py, this pack's
kind KIND), built once, under ComfyUI's model management: load_models_gpu puts it on the compute device before each
run, so ComfyUI's free and its memory pressure can offload it. Between runs it stays loaded until ComfyUI needs the
room."""

import torch

from ...libs.tensor_census import module_bytes
from .weights import weights_path

KIND = "bcnodes/depth_anything_v2"


def unload():
    """Drops the held model (it loads again on its node's next run): {its name: bytes of its weights}, {} when none
    was held."""
    from ..shared import center

    return {"Depth Anything V2 Small": module_bytes(patcher.model) for _, _, patcher in center.drop([KIND])}


def load():
    """(module, device), the module (float32) on ComfyUI's compute device: built once, then loaded through ComfyUI's
    model management at every call."""
    import comfy.model_management as mm

    from ..shared import center

    def build(path):
        import comfy.model_patcher
        from safetensors.torch import load_file

        from .arch import DepthAnythingV2

        model = DepthAnythingV2()
        model.load_state_dict(load_file(path), strict=True)
        model.eval()
        model.to(dtype=torch.float32)
        return comfy.model_patcher.CoreModelPatcher(model, load_device=mm.get_torch_device(),
                                                    offload_device=mm.unet_offload_device())

    patcher = center.load(KIND, weights_path(), build, single=True)
    mm.load_models_gpu([patcher], force_full_load=True)
    return patcher.model, patcher.load_device
