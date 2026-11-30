"""The Depth Anything V2 Small model cache: built once and kept, under ComfyUI's model management: the
module in a ModelPatcher that load_models_gpu puts on the compute device before each run, so ComfyUI's
free and its memory pressure can offload it. Between runs it stays loaded until ComfyUI needs the
room."""

import torch

from ...libs.tensor_census import module_bytes
from .weights import weights_path


class _Loaded:
    patcher = None  # the module's ModelPatcher (comfy.model_patcher.CoreModelPatcher)


def unload():
    """Drops the cached model (it loads again on its node's next run): {its name: bytes of its
    weights}, {} when none was held."""
    held = {"Depth Anything V2 Small": module_bytes(_Loaded.patcher.model)} if _Loaded.patcher is not None else {}
    _Loaded.patcher = None
    return held


def load():
    """(module, device), the module (float32) on ComfyUI's compute device: built once, then loaded
    through ComfyUI's model management at every call."""
    import comfy.model_management as mm

    if _Loaded.patcher is None:
        import comfy.model_patcher

        from .arch import DepthAnythingV2

        path = weights_path()
        model = DepthAnythingV2()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model.eval()
        model.to(dtype=torch.float32)
        _Loaded.patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=mm.get_torch_device(),
                                                               offload_device=mm.unet_offload_device())
    mm.load_models_gpu([_Loaded.patcher], force_full_load=True)
    return _Loaded.patcher.model, _Loaded.patcher.load_device
