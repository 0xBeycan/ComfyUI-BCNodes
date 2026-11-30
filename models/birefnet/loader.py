"""The BiRefNet model cache: one model loaded at a time, keyed by the checkpoint name, under ComfyUI's
model management: the module, in its run dtype, in a ModelPatcher that load_models_gpu puts on the
compute device before each run, so ComfyUI's free and its memory pressure can offload it. Between
runs it stays loaded until ComfyUI needs the room."""

import torch

from ...libs.tensor_census import module_bytes
from ..common import registry
from ..common.registry import MATTING
from .weights import weights_path


class _Loaded:
    name = None
    patcher = None  # the module's ModelPatcher (comfy.model_patcher.CoreModelPatcher)
    dtype = None


def unload():
    """Drops the cached model (it loads again on its node's next run): {its name: bytes of its
    weights}, {} when none was held."""
    held = {_Loaded.name: module_bytes(_Loaded.patcher.model)} if _Loaded.patcher is not None else {}
    _Loaded.name, _Loaded.patcher, _Loaded.dtype = None, None, None
    return held


def load(name):
    """(module, device, dtype) of the checkpoint `name`, the module on ComfyUI's compute device: built
    once (float16 on CUDA, float32 elsewhere), then loaded through ComfyUI's model management at every
    call. Another name drops the cached model first, so an unknown name evicts it before its KeyError."""
    import comfy.model_management as mm

    if _Loaded.name != name or _Loaded.patcher is None:
        import comfy.model_patcher
        from safetensors.torch import load_file

        from .arch import BiRefNet

        if unload():
            mm.soft_empty_cache()

        ckpt = registry.get(MATTING, name)
        path = weights_path(name)
        model = BiRefNet(ckpt.backbone)
        model.load_state_dict(load_file(path), strict=True)
        model.eval()

        device = mm.get_torch_device()
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model.to(dtype=dtype)
        patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=device, offload_device=mm.unet_offload_device())
        _Loaded.name, _Loaded.patcher, _Loaded.dtype = name, patcher, dtype
    mm.load_models_gpu([_Loaded.patcher], force_full_load=True)
    return _Loaded.patcher.model, _Loaded.patcher.load_device, _Loaded.dtype
