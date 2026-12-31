"""BiRefNet for the matting nodes: the checkpoint's module, in its run dtype, in a ModelPatcher the model center holds
(models/shared/center.py, this pack's kind KIND), one checkpoint at a time, under ComfyUI's model management:
load_models_gpu puts it on the compute device before each run, so ComfyUI's free and its memory pressure can offload
it. Between runs it stays loaded until ComfyUI needs the room."""

import os

import torch

from ...libs.tensor_census import module_bytes
from .checkpoints import checkpoint
from .weights import weights_path

KIND = "bcnodes/birefnet"


def _dtype(device):
    """The module's run dtype on `device`: float16 on CUDA, float32 elsewhere."""
    return torch.float16 if device.type == "cuda" else torch.float32


def unload():
    """Drops the held model (it loads again on its node's next run): {its checkpoint name: bytes of its weights}, {}
    when none was held."""
    from ..shared import center

    return {os.path.basename(real).removesuffix(".safetensors").removesuffix("_fp16"): module_bytes(patcher.model)
            for _, real, patcher in center.drop([KIND])}


def load(name):
    """(module, device, dtype) of the checkpoint `name`, the module on ComfyUI's compute device: built once (float16 on
    CUDA, float32 elsewhere), then loaded through ComfyUI's model management at every call. Another checkpoint drops
    the held one first. An unknown name is checkpoints.checkpoint's KeyError."""
    import comfy.model_management as mm

    from ..shared import center

    ckpt = checkpoint(name)

    def build(path):
        import comfy.model_patcher
        from safetensors.torch import load_file

        from .arch import BiRefNet

        if unload():  # the center builds only a file it does not hold: a model it held is another checkpoint's
            mm.soft_empty_cache()
        model = BiRefNet(ckpt.backbone)
        model.load_state_dict(load_file(path), strict=True)
        model.eval()
        device = mm.get_torch_device()
        model.to(dtype=_dtype(device))
        return comfy.model_patcher.CoreModelPatcher(model, load_device=device, offload_device=mm.unet_offload_device())

    patcher = center.load(KIND, weights_path(name), build)
    mm.load_models_gpu([patcher], force_full_load=True)
    return patcher.model, patcher.load_device, _dtype(patcher.load_device)
