"""The Wan 2.1 latent upscaler's model cache: one weights file loaded at a time (2.6M parameters, float32),
kept between runs, keyed by its path, under ComfyUI's model management: the module in a ModelPatcher that
load_models_gpu puts on the compute device before each run, so ComfyUI's free and its memory pressure can
offload it. Between runs it stays loaded until ComfyUI needs the room."""

import os

import torch

from ...libs.tensor_census import module_bytes


class _Loaded:
    path = None
    patcher = None  # the module's ModelPatcher (comfy.model_patcher.CoreModelPatcher)


def unload():
    """Drops the cached model (it loads again on its node's next run): {its file name: bytes of its
    weights}, {} when none was held."""
    held = {}
    if _Loaded.patcher is not None:
        if _Loaded.path is None:  # load sets both, this function clears both
            raise RuntimeError("Wan 2.1 latent upscaler: a model is held without its file path")
        held = {os.path.basename(_Loaded.path): module_bytes(_Loaded.patcher.model)}
    _Loaded.path, _Loaded.patcher = None, None
    return held


def load(path, memory_required):
    """(module, device) with the weights file at path, the module on ComfyUI's compute device with
    `memory_required` bytes of working memory asked for: built once per file, then loaded through ComfyUI's model
    management at every call; ValueError naming the file when its weights do not fit."""
    import comfy.model_management as mm

    if _Loaded.path != path or _Loaded.patcher is None:
        import comfy.model_patcher
        from safetensors.torch import load_file

        from .arch import LatentModel3d

        if unload():
            mm.soft_empty_cache()

        model = LatentModel3d()
        try:
            model.load_state_dict(load_file(path), strict=True)
        except RuntimeError as e:  # missing / unexpected keys or other shapes
            raise ValueError(f"{os.path.basename(path)} is not a Wan 2.1 2x latent upscaler (its weights do not fit the "
                             f"model): pick its model, or another file.") from e
        model.eval()
        model.to(dtype=torch.float32)
        patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device())
        _Loaded.path, _Loaded.patcher = path, patcher
    mm.load_models_gpu([_Loaded.patcher], memory_required=memory_required, force_full_load=True)
    return _Loaded.patcher.model, _Loaded.patcher.load_device
