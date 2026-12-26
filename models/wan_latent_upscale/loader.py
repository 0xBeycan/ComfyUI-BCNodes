"""The Wan 2.1 latent upscaler: one weights file loaded at a time (2.6M parameters, float32), its module in a
ModelPatcher the model center holds (models/shared/center.py, this pack's kind KIND) between runs, under ComfyUI's
model management: load_models_gpu puts it on the compute device before each run, so ComfyUI's free and its memory
pressure can offload it. Between runs it stays loaded until ComfyUI needs the room."""

import os

import torch

from ...libs.tensor_census import module_bytes

KIND = "bcnodes/wan_latent_upscale"


def unload():
    """Drops the held model (it loads again on its node's next run): {its file name: bytes of its weights}, {} when
    none was held."""
    from ..shared import center

    return {os.path.basename(real): module_bytes(patcher.model) for _, real, patcher in center.drop([KIND])}


def load(path, memory_required):
    """(module, device) with the weights file at path, the module on ComfyUI's compute device with
    `memory_required` bytes of working memory beside it, ComfyUI's other models freed for them when short
    (models/shared/memory.py): built once per file (another file drops the held one first),
    then loaded through ComfyUI's model management at every call; ValueError naming the file when its weights do not
    fit."""
    import comfy.model_management as mm

    from ..shared import memory
    from ..shared import center

    def build(file):
        import comfy.model_patcher
        from safetensors.torch import load_file

        from .arch import LatentModel3d

        if unload():  # the center builds only a file it does not hold: a model it held is another file's
            mm.soft_empty_cache()
        model = LatentModel3d()
        try:
            model.load_state_dict(load_file(file), strict=True)
        except RuntimeError as e:  # missing / unexpected keys or other shapes
            raise ValueError(f"{os.path.basename(file)} is not a Wan 2.1 2x latent upscaler (its weights do not fit the "
                             f"model): pick its model, or another file.") from e
        model.eval()
        model.to(dtype=torch.float32)
        return comfy.model_patcher.CoreModelPatcher(model, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device())

    patcher = center.load(KIND, path, build)
    memory.load_with_room([patcher], memory_required, force_full_load=True)
    return patcher.model, patcher.load_device
