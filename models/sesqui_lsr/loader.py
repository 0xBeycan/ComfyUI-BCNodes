"""SesquiLSR's Wan 2.1 upscaler kept between runs under ComfyUI's model management: built once from the SesquiLSR
package and its weights file, the module in a ModelPatcher the model center holds (models/shared/center.py, this pack's
kind KIND), which load_models_gpu puts on the compute device before each run, so ComfyUI's free and its memory
pressure can offload it."""

import os

import torch

from ...libs.tensor_census import module_bytes

CHANNELS = 16
WEIGHTS = ("models", "upscaler_Wan21.safetensors")  # beside the sesqui_lsr package, in the SesquiLSR custom node
KIND = "bcnodes/sesqui_lsr"


def unload():
    """Drops the held model (it loads again on its next use): {its file name: bytes of its weights}, {} when none was
    held."""
    from ..shared import center

    return {os.path.basename(real): module_bytes(patcher.model) for _, real, patcher in center.drop([KIND])}


def package():
    """The sesqui_lsr module; RuntimeError saying to install SesquiLSR when ComfyUI has not loaded it (again when a
    module of its own is missing), naming the module it needs when another one is missing, or with the import's own
    error (a name a module does not have: a version mismatch)."""
    import importlib

    try:
        return importlib.import_module("sesqui_lsr")
    except ModuleNotFoundError as e:
        if e.name == "sesqui_lsr":
            raise RuntimeError("Install SesquiLSR in custom_nodes and restart ComfyUI to use sesquilsr_wan21.") from e
        if e.name and e.name.startswith("sesqui_lsr."):
            raise RuntimeError(f"Install SesquiLSR in custom_nodes again (its module {e.name} is missing) and restart "
                               "ComfyUI to use sesquilsr_wan21.") from e
        needs = f" (the module {e.name})" if e.name else ""
        raise RuntimeError(f"SesquiLSR is installed, but its import failed: {e}. Install what it needs{needs} and "
                           "restart ComfyUI to use sesquilsr_wan21.") from e
    except ImportError as e:
        raise RuntimeError(f"SesquiLSR is installed, but its import failed: {e}. Check that its requirements fit this "
                           "ComfyUI's packages and restart ComfyUI to use sesquilsr_wan21.") from e


def load(memory_required):
    """The ModelPatcher of SesquiLSR's Wan 2.1 upscaler, loaded on ComfyUI's compute device with `memory_required`
    bytes of working memory beside it, ComfyUI's other models freed for them when short (models/shared/memory.py):
    built once (a file at another place drops the held one first), then loaded
    through ComfyUI's model management at every call."""
    import comfy.model_management as mm

    from ..shared import memory
    from ..shared import center

    sesqui = package()

    def build(path):
        import comfy.model_patcher
        import comfy.utils

        if unload():  # the center builds only a file it does not hold: a model it held is another file's
            mm.soft_empty_cache()
        model = sesqui.LatentUpscaler(in_channels=CHANNELS)
        model.load_state_dict(comfy.utils.load_torch_file(path, safe_load=True))
        model.eval()
        model.to(dtype=torch.float32)
        return comfy.model_patcher.CoreModelPatcher(model, load_device=mm.get_torch_device(),
                                                    offload_device=mm.unet_offload_device())

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(sesqui.__file__))), *WEIGHTS)
    patcher = center.load(KIND, path, build)
    memory.load_with_room([patcher], memory_required, force_full_load=True)
    return patcher
