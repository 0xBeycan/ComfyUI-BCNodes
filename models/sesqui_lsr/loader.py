"""SesquiLSR's Wan 2.1 upscaler kept between runs under ComfyUI's model management: built once from the SesquiLSR
package and its weights file, the module in a ModelPatcher that load_models_gpu puts on the compute device before each
run, so ComfyUI's free and its memory pressure can offload it."""

import os

import torch

from ...libs.tensor_census import module_bytes

CHANNELS = 16
WEIGHTS = ("models", "upscaler_Wan21.safetensors")  # beside the sesqui_lsr package, in the SesquiLSR custom node


class _Loaded:
    path = None
    patcher = None  # the module's ModelPatcher (comfy.model_patcher.CoreModelPatcher)


def unload():
    """Drops the cached model (it loads again on its next use): {its file name: bytes of its weights}, {} when none was
    held."""
    held = {}
    if _Loaded.patcher is not None:
        if _Loaded.path is None:  # load sets both, this function clears both
            raise RuntimeError("SesquiLSR: a model is held without its file path")
        held = {os.path.basename(_Loaded.path): module_bytes(_Loaded.patcher.model)}
    _Loaded.path, _Loaded.patcher = None, None
    return held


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
    bytes of working memory asked for: built once, then loaded through ComfyUI's model management at every call."""
    import comfy.model_management as mm

    sesqui = package()
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(sesqui.__file__))), *WEIGHTS)
    if _Loaded.path != path or _Loaded.patcher is None:
        import comfy.model_patcher
        import comfy.utils

        if unload():
            mm.soft_empty_cache()
        model = sesqui.LatentUpscaler(in_channels=CHANNELS)
        model.load_state_dict(comfy.utils.load_torch_file(path, safe_load=True))
        model.eval()
        model.to(dtype=torch.float32)
        patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=mm.get_torch_device(),
                                                       offload_device=mm.unet_offload_device())
        _Loaded.path, _Loaded.patcher = path, patcher
    mm.load_models_gpu([_Loaded.patcher], memory_required=memory_required, force_full_load=True)
    return _Loaded.patcher
