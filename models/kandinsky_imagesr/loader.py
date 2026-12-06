"""The Kandinsky ImageSR 2.0 model cache: the transformer file and the VAE file the node picks, one of each held at
a time, keyed by its path, under ComfyUI's model management. Between runs both stay loaded until ComfyUI needs the
room, or the full clear drops them (unload).

The transformer is built as core builds a diffusion model (comfy/sd.py load_diffusion_model_state_dict): the
operations core picks for the file (comfy.ops.pick_operations; core's mixed-precision ops when it has comfy_quant
layers, so an int8 layer loads as a core QuantizedTensor and runs int8 where the device can), computing in
bfloat16, the dtypes archived, the module in a CoreModelPatcher on the compute device, the weights assigned from
the file under dynamic VRAM, copied otherwise. The pipeline loads it with load_models_gpu before each use. The VAE
is core's comfy.sd.VAE, as core's Load VAE makes it; it loads itself at each encode and decode."""

import os
import types

import torch

from ...libs.tensor_census import module_bytes

# The dtype the transformer computes in: the official model runs under bfloat16 autocast only.
COMPUTE_DTYPE = torch.bfloat16


class _Loaded:
    dit_path = None
    dit = None  # the transformer's ModelPatcher (comfy.model_patcher.CoreModelPatcher)
    vae_path = None
    vae = None  # core's comfy.sd.VAE


def _drop_dit():
    held = {}
    if _Loaded.dit is not None:
        if _Loaded.dit_path is None:  # dit() sets both, this function clears both
            raise RuntimeError("Kandinsky ImageSR: a transformer is held without its file path")
        held = {os.path.basename(_Loaded.dit_path): module_bytes(_Loaded.dit.model)}
    _Loaded.dit_path, _Loaded.dit = None, None
    return held


def _drop_vae():
    held = {}
    if _Loaded.vae is not None:
        if _Loaded.vae_path is None:  # vae() sets both, this function clears both
            raise RuntimeError("Kandinsky ImageSR: a VAE is held without its file path")
        held = {os.path.basename(_Loaded.vae_path): module_bytes(_Loaded.vae.first_stage_model)}
    _Loaded.vae_path, _Loaded.vae = None, None
    return held


def unload():
    """Drops the cached transformer and VAE (they load again on the node's next run): {file name: bytes of its
    weights}, {} when none was held."""
    return {**_drop_dit(), **_drop_vae()}


def dit(path):
    """The ModelPatcher of the transformer file at `path`, built once per file; the caller loads it
    (load_models_gpu) before each use. ValueError naming the file when it is not a Kandinsky ImageSR 2.0
    transformer."""
    if _Loaded.dit_path != path or _Loaded.dit is None:
        import comfy.model_management as mm
        import comfy.model_patcher
        import comfy.ops
        import comfy.storage
        import comfy.utils

        from ...libs.lora_keys import first_names
        from .config import transformer_config
        from .net import KandinskyImageSR

        if _drop_dit():
            mm.soft_empty_cache()
        name = os.path.basename(path)
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        config = transformer_config(metadata, name)
        device = mm.get_torch_device()
        offload = mm.unet_offload_device()
        quant = types.SimpleNamespace(quant_config=comfy.utils.detect_layer_quantization(sd, ""))
        operations = comfy.ops.pick_operations(comfy.utils.weight_dtype(sd), COMPUTE_DTYPE, load_device=device,
                                               model_config=quant)
        model = KandinskyImageSR(config, operations, device=offload, dtype=COMPUTE_DTYPE).eval().requires_grad_(False)
        mm.archive_model_dtypes(model)
        patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=device, offload_device=offload,
                                                       fast_disk=comfy.storage.state_dict_fast_disk(sd))
        try:
            missing, unexpected = model.load_state_dict(sd, strict=False, assign=patcher.is_dynamic())
        except RuntimeError as e:  # a tensor of another shape
            raise ValueError(f"{name} is not a Kandinsky ImageSR 2.0 transformer (its weights do not fit the model): "
                             f"pick its file.") from e
        if missing or unexpected:
            raise ValueError(f"{name} is not a Kandinsky ImageSR 2.0 transformer (missing: {first_names(missing) or '-'}; "
                             f"unexpected: {first_names(unexpected) or '-'}): pick its file.")
        _Loaded.dit_path, _Loaded.dit = path, patcher
    return _Loaded.dit


def vae(path):
    """Core's VAE of the file at `path`, kept while it is asked for again. ValueError naming the file when it is not a
    FLUX.1-type VAE (16 latent channels, 8x)."""
    if _Loaded.vae_path != path or _Loaded.vae is None:
        import comfy.model_management as mm
        import comfy.sd
        import comfy.utils

        from .config import VAE_FACTOR

        if _drop_vae():
            mm.soft_empty_cache()
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        loaded = comfy.sd.VAE(sd=sd, metadata=metadata)
        loaded.throw_exception_if_invalid()
        if loaded.latent_channels != 16 or loaded.downscale_ratio != VAE_FACTOR or loaded.latent_dim != 2:
            raise ValueError(f"{os.path.basename(path)} is not the FLUX.1 VAE Kandinsky ImageSR 2.0 runs with "
                             f"(16 latent channels, {VAE_FACTOR}x): pick its file.")
        _Loaded.vae_path, _Loaded.vae = path, loaded
    return _Loaded.vae
