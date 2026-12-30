"""Kandinsky ImageSR 2.0: the transformer file and the VAE file the node picks, held by the model center
(models/shared/center.py, this pack's kinds TRANSFORMER_KIND and VAE_KIND, the variants of FAMILY), one of each at
a time, under ComfyUI's model management. Between runs both stay loaded until ComfyUI needs the room, or the full
clear drops them (unload).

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
FAMILY = "bcnodes/kandinsky_imagesr"
TRANSFORMER_KIND = f"{FAMILY}:transformer"  # its ModelPatcher (comfy.model_patcher.CoreModelPatcher)
VAE_KIND = f"{FAMILY}:vae"  # core's comfy.sd.VAE


def _drop(families):
    """Drops the held models of `families` (FAMILY, TRANSFORMER_KIND or VAE_KIND): {file name: bytes of its weights}."""
    from ..shared import center

    return {os.path.basename(real): module_bytes(model.model if kind == TRANSFORMER_KIND else model.first_stage_model)
            for kind, real, model in center.drop(families)}


def unload():
    """Drops the held transformer and VAE (they load again on the node's next run): {file name: bytes of its
    weights}, {} when none was held."""
    return _drop([FAMILY])


def dit(path):
    """The ModelPatcher of the transformer file at `path`, built once per file (another file drops the held one
    first); the caller loads it (load_models_gpu) before each use. ValueError naming the file when it is not a
    Kandinsky ImageSR 2.0 transformer."""
    from ..shared import center

    def build(file):
        import comfy.model_management as mm
        import comfy.model_patcher
        import comfy.ops
        import comfy.storage
        import comfy.utils

        from ...libs.lora_keys import first_names
        from .config import transformer_config
        from .net import KandinskyImageSR

        if _drop([TRANSFORMER_KIND]):  # the center builds only a file it does not hold: one it held is another file
            mm.soft_empty_cache()
        name = os.path.basename(file)
        sd, metadata = comfy.utils.load_torch_file(file, safe_load=True, return_metadata=True)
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
        return patcher

    return center.load(TRANSFORMER_KIND, path, build)


def vae(path):
    """Core's VAE of the file at `path`, kept while it is asked for again (another file drops the held one first).
    ValueError naming the file when it is not a FLUX.1-type VAE (16 latent channels, 8x)."""
    from ..shared import center

    def build(file):
        import comfy.model_management as mm
        import comfy.sd
        import comfy.utils

        from .config import VAE_FACTOR

        if _drop([VAE_KIND]):  # the center builds only a file it does not hold: one it held is another file
            mm.soft_empty_cache()
        sd, metadata = comfy.utils.load_torch_file(file, safe_load=True, return_metadata=True)
        loaded = comfy.sd.VAE(sd=sd, metadata=metadata)
        loaded.throw_exception_if_invalid()
        if loaded.latent_channels != 16 or loaded.downscale_ratio != VAE_FACTOR or loaded.latent_dim != 2:
            raise ValueError(f"{os.path.basename(file)} is not the FLUX.1 VAE Kandinsky ImageSR 2.0 runs with "
                             f"(16 latent channels, {VAE_FACTOR}x): pick its file.")
        return loaded

    return center.load(VAE_KIND, path, build)
