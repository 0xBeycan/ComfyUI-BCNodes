"""The SAM 3 model cache: one checkpoint (model and clip) held at a time. comfy.sd is
imported on the first load. The widget lists every file in models/checkpoints: a checkpoint
that is not SAM 3 (core's SAM3 config, SAM 3.1's included) or holds no text encoder is an
error naming it, never cached."""

from ...libs.tensor_census import module_bytes
from .checkpoint import DEFAULT_SAM3, path


class _Sam3:
    name = None
    model = None
    clip = None


def unload():
    """Drops the cached checkpoint, model and text encoder (it loads again on its node's next run):
    {its name: bytes of their weights}, {} when none was held."""
    held = {}
    if _Sam3.model is not None:
        held[_Sam3.name] = module_bytes(_Sam3.model.model, getattr(_Sam3.clip, "cond_stage_model", None))
    _Sam3.name, _Sam3.model, _Sam3.clip = None, None, None
    return held


def load(name):
    if _Sam3.name == name and _Sam3.model is not None:
        return _Sam3.model, _Sam3.clip
    import comfy.sd
    import comfy.supported_models

    unload()
    model, clip = comfy.sd.load_checkpoint_guess_config(path(name), output_vae=False, output_clip=True)[:2]
    config = model.model.model_config
    pick = f"pick {DEFAULT_SAM3} or another SAM 3 checkpoint"
    if not isinstance(config, comfy.supported_models.SAM3):
        problem = f"is not a SAM 3 checkpoint (ComfyUI reads it as {type(config).__name__})"
    elif clip is None:
        problem = "holds no SAM 3 text encoder, which the text prompts need"
    else:
        problem = None
    if problem is not None:
        del model, clip  # the error's traceback keeps this frame: it must not keep the checkpoint loaded
        raise ValueError(f"{name} {problem}: {pick}")
    _Sam3.name, _Sam3.model, _Sam3.clip = name, model, clip
    return _Sam3.model, _Sam3.clip
