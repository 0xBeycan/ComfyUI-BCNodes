"""SAM 3 for this pack's nodes: the checkpoint and its text encoder through the model center
(models/shared/sam3.py), one SAM 3 checkpoint held at a time and shared with ComfyUI-BCVideoNodes when both packs
are installed. The widget lists every file in models/checkpoints: a checkpoint that is not SAM 3 (core's SAM3
config, SAM 3.1's included) or holds no text encoder is an error naming it, never held."""

from ...libs.tensor_census import module_bytes
from .checkpoint import path


def unload():
    """Drops the held SAM 3 checkpoint, model and text encoder, whichever pack loaded it (it loads again on its
    node's next run): {its file name: bytes of their weights}, {} when none was held."""
    import os

    from ..shared import center, sam3

    return {os.path.basename(real): module_bytes(model.model, getattr(clip, "cond_stage_model", None))
            for _, real, (model, clip) in center.drop([sam3.KIND])}


def load(name):
    """(model, clip) of the SAM 3 checkpoint `name`, with its text encoder."""
    from ..shared import sam3

    return sam3.load(path(name), name, text_encoder=True)
