"""The pose model files (models/shared/pose_checkpoint.py: the files both packs load, at the same paths, so a
machine with both packs downloads each once): each in ComfyUI's `detection` model folder, downloaded there when
missing from the detection folder of beycanai/utility-models."""

from ..shared.pose_checkpoint import FOLDER, URL
from ..shared.pose_checkpoint import VITPOSE_H as POSE
from ..shared.pose_checkpoint import YOLOV10X as DETECTOR

__all__ = ["DETECTOR", "POSE", "weights_path"]


def weights_path(filename):
    """The path of `filename` in ComfyUI's detection folders, downloaded into the first of them when missing."""
    from ..common.download import model_file

    return model_file(FOLDER, filename, URL + filename)
