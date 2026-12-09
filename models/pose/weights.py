"""The pose model files (models/shared/pose_checkpoint.py and models/shared/sapiens2.py: the files both packs load, at
the same paths, so a machine with both packs downloads each once): each in ComfyUI's `detection` model folder,
downloaded there when missing, YOLOv10x and ViTPose-H from the detection folder of beycanai/utility-models, the
Sapiens2 files from the top of beycanai/sapiens2-convrot (choices.py)."""

from ..shared.pose_checkpoint import FOLDER, URL
from ..shared.pose_checkpoint import VITPOSE_H as POSE
from ..shared.pose_checkpoint import YOLOV10X as DETECTOR

__all__ = ["DETECTOR", "POSE", "weights_path"]


def weights_path(filename, url=URL):
    """The path of `filename` in ComfyUI's detection folders, downloaded from `url` + `filename` into the first of them
    when missing."""
    from ..common.download import model_file

    return model_file(FOLDER, filename, url + filename)
