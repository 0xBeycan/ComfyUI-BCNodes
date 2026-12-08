"""The pose models: the person detector (YOLOv10x) and the pose estimator (ViTPose-H), each a module in a
ModelPatcher held by the model center (models/shared/pose_checkpoint.patcher), one per file in the process and
shared with ComfyUI-BCVideoNodes when both packs are installed. ComfyUI's model management loads it before each run
(native.load_models) and offloads it when it needs the room. unload() drops both; the full clear calls it
(pipelines/process_monitor/clear.py release_pack_models)."""

from ...libs.tensor_census import module_bytes


def unload():
    """Drops the pose models the model center holds, whichever pack loaded them (the next load builds them again):
    {file name: bytes of its weights}, {} when none was built."""
    import os

    from ..shared import center, pose_checkpoint

    return {os.path.basename(real): module_bytes(patcher.model)
            for _, real, patcher in center.drop([pose_checkpoint.KIND])}


def _load(cls, filename):
    """The wrapper `cls` of the file `filename`: built on every call, its module from the model center."""
    from .weights import weights_path

    return cls(weights_path(filename))


def load_pose_models(detector=True):
    """(detector, pose model), the files downloaded into models/detection on first use. With `detector` False the
    detector is neither downloaded nor built and None is returned in its place (the person boxes are supplied). Call
    native.load_models on them before running them."""
    from .vitpose import ViTPose
    from .weights import DETECTOR, POSE
    from .yolo import Yolo

    return (_load(Yolo, DETECTOR) if detector else None), _load(ViTPose, POSE)
