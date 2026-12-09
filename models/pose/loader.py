"""The pose models: the person detector (YOLOv10x) and the pose estimators (ViTPose-H, and with a Sapiens2 pose_model
Sapiens2), each a module in a ModelPatcher held by the model center (models/shared/), one per file in the process and
shared with ComfyUI-BCVideoNodes when both packs are installed. ComfyUI's model management loads it before each run
(native.load_models) and offloads it when it needs the room. unload() drops them all; the full clear calls it
(pipelines/process_monitor/clear.py release_pack_models)."""

from ...libs.tensor_census import module_bytes


def unload():
    """Drops the pose models the model center holds, whichever pack loaded them (the next load builds them again):
    {file name: bytes of its weights}, {} when none was built."""
    import os

    from ..shared import center, pose_checkpoint, sapiens2

    # a Sapiens2 entry is (ModelPatcher, compute dtype, quantized); the others are the ModelPatcher
    return {os.path.basename(real): module_bytes((value[0] if isinstance(value, tuple) else value).model)
            for _, real, value in center.drop([pose_checkpoint.KIND, sapiens2.KIND])}


def _load(cls, filename, url=None):
    """The wrapper `cls` of the file `filename`, downloaded from `url` (None: the detection folder of
    beycanai/utility-models) when missing: built on every call, its module from the model center."""
    from .weights import weights_path

    return cls(weights_path(filename) if url is None else weights_path(filename, url))


def load_pose_models(detector=True):
    """(detector, pose model), the files downloaded into models/detection on first use. With `detector` False the
    detector is neither downloaded nor built and None is returned in its place (the person boxes are supplied). Call
    native.load_models on them before running them."""
    from .vitpose import ViTPose
    from .weights import DETECTOR, POSE
    from .yolo import Yolo

    return (_load(Yolo, DETECTOR) if detector else None), _load(ViTPose, POSE)


def load_pose_estimator(name):
    """The pose estimator of the pose_model `name` (choices.py: a Sapiens2 model, "Sapiens2 <size> <precision>", or
    ViTPose-H), its file downloaded into models/detection on first use. Call native.load_models on it before running
    it."""
    from ..common import registry
    from .choices import pose_model
    from .sapiens2 import Sapiens2Pose
    from .vitpose import ViTPose

    if name not in registry.names(registry.POSE):
        raise ValueError(f"unknown pose model {name!r}; expected one of {', '.join(registry.names(registry.POSE))}")
    model = pose_model(name)
    return _load(Sapiens2Pose if model.sapiens2 else ViTPose, model.file, model.url)
