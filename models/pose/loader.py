"""The pose models' cache: the person detector (YOLOv10x) and the pose estimator (ViTPose-H), each built once and
kept, its module in a ModelPatcher ComfyUI's model management loads before each run (native.load_models) and offloads
when it needs the room. unload() drops both; the full clear calls it (pipelines/process_monitor/clear.py
release_pack_models)."""

from ...libs.tensor_census import module_bytes


class _Loaded:
    models = {}  # file name -> the wrapper (vitpose.ViTPose, yolo.Yolo)


def unload():
    """Drops every model built so far (the next load builds it again): {file name: bytes of its weights}, {} when
    none was built."""
    held = {filename: module_bytes(model.net) for filename, model in _Loaded.models.items()}
    _Loaded.models = {}
    return held


def _load(cls, filename):
    from .weights import weights_path

    if filename not in _Loaded.models:
        _Loaded.models[filename] = cls(weights_path(filename))
    return _Loaded.models[filename]


def load_pose_models(detector=True):
    """(detector, pose model), the files downloaded into models/detection on first use. With `detector` False the
    detector is neither downloaded nor built and None is returned in its place (the person boxes are supplied). Call
    native.load_models on them before running them."""
    from .vitpose import ViTPose
    from .weights import DETECTOR, POSE
    from .yolo import Yolo

    return (_load(Yolo, DETECTOR) if detector else None), _load(ViTPose, POSE)
