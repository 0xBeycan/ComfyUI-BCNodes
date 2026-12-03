"""Pose fakes shared by the pose tests (ported from ComfyUI-BCVideoNodes' tests/pose_fakes.py), and the `pose`,
`rules` and `wrappers` names the test bodies read pack names through.

FakePose, FakeDetector and frames stand in for the models and the clip. No real model. ScriptedDetector and
RecordingPose script a clip's person boxes and keypoints (tests/layers/pipelines/test_pipe_pose_data.py).

A Names object reads `module.attr` of the pack bound by the `bcnodes` fixture at access time, and forwards setattr
to that module, so monkeypatch.setattr(pose, "_to_device", fake) patches the pipeline's own name.
"""
import importlib

import numpy as np
import pytest
import torch

from _harness import PKG_NAME


class Names:
    """{name: (pack module, attribute)} read at access time; setattr / delattr go to the module."""

    # No instance __dict__: pytest 9's monkeypatch takes the value to restore from the target's __dict__ when it has
    # one, found nothing there and deleted the module's own attribute on undo.
    __slots__ = ("_table",)

    def __init__(self, table):
        object.__setattr__(self, "_table", table)

    def _module(self, name):
        if name not in self._table:
            raise AttributeError(f"{name} is not in this Names table")
        module, attr = self._table[name]
        return importlib.import_module(f"{PKG_NAME}.{module}"), attr

    def __getattr__(self, name):
        module, attr = self._module(name)
        return getattr(module, attr)

    def __setattr__(self, name, value):
        module, attr = self._module(name)
        setattr(module, attr, value)

    def __delattr__(self, name):
        module, attr = self._module(name)
        delattr(module, attr)


class Module:
    """A pack module, read at access time."""

    def __init__(self, name):
        self.name = name

    def __getattr__(self, attr):
        return getattr(importlib.import_module(f"{PKG_NAME}.{self.name}"), attr)


def same(a, b):
    """Equal nested outputs: tensors and arrays by value, the rest by ==."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if hasattr(a, "__dict__") and type(a) is type(b):
        return same(vars(a), vars(b))
    return a == b


def _refs(module, *names):
    return {name: (module, name) for name in names}


pose = Names({
    **_refs("pipelines.pose", "KEY_FRAME_BODY_POINTS", "PoseConfig", "asdict", "detect", "draw",
            "key_frame_body_points", "pose_detection", "_to_device", "float_frame"),
    **_refs("libs.pose.wan.pose2d_utils", "AAPoseMeta"),
    **_refs("libs.pose.wan.human_visualization", "draw_aapose_by_meta_new"),
    **_refs("libs.pose.bbox", "widen_over_time"),
})
rules = Names(_refs("libs.pose.draw_rules", "RULES", "back_view_faces", "duplicate_hands", "hidden_parts",
                    "mirrored_arms", "overlong_forearms"))
wrappers = Names({**_refs("models.pose.vitpose", "ViTPose"), **_refs("models.pose.yolo", "Yolo"),
                  **_refs("models.pose.native", "load_models")})

B, H, W = 12, 160, 120


class FakePose:
    """A pose model that puts every keypoint at the crop centre plus a fixed offset per
    keypoint, confidence `conf` (per keypoint when an array)."""

    input_shape = [1, 3, 256, 192]

    def __init__(self, conf=0.9):
        self.conf = np.broadcast_to(np.asarray(conf, dtype=np.float32), (133,))
        self.calls = 0

    def __call__(self, img, center, scale):
        assert img.shape == (1, 3, 256, 192)
        self.calls += 1
        kp = np.zeros((1, 133, 3), dtype=np.float32)
        kp[0, :, 0] = center[0][0] + np.linspace(-20, 20, 133)
        kp[0, :, 1] = center[0][1] + np.linspace(-40, 40, 133)
        kp[0, :, 2] = self.conf
        return kp


class FakeDetector:
    """Returns the same person box on every frame, the way the Yolo wrapper hands it over."""

    threshold_conf = 0.05

    def __init__(self):
        self.seen_threshold = None

    def __call__(self, img, shape):
        self.seen_threshold = self.threshold_conf
        return [[{"bbox": np.array([30.0, 20.0, 90.0, 140.0, 0.9]), "track_id": 0, "person_count": 1}]]


@pytest.fixture(autouse=True)
def no_device(bcnodes, monkeypatch):
    monkeypatch.setattr(pose, "_to_device", lambda *models: None)


def frames():
    return torch.rand(B, H, W, 3)


# --- a scripted clip -----------------------------------------------------------------------------

# One detector row per frame of `frames()`, as (x1, y1, x2, y2, score, person_count); None is a
# frame the detector found nobody on.
DETECTOR_ROWS = (
    (30.0, 20.0, 90.0, 128.0, 0.9, 1),
    (31.0, 21.0, 91.0, 128.0, 0.88, 1),
    (32.0, 20.0, 92.0, 129.0, 0.9, 1),
    None,                                  # undetected
    (33.0, 22.0, 93.0, 129.0, 0.9, 1),
    (40.0, 30.0, 46.0, 128.0, 0.8, 1),     # 6 px wide: below MIN_BOX_SIDE
    (35.0, 20.0, 95.0, 130.0, 0.9, 1),
    (5.0, 21.0, 65.0, 128.0, 0.9, 1),      # 5 px from the left edge
    (36.0, 21.0, 96.0, 130.0, 0.9, 1),
    (36.0, 22.0, 96.0, 130.0, 0.9, 2),     # two people
    (37.0, 22.0, 97.0, 131.0, 0.9, 1),
    (38.0, 23.0, 98.0, 131.0, 0.1, 1),     # kept at the default threshold, dropped at 0.2
)


class ScriptedDetector:
    """A person detector that hands over one scripted row per call the way the Yolo wrapper
    does, and records every call: the image, the frame shape and the threshold it ran at. A
    row that is None, or scores below `threshold_conf`, is a frame without a person: the whole
    frame with score -1 and no person count."""

    threshold_conf = 0.05

    def __init__(self, rows=DETECTOR_ROWS):
        self.rows = rows
        self.calls = []

    def __call__(self, img, shape):
        self.calls.append((img.copy(), shape.copy(), self.threshold_conf))
        row = self.rows[len(self.calls) - 1]
        height, width = shape[0]
        if row is None or row[4] < self.threshold_conf:
            return [[{"bbox": np.array([0.0, 0.0, 1.0 * width, 1.0 * height, -1.0]), "track_id": -1}]]
        return [[{"bbox": np.array(row[:5], dtype=np.float64), "track_id": 0, "person_count": row[5]}]]


def _recording_layout():
    """133 keypoints in frame pixels inside the person box of DETECTOR_ROWS, confidence 0.9.
    The nose sits 0.4 px left of the frame, the right ankle 0.12 px inside its right edge and
    the left ankle below it."""
    k = np.arange(133)
    layout = np.stack([32.0 + (k % 14) * 4.0, 22.0 + (k // 14) * 10.0, np.full(133, 0.9)], axis=1)
    layout[0, 0] = -0.4
    layout[16, 0] = W - 0.12
    layout[15, 1] = H + 4.0
    return layout.astype(np.float32)


class RecordingPose:
    """A pose model that records every call's crop, centre and scale and answers with
    `_recording_layout`, moved down `drift` px per call, whatever the crop."""

    input_shape = [1, 3, 256, 192]

    def __init__(self, drift=0.25):
        self.layout = _recording_layout()
        self.drift = drift
        self.calls = []

    def keypoints(self, i):
        kp = self.layout.copy()
        kp[:, 1] += np.float32(self.drift * i)
        return kp

    def __call__(self, img, center, scale):
        self.calls.append((img.copy(), np.array(center), np.array(scale)))
        return self.keypoints(len(self.calls) - 1)[None]
