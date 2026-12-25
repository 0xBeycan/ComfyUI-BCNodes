"""Pose Detection's detection reuse (nodes/pose.py, pipelines/pose.py _detection) through ComfyUI's executor, in this
process (the comfy_runtime fixture), one executor across the runs so an unchanged upstream output reaches the node as the
same object, with the fake detector and pose model (tests/_pose_fakes.py) held across the runs as the model center holds
the real ones:

- a drawing widget (body_stick_width, hand_stick_width, draw_head, draw_threshold, the draw size, Pose Config's drawing
  fields) re-runs the node and reuses the detection; the outputs are a fresh run's, and an earlier run's pose_data keeps
  its own draw_threshold;
- Pose Config's detection fields run the detection again.
"""

import copy
import dataclasses

import pytest

from _pose_fakes import FakeDetector, FakePose, pose, same
from _pose_fakes import no_device  # noqa: F401  (registers the autouse fixture `no_device`)
from _prompt import N

REUSED = "[BCNodes] Pose Detection: pose reused (inputs unchanged)"


@pytest.fixture
def world(comfy_runtime, bcnodes, monkeypatch):
    """(the base prompt, the fake pose model: its calls count the crops it was run on)."""
    yolo, vitpose = FakeDetector(), FakePose()
    monkeypatch.setattr(bcnodes["models.pose.loader"], "load_pose_models",
                        lambda detector=True: (yolo if detector else None, vitpose))
    widgets = dataclasses.asdict(pose.PoseConfig())
    prompt = {"1": N("EmptyImage", width=120, height=160, batch_size=2, color=0x808080),
              "2": N("BC_PoseConfig", **widgets),
              "3": N("BC_PoseDetection", images=["1", 0], body_stick_width=-1, hand_stick_width=-1, draw_head=True,
                     draw_threshold=0.5, pose_config=["2", 0]),
              "4": N("PreviewAny", source=["3", 0]), "5": N("PreviewAny", source=["3", 3])}
    return prompt, vitpose


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex)
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def outputs(ex):
    return [value[0] for value in ex.caches.outputs.get_local("3").outputs]


def changed(prompt, node="3", **inputs):
    out = copy.deepcopy(prompt)
    out[node]["inputs"].update(inputs)
    return out


DRAWING = [("3", {"body_stick_width": 3}), ("3", {"hand_stick_width": 2}), ("3", {"draw_head": False}),
           ("3", {"draw_threshold": 0.7}), ("2", {"min_keypoint_conf": 0.5}), ("2", {"forearm_limit": 2.0}),
           ("2", {"limb_dedup": True}), ("2", {"back_view_face": True})]


@pytest.mark.parametrize("node, change", DRAWING)
def test_a_drawing_widget_reuses_the_detection(comfy_runtime, world, caplog, node, change):
    caplog.set_level("INFO")
    prompt, vitpose = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    crops = vitpose.calls
    assert crops == 2
    first = outputs(ex)
    ex = run(comfy_runtime, ex, changed(prompt, node, **change))
    assert vitpose.calls == crops and REUSED in caplog.text
    reused = outputs(ex)
    fresh = outputs(run(comfy_runtime, None, changed(prompt, node, **change)))
    assert vitpose.calls == 2 * crops
    assert len(reused) == len(fresh) == 4 and all(same(a, b) for a, b in zip(reused, fresh))
    assert first[1]["draw_threshold"] == 0.5 and first[1] is not reused[1]


@pytest.mark.parametrize("change", [{"detection_threshold": 0.2}, {"box_window": 1}, {"edge_snap": True}])
def test_a_detection_field_runs_it_again(comfy_runtime, world, change):
    prompt, vitpose = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    run(comfy_runtime, ex, changed(prompt, "2", **change))
    assert vitpose.calls == 4
