"""SeedVR2 Framing Downscale's face-measurement reuse (nodes/seedvr2.py, pipelines/seedvr2/framing.py) through ComfyUI's
executor, in this process (the comfy_runtime fixture), one executor across the runs so an unchanged upstream output reaches
the node as the same object, with a stand-in SAM 3 (one face box a quarter of the frame tall):

- a band threshold or a factor re-runs the node and reuses the measurement; the outputs are a fresh run's;
- detection_threshold measures again.
"""

import copy

import pytest

from _prompt import N

REUSED = "[BCNodes] SeedVR2 Framing Downscale: face measurement reused (inputs unchanged)"


@pytest.fixture
def world(comfy_runtime, bcnodes, monkeypatch):
    """(the base prompt, the thresholds SAM 3 was asked with, one per chunk)."""
    framing = bcnodes["pipelines.seedvr2.framing"]
    calls = []

    def detect(model, cond, image, threshold, refine_iterations=2):
        calls.append(threshold)
        return None, [[dict(x=0.0, y=0.0, width=10.0, height=16.0, score=0.9)]] * image.shape[0]

    monkeypatch.setattr(framing, "load", lambda name: (None, None))
    monkeypatch.setattr(framing, "detect", detect)
    monkeypatch.setattr(framing, "text_condition", lambda clip, text: None)
    prompt = {"1": N("EmptyImage", width=48, height=64, batch_size=1, color=0),
              "2": N("BC_SeedVR2FramingDownscale", image=["1", 0],
                     sam3_model=bcnodes["models.sam3.checkpoint"].DEFAULT_SAM3, close_up_min_face=0.3,
                     close_up_factor=0.5, medium_min_face=0.18, medium_factor=0.75, far_factor=1.0, no_face_factor=1.0,
                     detection_threshold=0.5),
              "3": N("PreviewAny", source=["2", 0])}
    return prompt, calls


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex)
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def changed(prompt, **inputs):
    out = copy.deepcopy(prompt)
    out["2"]["inputs"].update(inputs)
    return out


@pytest.mark.parametrize("change", [{"close_up_min_face": 0.2, "medium_min_face": 0.1}, {"close_up_factor": 0.4},
                                    {"medium_min_face": 0.26}, {"medium_factor": 0.6}, {"far_factor": 0.9},
                                    {"no_face_factor": 0.8}])
def test_a_band_widget_reuses_the_measurement(comfy_runtime, world, caplog, change):
    caplog.set_level("INFO")
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    ex = run(comfy_runtime, ex, changed(prompt, **change))
    assert len(calls) == 1 and REUSED in caplog.text
    reused = ex.caches.outputs.get_local("2").outputs
    fresh = run(comfy_runtime, None, changed(prompt, **change)).caches.outputs.get_local("2").outputs
    assert len(calls) == 2 and reused == fresh


def test_detection_threshold_measures_again(comfy_runtime, world):
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    run(comfy_runtime, ex, changed(prompt, detection_threshold=0.6))
    assert calls == [0.5, 0.6]
