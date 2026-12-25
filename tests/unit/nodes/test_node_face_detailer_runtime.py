"""Face Detailer's reuse (nodes/detailer.py, pipelines/detailer/face.py) through ComfyUI's executor, in this process (the
comfy_runtime fixture), one executor across the runs so an unchanged upstream output reaches the node as the same object,
with a stand-in SAM 3 (one face, its two eyes) and a stand-in core pass that paints each region with values of its
settings:

- an eye widget (eye_size, eye_crop_size, eye_denoise, eyes) re-runs the node and reuses the face detection and the
  first face pass; the outputs are a fresh run's;
- a sampling widget (seed, steps, cfg, sampler, scheduler, denoise, face_size, face_crop_size, max_face_height) reuses
  the face detection and samples the face again; the outputs are a fresh run's;
- threshold runs the detection and the face pass again.
"""

import copy

import pytest
import torch

from _prompt import N

H = W = 200
FACES_REUSED = "[BCNodes] Face Detailer: face detection reused (inputs unchanged)"
FIRST_REUSED = "[BCNodes] Face Detailer: first face pass reused (inputs unchanged)"


@pytest.fixture
def world(comfy_runtime, bcnodes, model_patcher, stand_in_vae, sampling_test_nodes, monkeypatch):
    """(the base prompt, the calls: ("detect", prompt) and ("detail", "face" or "eyes") in order)."""
    flow = bcnodes["pipelines.detailer.face"]
    calls = []

    def detect(sam, cond, image, threshold, refine_iterations=2, individual_masks=False):
        calls.append(("detect", cond))
        if cond == "face:200":
            mask = torch.zeros(1, H, W)
            mask[0, 20:120, 20:100] = 1.0
            return mask, None
        eyes = torch.zeros(1, image.shape[1], image.shape[2])
        eyes[0, 20:30, 10:70] = 1.0
        return eyes, None

    def detail(frame, located, model, sampler, s):
        crop, region = located
        calls.append(("detail", "face" if int(region.sum()) > 1000 else "eyes"))
        frame[crop.y0:crop.y1, crop.x0:crop.x1][region] = (s.denoise + s.seed / 100 + s.steps / 1000 + s.cfg / 10000
                                                            + s.size / 1e5 + s.crop_size / 1e6)

    monkeypatch.setattr(flow, "load", lambda name: ("sam", "clip"))
    monkeypatch.setattr(flow, "text_condition", lambda clip, text: text)
    monkeypatch.setattr(flow, "detect", detect)
    monkeypatch.setattr(flow, "detail", detail)
    monkeypatch.setattr(flow, "differential", lambda model: ("dd", model))
    base = sampling_test_nodes(monkeypatch, model_patcher(), torch.zeros(1, 8, 32), stand_in_vae(frames=False), {})
    prompt = {**base, "4": N("EmptyImage", width=W, height=H, batch_size=1, color=0x808080),
              "5": N("BC_FaceDetailer", image=["4", 0], model=["1", 0], vae=["3", 0], positive=["2", 0],
                     negative=["2", 0], seed=0, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=0.5,
                     face_size=128, face_crop_size=256, max_face_height=384, eye_size=64, eye_crop_size=256,
                     eye_denoise=0.35, sam3_model=bcnodes["models.sam3.checkpoint"].DEFAULT_SAM3, threshold=0.5,
                     face=True, eyes=True),
              "6": N("PreviewAny", source=["5", 1])}
    return prompt, calls


def counts(calls):
    """(face detections, face passes, eye passes)."""
    return calls.count(("detect", "face:200")), calls.count(("detail", "face")), calls.count(("detail", "eyes"))


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex)
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def outputs(ex):
    return [value[0] for value in ex.caches.outputs.get_local("5").outputs]


def changed(prompt, **inputs):
    out = copy.deepcopy(prompt)
    out["5"]["inputs"].update(inputs)
    return out


def same_as_fresh(runtime, ex, prompt):
    reused = outputs(ex)  # read before the next run binds its own prompt to the cache
    fresh = outputs(run(runtime, None, prompt))
    return len(reused) == len(fresh) == 2 and all(torch.equal(a, b) for a, b in zip(reused, fresh))


@pytest.mark.parametrize("change", [{"eye_size": 128}, {"eye_crop_size": 320}, {"eye_denoise": 0.2}, {"eyes": False}])
def test_an_eye_widget_reuses_the_detection_and_the_face_pass(comfy_runtime, world, caplog, change):
    caplog.set_level("INFO")
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    assert counts(calls)[:2] == (1, 1)
    ex = run(comfy_runtime, ex, changed(prompt, **change))
    assert counts(calls)[:2] == (1, 1)
    assert FACES_REUSED in caplog.text and FIRST_REUSED in caplog.text
    assert same_as_fresh(comfy_runtime, ex, changed(prompt, **change))


@pytest.mark.parametrize("change", [{"seed": 1}, {"steps": 5}, {"cfg": 2.0}, {"sampler_name": "heun"},
                                    {"scheduler": "beta"}, {"denoise": 0.6}, {"face_size": 192},
                                    {"face_crop_size": 320}, {"max_face_height": 200}])
def test_a_sampling_widget_reuses_the_detection_only(comfy_runtime, world, caplog, change):
    caplog.set_level("INFO")
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    ex = run(comfy_runtime, ex, changed(prompt, **change))
    assert counts(calls)[:2] == (1, 2)
    assert FACES_REUSED in caplog.text and FIRST_REUSED not in caplog.text
    assert same_as_fresh(comfy_runtime, ex, changed(prompt, **change))


def test_threshold_runs_the_detection_and_the_face_pass_again(comfy_runtime, world):
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    run(comfy_runtime, ex, changed(prompt, threshold=0.6))
    assert counts(calls)[:2] == (2, 2)
