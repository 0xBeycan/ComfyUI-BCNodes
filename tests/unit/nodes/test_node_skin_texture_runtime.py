"""Skin Texture's skin-mask reuse (nodes/skin_texture.py, pipelines/skin_texture.py) through ComfyUI's executor, in this
process (the comfy_runtime fixture), one executor across the runs so an unchanged upstream output reaches the node as the
same object, with a stand-in SAM 3 (a skin square, an excluded strip, a face box):

- texture, detail, pore_scale, feather, seed and exclude_mask re-run the node and reuse SAM 3's skin mask and face gate;
  the outputs are a fresh run's;
- a run with only skin_mask linked keeps the mask, and a later run with image linked adds the gate to it;
- threshold runs SAM 3 again.
"""

import copy

import pytest
import torch

from _prompt import N

H = W = 64
REUSED = "[BCNodes] Skin Texture: skin segmentation reused (inputs unchanged)"


@pytest.fixture
def world(comfy_runtime, bcnodes, sampling_test_nodes, monkeypatch):
    """(the base prompt, the prompts SAM 3 was asked, in order)."""
    flow = bcnodes["pipelines.skin_texture"]
    calls = []

    def detect(model, cond, image, threshold, **kw):
        calls.append(cond)
        mask = torch.zeros(image.shape[0], H, W)
        if cond == flow.SKIN_PROMPT:
            mask[:, 8:56, 8:56] = 1.0
        elif cond == flow.EXCLUDE_PROMPT:
            mask[:, 20:24, 8:56] = 1.0
        return mask, [[{"x": 8.0, "y": 8.0, "width": 20.0, "height": 12.0, "score": 0.9}] for _ in range(image.shape[0])]

    monkeypatch.setattr(flow, "load", lambda name: ("sam", "clip"))
    monkeypatch.setattr(flow, "text_condition", lambda clip, text: text)
    monkeypatch.setattr(flow, "detect", detect)
    exclude = torch.zeros(1, H, W, 3)  # an IMAGE, its red channel the exclude mask
    exclude[:, 40:44, :, 0] = 1.0
    sampling_test_nodes(monkeypatch, None, torch.zeros(1), None, {}, image=exclude)
    prompt = {"4": N("EmptyImage", width=W, height=H, batch_size=2, color=0x9A7060),
              "5": N("BC_SkinTexture", image=["4", 0], sam3_model=bcnodes["models.sam3.checkpoint"].DEFAULT_SAM3,
                     texture=0.35, detail=0.45, pore_scale=1.0, feather=8, seed=0, threshold=0.5),
              "6": N("PreviewAny", source=["5", 0]), "7": N("PreviewAny", source=["5", 1])}
    return prompt, calls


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


def with_exclude(prompt):
    out = changed(prompt, exclude_mask=["8", 0])
    out["8"] = N("ImageToMask", image=["9", 0], channel="red")
    out["9"] = N("BCTest_DImage")
    return out


@pytest.mark.parametrize("change", [{"texture": 0.6}, {"detail": 1.0}, {"pore_scale": 2.0}, {"feather": 0}, {"seed": 7},
                                    "exclude_mask"])
def test_a_texture_widget_reuses_the_skin_mask(comfy_runtime, world, caplog, change):
    caplog.set_level("INFO")
    prompt, calls = world
    after = with_exclude(prompt) if change == "exclude_mask" else changed(prompt, **change)
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    asked = len(calls)
    assert asked == 6  # skin and exclusion per frame, the face per frame
    ex = run(comfy_runtime, ex, after)
    assert len(calls) == asked and REUSED in caplog.text
    reused = outputs(ex)
    fresh = outputs(run(comfy_runtime, None, after))
    assert len(calls) == 2 * asked
    assert len(reused) == len(fresh) == 2 and all(torch.equal(a, b) for a, b in zip(reused, fresh))


def test_the_gate_is_added_to_a_mask_kept_without_it(comfy_runtime, world):
    prompt, calls = world
    mask_only = changed(prompt, bc_linked_heavy="skin_mask")  # the link stamp (nodes/common.py) the server would write
    del mask_only["6"]
    ex = run(comfy_runtime, comfy_runtime.executor(), mask_only)
    assert "face:2" not in calls and len(calls) == 4
    ex = run(comfy_runtime, ex, changed(prompt, texture=0.6))
    assert calls[4:] == ["face:2", "face:2"]
    reused = outputs(ex)
    fresh = outputs(run(comfy_runtime, None, changed(prompt, texture=0.6)))
    assert all(torch.equal(a, b) for a, b in zip(reused, fresh))


def test_threshold_runs_sam3_again(comfy_runtime, world):
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    run(comfy_runtime, ex, changed(prompt, threshold=0.6))
    assert len(calls) == 12
