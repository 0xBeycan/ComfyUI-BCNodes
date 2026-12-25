"""BiRefNet Remove Background's matte reuse (nodes/birefnet.py, pipelines/matting.py) through ComfyUI's executor, in this
process (the comfy_runtime fixture), one executor across the runs so an unchanged upstream output reaches the node as the
same object, with a stand-in BiRefNet pass (a radial matte per frame, its frames counted):

- a matte option (sensitivity, mask_blur, mask_offset, invert_output, refine_foreground, background, background_color)
  re-runs the node and reuses the raw mattes; the outputs are a fresh run's;
- the model makes them again.
"""

import copy

import pytest
import torch

from _prompt import N

REUSED = "[BCNodes] BiRefNet Remove Background: matte reused (inputs unchanged)"


@pytest.fixture
def world(comfy_runtime, bcnodes, monkeypatch):
    """(the base prompt, the checkpoints of every frame the stand-in matted)."""
    flow = bcnodes["pipelines.matting"]
    frames = []

    def matte(model, rgb):
        h, w = rgb.shape[1:3]
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        for _ in rgb:
            frames.append(model)
            yield (1 - (xs ** 2 + ys ** 2).sqrt()).clamp(0, 1)

    monkeypatch.setattr(flow, "matte", matte)
    prompt = {"1": N("EmptyImage", width=32, height=24, batch_size=2, color=0x406080),
              "2": N("BC_BiRefNetRemoveBackground", image=["1", 0], model="BiRefNet-general"),
              "3": N("PreviewAny", source=["2", 0]), "4": N("PreviewAny", source=["2", 1]),
              "5": N("PreviewAny", source=["2", 2])}
    return prompt, frames


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex)
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def outputs(ex):
    return [value[0] for value in ex.caches.outputs.get_local("2").outputs]


def changed(prompt, **inputs):
    out = copy.deepcopy(prompt)
    out["2"]["inputs"].update(inputs)
    return out


@pytest.mark.parametrize("change", [{"sensitivity": 0.6}, {"mask_blur": 2}, {"mask_offset": -1}, {"invert_output": True},
                                    {"refine_foreground": True}, {"background": "Color"},
                                    {"background": "Color", "background_color": "#80ff00"}])
def test_a_matte_option_reuses_the_mattes(comfy_runtime, world, caplog, change):
    caplog.set_level("INFO")
    prompt, frames = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    assert len(frames) == 2
    ex = run(comfy_runtime, ex, changed(prompt, **change))
    assert len(frames) == 2 and REUSED in caplog.text
    reused = outputs(ex)
    fresh = outputs(run(comfy_runtime, None, changed(prompt, **change)))
    assert len(frames) == 4
    assert len(reused) == len(fresh) == 3 and all(torch.equal(a, b) for a, b in zip(reused, fresh))


def test_the_model_mattes_again(comfy_runtime, world, bcnodes):
    prompt, frames = world
    names = bcnodes["models.common.registry"].names(bcnodes["models.common.registry"].MATTING)
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    run(comfy_runtime, ex, changed(prompt, model=next(name for name in names if name != "BiRefNet-general")))
    assert len(frames) == 4
