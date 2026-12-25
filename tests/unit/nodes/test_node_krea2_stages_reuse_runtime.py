"""The Krea stage samplers' stage 1 reuse (nodes/krea2_stages.py, pipelines/krea2_stages.py Reuse) through ComfyUI's
executor, in this process (the comfy_runtime fixture), a tiny Wan 2.1 standing in for Krea 2, one executor across the runs
so an unchanged upstream output reaches the node as the same object; fresh_high_res (final_width 320 on a 256 x 192
latent), so upscale_method is used:

- a later stage's widget, the final size (while it still resizes), upscale_method or stage 2's conditioning re-runs the
  node and reuses stage 1 (no sampler run from the top of the schedule); the latent is a fresh run's;
- the seed, a stage 1 widget, handoff_percent and the final size set back to the latent's (stage 1 then keeps its
  leftover noise) run stage 1 again.
"""

import copy

import pytest

from _prompt import N

UNET = "tiny_krea_stages_reuse_wan.safetensors"


@pytest.fixture
def world(comfy_runtime, tiny_wan, bcnodes, monkeypatch):
    """(the prompt of a sampler class, the first sigma of every sampler run, in order)."""
    sampling = bcnodes["libs.sampling"]
    real = sampling.ksampler
    starts = []

    def ksampler(*a, **kw):
        starts.append(float(kw["sigmas"][0]))
        return real(*a, **kw)

    monkeypatch.setattr(sampling, "ksampler", ksampler)
    tiny_wan(UNET)

    def prompt(class_type):
        graph = {"1": N("UNETLoader", unet_name=UNET, weight_dtype="default"),
                 "2": N("BC_Krea2Shift", model=["1", 0], mode="auto", mu=1.15),
                 "4": N("BCTest_WanCond"),
                 "5": N("EmptyHunyuanLatentVideo", width=256, height=192, length=1, batch_size=1),
                 "6": N(class_type, stage1_model=["2", 0], stage2_model=["2", 0], positive=["4", 0], negative=["4", 0],
                        latent_image=["5", 0], seed=0, handoff_percent=25.0, stage1_steps=8, stage1_cfg=4.0,
                        stage1_sampler_name="euler", stage1_scheduler="simple", stage2_steps=8, stage2_cfg=1.0,
                        stage2_sampler_name="euler", stage2_scheduler="simple", final_width=320, final_height=0,
                        upscale_method="bislerp"),
                 "7": N("BCTest_KeepLatent", samples=["6", 0])}
        if class_type == "BC_KreaThreeStageSampler":
            graph["6"]["inputs"]["stage3_handoff_percent"] = 75.0
        return graph

    return prompt, starts


def stage1_runs(starts):
    return sum(start > 0.999 for start in starts)


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex)
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def changed(prompt, **inputs):
    out = copy.deepcopy(prompt)
    out["6"]["inputs"].update(inputs)
    if "stage2_positive_optional" in inputs:
        out["8"] = N("ConditioningZeroOut", conditioning=["4", 0])
    return out


SAMPLERS = ["BC_KreaTwoStageSampler", "BC_KreaThreeStageSampler"]
LATER = [{"stage2_steps": 6}, {"stage2_cfg": 1.5}, {"stage2_scheduler": "beta"}, {"final_width": 384},
         {"upscale_method": "bilinear"}, {"stage2_positive_optional": ["8", 0]}]


@pytest.mark.parametrize("class_type, change", [(c, change) for c in SAMPLERS for change in LATER]
                         + [("BC_KreaThreeStageSampler", {"stage3_handoff_percent": 60.0})])
def test_a_later_widget_reuses_stage_1(comfy_runtime, world, caplog, class_type, change):
    import torch

    caplog.set_level("INFO")
    make, starts = world
    prompt = make(class_type)
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    assert stage1_runs(starts) == 1
    ex = run(comfy_runtime, ex, changed(prompt, **change))
    assert stage1_runs(starts) == 1
    assert "stage 1 reused (inputs unchanged)" in caplog.text
    reused = ex.caches.outputs.get_local("6").outputs[0][0]["samples"]
    fresh = run(comfy_runtime, None, changed(prompt, **change)).caches.outputs.get_local("6").outputs[0][0]["samples"]
    assert stage1_runs(starts) == 2
    assert torch.equal(reused, fresh)


@pytest.mark.parametrize("class_type", SAMPLERS)
@pytest.mark.parametrize("change", [{"seed": 1}, {"stage1_steps": 6}, {"stage1_cfg": 3.0}, {"stage1_scheduler": "beta"},
                                    {"handoff_percent": 40.0}, {"final_width": 0}])
def test_a_stage_1_input_runs_it_again(comfy_runtime, world, class_type, change):
    make, starts = world
    prompt = make(class_type)
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    run(comfy_runtime, ex, changed(prompt, **change))
    assert stage1_runs(starts) == 2
