"""Dual Sampler's first-pass reuse (nodes/dual_sampler.py) through ComfyUI's executor, in this process (the comfy_runtime
fixture), on a tiny Z-Image and the stand-in VAE given to the prompts by test-only nodes, one executor across the runs so
an unchanged upstream output reaches the node as the same object:

- a second-pass widget, an upscale widget, dype or model_2 re-runs the node and reuses the first pass (one sampler run,
  not two) and, at a blend_factor over 0, its decode; the outputs are a fresh run's;
- the seed and a first-pass widget run the first pass again.
"""

import copy

import pytest

from _prompt import N

REUSED = "[BCNodes] Dual Sampler: first pass reused (inputs unchanged)"
DECODE_REUSED = "[BCNodes] Dual Sampler: first pass decode reused (inputs unchanged)"


@pytest.fixture
def prompts(comfy_runtime, tiny_zimage, stand_in_vae, sampling_test_nodes, bcnodes, monkeypatch):
    """(the base prompt, the sampler runs: one entry per core KSampler run, its denoise, the outputs kept)."""
    import torch

    sampling = bcnodes["libs.sampling"]
    runs, kept = [], {}
    real = sampling.ksampler
    monkeypatch.setattr(sampling, "ksampler", lambda *a, **kw: runs.append(a[-1] if len(a) > 9 else 1.0) or real(*a, **kw))
    caption = torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(1))
    base = sampling_test_nodes(monkeypatch, tiny_zimage(), caption, stand_in_vae(frames=False), kept)
    prompt = {**base, "4": N("EmptySD3LatentImage", width=64, height=64, batch_size=1),
              "5": N("BC_DualSampler", model=["1", 0], positive=["2", 0], negative=["2", 0], latent_image=["4", 0],
                     vae=["3", 0], seed=3, steps_1=2, cfg_1=1.0, sampler_1="euler", scheduler_1="simple", steps_2=2,
                     cfg_2=1.0, sampler_2="euler", scheduler_2="simple", denoise_2=0.45, upscale_method="bislerp",
                     scale_by=1.5, blend_factor=0.5, pixel_upscale_method="lanczos", second_seed="increment",
                     dype="disable"),
              "k1": N("BCTest_DKeep", tag="first", image=["5", 0]), "k2": N("BCTest_DKeep", tag="second", image=["5", 1]),
              "k3": N("BCTest_DKeep", tag="latent", latent=["5", 2])}
    return prompt, runs, kept


def run(runtime, ex, prompt, kept):
    kept.clear()
    ex, valid = runtime.run(copy.deepcopy(prompt), ex)
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex, dict(kept)


def changed(prompt, **inputs):
    out = copy.deepcopy(prompt)
    out["5"]["inputs"].update(inputs)
    return out


@pytest.mark.parametrize("change", [{"steps_2": 3}, {"cfg_2": 1.5}, {"sampler_2": "heun"}, {"denoise_2": 0.6},
                                    {"second_seed": "fixed"}, {"upscale_method": "bilinear"}, {"scale_by": 2.0},
                                    {"blend_factor": 0.25}, {"pixel_upscale_method": "bicubic"}, {"dype": "auto"},
                                    {"model_2": ["1", 0]}])
def test_a_later_widget_reuses_the_first_pass_and_its_decode(comfy_runtime, prompts, caplog, change):
    import torch

    caplog.set_level("INFO")
    prompt, runs, kept = prompts
    ex, _ = run(comfy_runtime, comfy_runtime.executor(), prompt, kept)
    assert runs == [1.0, 0.45]
    ex, reused = run(comfy_runtime, ex, changed(prompt, **change), kept)
    assert len(runs) == 3 and runs[2] != 1.0
    assert REUSED in caplog.text and DECODE_REUSED in caplog.text
    _, fresh = run(comfy_runtime, None, changed(prompt, **change), kept)
    assert len(runs) == 5
    assert set(reused) == set(fresh) == {"first", "second", "latent"}
    assert all(torch.equal(reused[k], fresh[k]) for k in fresh)


@pytest.mark.parametrize("change", [{"seed": 4}, {"steps_1": 3}, {"cfg_1": 1.5}, {"sampler_1": "heun"},
                                    {"scheduler_1": "beta"}])
def test_the_seed_and_a_first_pass_widget_run_it_again(comfy_runtime, prompts, change):
    prompt, runs, kept = prompts
    ex, _ = run(comfy_runtime, comfy_runtime.executor(), prompt, kept)
    run(comfy_runtime, ex, changed(prompt, **change), kept)
    assert runs.count(1.0) == 2
