"""Krea 2 Shift and the Krea 2 Two-Stage Sampler (nodes/krea2_stages.py) through ComfyUI's validate_prompt +
PromptExecutor, in this process (the comfy_runtime fixture), a tiny Wan 2.1 (a Wan 2.1 latent, as Krea 2's) standing in
for Krea 2. One model with Krea 2 Shift auto in both stages: stage 1 at cfg 4 (Raw's mu for the 512x384 latent), stage
2 at cfg 1 (Turbo's 1.15), simple, 8 steps each, handoff 25%. Each run's schedule is the official one for its mu (the
scheduler's grid shifted), model_sampling has the run's mu during it and 0 after; carry_leftover (no resize): stage 2's
schedule starts at the sigma stage 1 ended at, and its model calls are at stage 2's own planned steps; fresh_high_res
(final 640 px wide): stage 1 ends at 0, stage 2 on the 80x60 latent starts at the handoff sigma. One console line per
sampler and per run. With a tiny Wan 2.1 VAE linked (no stamp: both images wanted), carry_leftover: one more stage 1
model call, at the handoff sigma (a run from it to 0), whose denoised output decoded is stage1_image; final_image is
core's VAE decode of the output latent."""

import math
import os
from dataclasses import dataclass

import pytest

import _tiny_krea2
from _prompt import N

VAE_NAME = "tiny_krea_stages_vae.safetensors"


@dataclass
class Run:
    ok: bool
    latents: list
    calls: list  # (sigma the model got, the run's schedule, model_sampling's shift, input, denoised) per model call
    lines: list  # the console lines naming Krea
    images: dict
    models: list  # the models the recording node got


@pytest.fixture(scope="module")
def runs(comfy_runtime, tiny_wan, log_lines):
    """The three runs: carry_leftover, fresh_high_res at 640 px wide, carry_leftover with the VAE linked."""
    import folder_paths
    import nodes

    kept = tiny_wan("tiny_krea_stages_wan.safetensors")
    folder = folder_paths.get_folder_paths("vae")[0]
    os.makedirs(folder, exist_ok=True)
    _tiny_krea2.write_wan_vae(os.path.join(folder, VAE_NAME), 6)
    seen, models, images = [], [], {}

    class KeepImage:
        """A test-only output node: keeps the image it gets under `key`."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        CATEGORY = "testing"
        OUTPUT_NODE = True

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"value": ("IMAGE",), "key": ("STRING", {"default": ""})}}

        def keep(self, value, key):
            images[key] = value
            return {}

    class RecordRun:
        """A test-only node: records each model call's sigma, the run's schedule and model_sampling's shift."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            def record(apply_model, args):
                out = apply_model(args["input"], args["timestep"], **args["c"])
                seen.append((float(args["timestep"].max()), args["c"]["transformer_options"]["sample_sigmas"].tolist(),
                             apply_model.__self__.model_sampling.shift, args["input"].clone(), out.clone()))
                return out

            models.append(model)
            patched = model.clone()
            patched.set_model_unet_function_wrapper(record)
            return (patched,)

    def prompt(final_width, vae):
        graph = {
            "1": N("UNETLoader", unet_name="tiny_krea_stages_wan.safetensors", weight_dtype="default"),
            "2": N("BC_Krea2Shift", model=["1", 0], mode="auto", mu=1.15),
            "3": N("BCTest_KreaRecordRun", model=["2", 0]),
            "4": N("BCTest_WanCond"),
            "5": N("EmptyHunyuanLatentVideo", width=512, height=384, length=1, batch_size=1),
            "6": N("BC_KreaTwoStageSampler", stage1_model=["3", 0], stage2_model=["3", 0], positive=["4", 0],
                   negative=["4", 0], latent_image=["5", 0], seed=0, handoff_percent=25.0, stage1_steps=8,
                   stage1_cfg=4.0, stage1_sampler_name="euler", stage1_scheduler="simple", stage2_steps=8,
                   stage2_cfg=1.0, stage2_sampler_name="euler", stage2_scheduler="simple", final_width=final_width,
                   final_height=0, upscale_method="bislerp"),
            "7": N("BCTest_KeepLatent", samples=["6", 0]),
        }
        if vae:
            graph["8"] = N("VAELoader", vae_name=VAE_NAME)
            graph["6"]["inputs"]["vae"] = ["8", 0]
            graph["9"] = N("BCTest_KreaKeepImage", value=["6", 1], key="stage1")
            graph["10"] = N("BCTest_KreaKeepImage", value=["6", 2], key="final")
        return graph

    def sample(final_width, vae=False):
        kept.clear()
        seen.clear()
        models.clear()
        images.clear()
        with log_lines() as lines:
            executor, valid = comfy_runtime.run(prompt(final_width, vae))
        return Run(valid[0] and executor.success, list(kept), list(seen), [line for line in lines if "Krea" in line],
                   dict(images), list(models))

    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_KreaKeepImage", KeepImage)
        mp.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_KreaRecordRun", RecordRun)
        yield {"carry": sample(0), "fresh": sample(640), "images": sample(0, vae=True)}


@pytest.fixture(scope="module")
def plan():
    """The official schedules: Raw's mu for 512x384 (768 tokens), Turbo's 1.15, the handoff and stage 2's planned
    run from it."""
    import torch
    from comfy.model_sampling import time_snr_shift

    raw = 0.5 + 0.65 * (24 * 32 - 256) / (6400 - 256)
    grid = torch.linspace(1, 0, 9)
    plan_1 = time_snr_shift(math.exp(raw), grid).tolist()
    plan_2 = time_snr_shift(math.exp(1.15), grid).tolist()
    # stage 1 to round(8 x 25%) = step 2; stage 2 from its step nearest that sigma
    boundary = plan_1[2]
    start = min((i for i in range(1, 8) if plan_2[i - 1] > boundary), key=lambda i: abs(plan_2[i] - boundary))
    return {"raw": raw, "plan_1": plan_1, "boundary": boundary, "want_2": [boundary] + plan_2[start + 1:]}


def close(a, b):
    return len(a) == len(b) and all(abs(x - y) <= 1e-5 for x, y in zip(a, b))


def stages(run, raw):
    """(stage 1's calls, stage 2's calls) of a run, told by model_sampling's shift."""
    return ([c for c in run.calls if math.isclose(c[2], raw, rel_tol=1e-9)],
            [c for c in run.calls if math.isclose(c[2], 1.15, rel_tol=1e-9)])


def test_carry_leftover_runs_stage_1_at_raws_mu_and_stage_2_at_turbos(runs, plan):
    run = runs["carry"]
    first, second = stages(run, plan["raw"])
    assert run.ok and len(run.latents) == 1 and len(first) == 2 and len(first) + len(second) == len(run.calls), \
        [(round(c[0], 5), c[2]) for c in run.calls]


def test_stage_1_runs_the_official_raw_schedule_to_the_handoff(runs, plan):
    first, _ = stages(runs["carry"], plan["raw"])
    assert first and close(first[0][1], plan["plan_1"][:3]) and close([c[0] for c in first], plan["plan_1"][:2]), \
        (first and first[0][1], plan["plan_1"][:3])


def test_carry_leftover_stage_2_starts_where_stage_1_ended_then_turbos_own_steps(runs, plan):
    first, second = stages(runs["carry"], plan["raw"])
    want_2 = plan["want_2"]
    assert first and second and close(second[0][1], want_2) and abs(second[0][1][0] - first[0][1][-1]) <= 1e-6 \
        and close([c[0] for c in second], want_2[:-1]), (second and second[0][1], want_2)


def test_krea2_shift_puts_model_sampling_back_at_mu_0_after_the_runs(runs):
    models = runs["images"].models
    assert len(models) == 1 and models[0].get_model_object("model_sampling").shift == 0.0, \
        [m.get_model_object("model_sampling").shift for m in models]


def test_one_sampler_line_and_one_krea2_shift_line_per_run(runs):
    lines = runs["carry"].lines
    assert sum("Krea 2 Two-Stage Sampler: stage1_end=2" in line and "carry_leftover" in line for line in lines) == 1 \
        and sum("Krea 2 Shift: auto -> raw (cfg 4)" in line for line in lines) == 1 \
        and sum("Krea 2 Shift: auto -> turbo (cfg 1)" in line for line in lines) == 1, lines


def test_fresh_high_res_ends_stage_1_at_0_and_starts_stage_2_at_the_handoff(runs, plan):
    run = runs["fresh"]
    first, second = stages(run, plan["raw"])
    assert run.ok and len(run.latents) == 1 and tuple(run.latents[0].shape[-2:]) == (60, 80) and first \
        and first[0][1][-1] == 0.0 and close(first[0][1][:-1], plan["plan_1"][:2]) and second \
        and close(second[0][1], plan["want_2"]) and any("fresh_high_res" in line for line in run.lines), \
        (first and first[0][1], second and second[0][1], run.latents and run.latents[0].shape, run.lines)


def test_with_a_vae_stage_1_gets_one_more_call_at_the_handoff_sigma(runs, plan):
    run = runs["images"]
    first, second = stages(run, plan["raw"])
    x0_calls = first[2:]
    assert run.ok and len(first) == 3 and len(x0_calls) == 1 and abs(x0_calls[0][0] - plan["boundary"]) <= 1e-5 \
        and close(x0_calls[0][1], [plan["boundary"], 0.0]) and second and close(second[0][1], plan["want_2"]), \
        [(round(c[0], 5), c[1], c[2]) for c in run.calls]


@pytest.fixture(scope="module")
def decoded(comfy_runtime):
    """Core's VAE decode of a latent with the tiny Wan 2.1 VAE of the runs."""
    import comfy.sd
    import comfy.utils
    import folder_paths
    import torch

    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("vae", VAE_NAME)))

    def decode(latent):
        with torch.no_grad():  # the executor's outputs are inference tensors; under --cpu the weights track grad
            pixels = vae.decode(latent)
        return pixels.reshape(-1, *pixels.shape[-3:])

    return decode


def test_stage1_image_is_the_decode_of_stage_1s_denoised_output_at_the_handoff(runs, plan, decoded):
    import torch

    run = runs["images"]
    first, _ = stages(run, plan["raw"])
    x0_calls = first[2:]
    stage1 = run.images.get("stage1")
    by_hand = decoded(run.models[0].model.process_latent_out(x0_calls[0][4][:1])) if x0_calls and run.models else None
    assert stage1 is not None and by_hand is not None and tuple(stage1.shape) == (1, 384, 512, 3) \
        and torch.allclose(stage1, by_hand, atol=1e-4), \
        None if stage1 is None or by_hand is None else (tuple(stage1.shape), float((stage1 - by_hand).abs().max()))


def test_final_image_is_cores_vae_decode_of_the_output_latent(runs, decoded):
    import torch

    run = runs["images"]
    final = run.images.get("final")
    assert final is not None and len(run.latents) == 1 and torch.equal(final, decoded(run.latents[0])), \
        None if final is None else tuple(final.shape)
