"""Qwen Image Shift inside ComfyUI, in this process (comfy_runtime), a tiny Wan 2.1 (a flow model) standing in for
Qwen-Image. fixed, shift_terminal off, against core's own ModelSamplingAuraFlow at the same shift: every scheduler at
1 to 50 steps and KSampler's sigmas (denoise below 1, a sampler that drops the penultimate sigma) are equal tensors,
percent_to_sigma agrees, no wrapper; one KSampler run each through ComfyUI's executor gets the same schedule and a
bit-identical latent, and at shift 3 that schedule is Qwen-Image-Lightning's diffusers schedule. dynamic (the
defaults: the official config) on one patched model in two KSamplers (512x384 at 8 steps, then LatentUpscaleBy 1.25 at
4 steps, denoise 0.5): each run's schedule is diffusers' for its size (pass 2: the tail of its 8-step schedule), the
model is called at it, model_sampling has the run's shift during the run and 1 after, one console line per run. The
references are diffusers' own (tests/_diffusers_sigmas.py). Refine passes, refine_threshold 500 so the 512x384 latent
(768 tokens) is above it: a KSampler at denoise 1 keeps diffusers' schedule, the next one at denoise 0.5 (new noise)
has mu at 500 + 0.17 x (768 - 500) tokens; a KSamplerAdvanced split at step 4 of 8 (add_noise off in the later part)
keeps the latent's own shift in both parts. A test-only node records each model call's sigma, the run's schedule and
the model_sampling's shift."""

import math

import pytest

from _diffusers_sigmas import ATOL, DIFFUSERS
from _prompt import N, node_class

UNET = "tiny_shift_wan.safetensors"


def close(got, expected):
    return len(got) == len(expected) and all(abs(g - e) <= ATOL for g, e in zip(got, expected))


def shift_node(**inputs):
    return N("BC_QwenImageShift", model=["1", 0], shift=3.0, multiplier=1.0, terminal=0.02, base_seq_len=256,
             max_seq_len=8192, base_shift=0.5, max_shift=0.9, **inputs)


def one_pass(shift):
    return {
        "1": N("UNETLoader", unet_name=UNET, weight_dtype="default"),
        "2": shift,
        "3": N("BCTest_RecordRun", model=["2", 0]),
        "4": N("BCTest_WanCond"),
        "5": N("EmptyHunyuanLatentVideo", width=512, height=384, length=1, batch_size=1),
        "6": N("KSampler", model=["3", 0], seed=0, steps=8, cfg=1.0, sampler_name="euler", scheduler="simple",
               positive=["4", 0], negative=["4", 0], latent_image=["5", 0], denoise=1.0),
        "7": N("BCTest_KeepLatent", samples=["6", 0]),
    }


def advanced(latent, add_noise, start, end, leftover):
    return N("KSamplerAdvanced", model=["3", 0], add_noise=add_noise, noise_seed=0, steps=8, cfg=1.0, sampler_name="euler",
             scheduler="simple", positive=["4", 0], negative=["4", 0], latent_image=latent, start_at_step=start,
             end_at_step=end, return_with_leftover_noise=leftover)


@pytest.fixture(scope="module")
def kept(tiny_wan):
    """The tiny Wan saved as UNET; the list BCTest_KeepLatent appends to."""
    return tiny_wan(UNET)


@pytest.fixture(scope="module")
def runs(comfy_runtime, kept, log_lines):
    """-> {name: (the latents kept, [(sigma, schedule, shift)] per model call, the console lines, the models
    BCTest_RecordRun got)} for "fixed" (Qwen Image Shift fixed 3), "aura" (ModelSamplingAuraFlow 3), "dynamic" (two
    passes), "refine" (refine_threshold 500, a second KSampler at denoise 0.5) and "split" (KSamplerAdvanced 0-4, 4-)."""
    import nodes

    seen = []  # (sigma the model got, the run's schedule, model_sampling's shift) per model call
    models = []  # the model each RecordRun got

    class RecordRun:
        """A test-only node: a model_function_wrapper recording each model call's sigma, the run's schedule and the
        shift of the model_sampling the model runs with; keeps the model it got."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            def record(apply_model, args):
                seen.append((float(args["timestep"].max()), args["c"]["transformer_options"]["sample_sigmas"].tolist(),
                             apply_model.__self__.model_sampling.shift))
                return apply_model(args["input"], args["timestep"], **args["c"])

            models.append(model)
            patched = model.clone()
            patched.set_model_unet_function_wrapper(record)
            return (patched,)

    def sample(prompt):
        kept.clear()
        seen.clear()
        models.clear()
        with log_lines() as lines:
            executor, valid = comfy_runtime.run(prompt)
        ran = valid[0] and executor.success
        return (list(kept) if ran else []), list(seen), [line for line in lines if "Qwen Image Shift" in line], list(models)

    two_pass = one_pass(shift_node(mode="dynamic", shift_terminal=True))
    two_pass["8"] = N("LatentUpscaleBy", samples=["6", 0], upscale_method="nearest-exact", scale_by=1.25)
    two_pass["9"] = N("KSampler", model=["3", 0], seed=1, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple",
                      positive=["4", 0], negative=["4", 0], latent_image=["8", 0], denoise=0.5)
    two_pass["10"] = N("BCTest_KeepLatent", samples=["9", 0])

    def refine_shift(shift_terminal):
        return shift_node(mode="dynamic", shift_terminal=shift_terminal, refine_threshold=500, refine_rate=0.17)

    refine = one_pass(refine_shift(True))
    refine["9"] = N("KSampler", model=["3", 0], seed=1, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple",
                    positive=["4", 0], negative=["4", 0], latent_image=["6", 0], denoise=0.5)
    refine["10"] = N("BCTest_KeepLatent", samples=["9", 0])
    split = one_pass(refine_shift(False))
    split["6"] = advanced(["5", 0], "enable", 0, 4, "enable")
    split["9"] = advanced(["6", 0], "disable", 4, 10000, "disable")
    split["10"] = N("BCTest_KeepLatent", samples=["9", 0])
    prompts = {"fixed": one_pass(shift_node(mode="fixed", shift_terminal=False)),
               "aura": one_pass(N("ModelSamplingAuraFlow", model=["1", 0], shift=3.0)),
               "dynamic": two_pass, "refine": refine, "split": split}
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_RecordRun", RecordRun)
        return {name: sample(prompt) for name, prompt in prompts.items()}


def line_mu(tokens):
    return 0.5 + (0.9 - 0.5) * (tokens - 256) / (8192 - 256)


def shifted(shift, t, terminal):
    """The flow shift of the shift-1 grid t (ending in 0), then the stretch to `terminal` (or None)."""
    out = [shift * x / (1 + (shift - 1) * x) for x in t]
    if terminal is None:
        return out
    factor = (1 - out[-2]) / (1 - terminal)
    return [1 - (1 - x) / factor for x in out[:-1]] + [0.0]


T8 = [1 - i / 8 for i in range(8)] + [0.0]
SEQ1, MU1, REF1 = DIFFUSERS["512x384_8_terminal"][3:]
SEQ2, MU2, REF2 = DIFFUSERS["640x480_8_terminal"][3:]
MU_R = line_mu(500 + 0.17 * (SEQ1 - 500))


@pytest.mark.usefixtures("kept")
def test_fixed_shift_terminal_off_is_model_sampling_aura_flow_on_the_sigma_path():
    """Every scheduler at 1 to 50 steps and KSampler's sigmas (two samplers, two denoises) at 3 shifts: equal tensors,
    percent_to_sigma, no wrapper."""
    import comfy.samplers
    import nodes
    import torch
    from comfy.patcher_extension import WrappersMP

    shift_patch = node_class("BC_QwenImageShift")()
    aura_node = node_class("ModelSamplingAuraFlow")()

    def same(a, b):
        return a.shape == b.shape and torch.allclose(a, b, rtol=0, atol=0, equal_nan=True)

    model = nodes.UNETLoader().load_unet(UNET, "default")[0]
    mismatched, counted = [], 0
    for shift in (1.73, 2.3, 3.0):
        ours = shift_patch.patch(model, "fixed", shift, 1.0, False, 0.02, 256, 8192, 0.5, 0.9)[0]
        aura = aura_node.patch_aura(model, shift)[0]
        ms_ours, ms_aura = ours.get_model_object("model_sampling"), aura.get_model_object("model_sampling")
        if ours.get_wrappers(WrappersMP.OUTER_SAMPLE, "bcnodes_qwen_image_shift"):
            mismatched.append((shift, "wrapper"))
        if type(ms_ours).__mro__[1:] != type(ms_aura).__mro__[1:] or ms_ours.noise_scale != ms_aura.noise_scale:
            mismatched.append((shift, "class"))
        for percent in (0.0, 0.2, 0.5, 0.9, 1.0):
            if ms_ours.percent_to_sigma(percent) != ms_aura.percent_to_sigma(percent):
                mismatched.append((shift, "percent", percent))
        for name in comfy.samplers.SCHEDULER_NAMES:
            for steps in (1, 3, 8, 20, 30, 50):
                counted += 1
                # exact; NaN equal to NaN: core's kl_optimal at 1 step divides 0 by 0 on both
                if not same(comfy.samplers.calculate_sigmas(ms_ours, name, steps),
                            comfy.samplers.calculate_sigmas(ms_aura, name, steps)):
                    mismatched.append((shift, name, steps))
            for sampler in ("euler", "dpm_2"):
                for denoise in (1.0, 0.45):
                    counted += 1
                    a = comfy.samplers.KSampler(ours, 20, "cpu", sampler=sampler, scheduler=name, denoise=denoise).sigmas
                    b = comfy.samplers.KSampler(aura, 20, "cpu", sampler=sampler, scheduler=name, denoise=denoise).sigmas
                    if not same(a, b):
                        mismatched.append((shift, name, sampler, denoise))
    assert mismatched == [], f"{counted} schedules over {len(comfy.samplers.SCHEDULER_NAMES)} schedulers: {mismatched[:8]}"


def test_fixed_3_one_ksampler_run_has_model_sampling_aura_flow_schedule_model_calls_and_a_bit_identical_latent(runs):
    """Shift_terminal off."""
    import torch

    ours_latents, ours_calls = runs["fixed"][:2]
    aura_latents, aura_calls = runs["aura"][:2]
    assert len(ours_calls) == 8
    assert ours_calls == aura_calls
    assert len(ours_latents) == 1 and len(aura_latents) == 1
    assert torch.equal(ours_latents[0], aura_latents[0])


def test_fixed_3_is_qwen_image_lightning_diffusers_schedule(runs):
    """Shift_terminal off; simple, 8 steps."""
    calls = runs["fixed"][1]
    schedule = calls[0][1] if calls else []
    lightning = DIFFUSERS["lightning_1328x1328_8"][5]
    assert close(schedule, lightning), (schedule, lightning)


def test_dynamic_two_passes_on_one_model_8_plus_4_model_calls_both_latents_kept(runs):
    latents, calls = runs["dynamic"][:2]
    assert len(calls[:8]) == 8 and len(calls[8:]) == 4, len(calls)
    assert sorted(tuple(x.shape[-2:]) for x in latents) == [(48, 64), (60, 80)]


def test_dynamic_pass_1_has_diffusers_schedule_and_the_model_is_called_at_it(runs):
    """512x384, 768 tokens."""
    first = runs["dynamic"][1][:8]
    assert len(first) == 8
    assert all(close(s, REF1) for _, s, _ in first), (first[0][1], REF1)
    assert all(math.isclose(sigma, REF1[i], abs_tol=ATOL) for i, (sigma, _, _) in enumerate(first))


def test_dynamic_pass_2_has_the_tail_of_diffusers_8_step_schedule(runs):
    """1.25x, 1200 tokens, denoise 0.5."""
    second = runs["dynamic"][1][8:]
    assert len(second) == 4
    assert all(close(s, REF2[-5:]) for _, s, _ in second), (second[0][1], REF2[-5:])
    assert all(math.isclose(sigma, REF2[-5 + i], abs_tol=ATOL) for i, (sigma, _, _) in enumerate(second))


def test_dynamic_model_sampling_has_each_runs_shift_during_it_and_1_after(runs):
    """e^mu during the run."""
    calls, models = runs["dynamic"][1], runs["dynamic"][3]
    assert len(calls) == 12
    assert all(math.isclose(s, math.exp(MU1), rel_tol=1e-12) for _, _, s in calls[:8]), [s for _, _, s in calls]
    assert all(math.isclose(s, math.exp(MU2), rel_tol=1e-12) for _, _, s in calls[8:]), [s for _, _, s in calls]
    assert len(models) == 1
    assert models[0].get_model_object("model_sampling").shift == 1.0


def test_dynamic_one_console_line_per_run_with_its_size_refine_state_tokens_mu_and_shift(runs):
    assert runs["dynamic"][2] == [
        f"[BCNodes] Qwen Image Shift: latent 64x48, refine: no, tokens {SEQ1}, mu {MU1:.4f}, shift {math.exp(MU1):.4f}",
        f"[BCNodes] Qwen Image Shift: latent 80x60, refine: yes, tokens {SEQ2} <= threshold 10816, mu {MU2:.4f}, "
        f"shift {math.exp(MU2):.4f}"]


def test_refine_threshold_500_denoise_1_keeps_diffusers_schedule_and_its_own_shift(runs):
    """768 tokens."""
    first = runs["refine"][1][:8]
    assert len(first) == 8
    assert all(close(s, REF1) and math.isclose(shift, math.exp(MU1), rel_tol=1e-12) for _, s, shift in first), (first[0], REF1)


def test_refine_threshold_500_denoise_05_on_new_noise_is_a_refine_pass_the_model_called_at_its_schedule(runs):
    """mu at 500 + 0.17 x (768 - 500) tokens."""
    second = runs["refine"][1][8:]
    refine_ref = shifted(math.exp(MU_R), T8[-5:], 0.02)
    assert len(second) == 4
    assert all(close(s, refine_ref) and math.isclose(shift, math.exp(MU_R), rel_tol=1e-12) for _, s, shift in second), (
        second[0], refine_ref, math.exp(MU_R))
    assert all(math.isclose(sigma, refine_ref[i], abs_tol=ATOL) for i, (sigma, _, _) in enumerate(second))


def test_refine_pass_console_lines(runs):
    assert runs["refine"][2] == [
        f"[BCNodes] Qwen Image Shift: latent 64x48, refine: no, tokens {SEQ1}, mu {MU1:.4f}, shift {math.exp(MU1):.4f}",
        f"[BCNodes] Qwen Image Shift: latent 64x48, refine: yes, tokens {SEQ1}, threshold 500, rate 0.17, "
        f"mu {MU_R:.4f}, shift {math.exp(MU_R):.4f}"]


def test_ksampler_advanced_split_at_step_4_of_8_no_refine_pass_both_parts_at_the_latents_own_shift_and_schedule(runs):
    """add_noise off in the later part. Both parts give the same console line: the prompt logs it once
    (libs/run_log.py)."""
    calls, lines = runs["split"][1], runs["split"][2]
    own = shifted(math.exp(MU1), T8, None)
    head, tail = calls[:4], calls[4:]
    assert len(head) == 4 and len(tail) == 4
    assert all(close(s, own[:5]) and math.isclose(shift, math.exp(MU1), rel_tol=1e-12) for _, s, shift in head), (head[0], own)
    assert all(close(s, own[4:]) and math.isclose(shift, math.exp(MU1), rel_tol=1e-12) for _, s, shift in tail), (tail[0], own)
    assert lines == [f"[BCNodes] Qwen Image Shift: latent 64x48, refine: no, tokens {SEQ1}, mu {MU1:.4f}, "
                     f"shift {math.exp(MU1):.4f}"]
