"""Detail Boost through ComfyUI's own sampler, in this process (comfy_runtime): UNETLoader (a tiny Wan 2.1, a flow
model) -> a test-only node putting a model_function_wrapper on the model (it records the sigma each model call gets,
the run's schedule and the latent the model gets) -> Detail Boost -> KSampler (dpmpp_2m_sde, beta, 20 steps, cfg 2,
denoise 0.45). Without the node and with weight 0 the model gets the schedule's sigmas and the latents are
bit-identical; with weight 1 (hard, eta 0.5, steps 3 to 10) the model_function_wrapper still runs, the model gets the
lowered sigma at steps 3 to 9 only, at step 3 (the first boosted call, the latent so far the same as without the node)
the latent scaled by (1 - told) / (1 - sigma), and the latent differs."""

import math

import pytest

from _prompt import N


@pytest.fixture(scope="module")
def boosted(comfy_runtime, tiny_wan):
    """-> {weight (None: no Detail Boost): (the latent or None, [(sigma, schedule)] per model call, [the latent the
    model got] per call)}."""
    import nodes

    kept = tiny_wan("tiny_boost_wan.safetensors")
    seen = []  # (sigma the model got, the run's schedule) per model call
    inputs = []  # the latent the model got, per model call

    class RecordSigma:
        """A test-only node: a model_function_wrapper recording each model call's sigma and schedule."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            def record(apply_model, args):
                seen.append((float(args["timestep"].max()), args["c"]["transformer_options"]["sample_sigmas"].tolist()))
                inputs.append(args["input"].detach().clone())
                return apply_model(args["input"], args["timestep"], **args["c"])

            patched = model.clone()
            patched.set_model_unet_function_wrapper(record)
            return (patched,)

    def prompt(weight):
        boost = {} if weight is None else {
            "3": N("BC_DetailBoost", model=["2", 0], weight=weight, mode="hard", eta=0.5, start_step=3, end_step=10)}
        return {
            "1": N("UNETLoader", unet_name="tiny_boost_wan.safetensors", weight_dtype="default"),
            "2": N("BCTest_RecordSigma", model=["1", 0]),
            **boost,
            "4": N("BCTest_WanCond"),
            "5": N("EmptyHunyuanLatentVideo", width=32, height=32, length=1, batch_size=1),
            "6": N("KSampler", model=["3" if boost else "2", 0], seed=0, steps=20, cfg=2.0, sampler_name="dpmpp_2m_sde",
                   scheduler="beta", positive=["4", 0], negative=["4", 0], latent_image=["5", 0], denoise=0.45),
            "7": N("BCTest_KeepLatent", samples=["6", 0]),
        }

    def sample(weight):
        kept.clear()
        seen.clear()
        inputs.clear()
        executor, valid = comfy_runtime.run(prompt(weight))
        ran = valid[0] and executor.success
        return (kept[0] if ran and kept else None), list(seen), list(inputs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_RecordSigma", RecordSigma)
        return {weight: sample(weight) for weight in (None, 0.0, 1.0)}


@pytest.fixture(scope="module")
def schedule(boosted):
    """The base run's schedule and its model calls per step (cond and uncond in one batch, or one call each)."""
    base_calls = boosted[None][1]
    return (base_calls[0][1] if base_calls else []), len(base_calls) // 20 or 1


@pytest.fixture(scope="module")
def expected(bcnodes, schedule):
    """The sigma the model is told at each step with weight 1."""
    lib = bcnodes["libs.detail_boost"]
    sigmas = schedule[0]
    return [lib.lowered_sigma("hard", s, sigmas[i - 1], 0.5, True, 1.0) if 3 <= i < 10 else s
            for i, s in enumerate(sigmas[:20])]


def test_the_run_is_20_steps_over_a_21_point_schedule_every_call_has_it(boosted, schedule):
    sigmas = schedule[0]
    assert len(sigmas) == 21
    assert len(boosted[None][1]) in (20, 40)
    assert all(s == sigmas for weight in (None, 0.0, 1.0) for _, s in boosted[weight][1])


def test_without_the_node_the_model_gets_the_schedules_sigmas(boosted, schedule):
    sigmas, per_step = schedule
    got = [sigma for sigma, _ in boosted[None][1][::per_step]]
    assert len(got) == 20
    assert all(math.isclose(g, s, rel_tol=1e-6) for g, s in zip(got, sigmas)), got


def test_weight_0_the_same_sigmas_and_a_bit_identical_latent(boosted):
    import torch

    base, base_calls, _ = boosted[None]
    off, off_calls, _ = boosted[0.0]
    assert off_calls == base_calls
    assert off is not None and base is not None
    assert torch.equal(off, base)


def test_weight_1_the_model_function_wrapper_still_runs_the_lowered_sigma_at_steps_3_to_9_only(boosted, schedule, expected):
    sigmas, per_step = schedule
    on_calls = boosted[1.0][1]
    got = [sigma for sigma, _ in on_calls[::per_step]]
    assert len(on_calls) == len(boosted[None][1])
    assert len(got) == 20
    assert all(math.isclose(g, e, rel_tol=1e-5) for g, e in zip(got, expected)), (got, expected)
    assert all(g < s for g, s in zip(got[3:10], sigmas[3:10])), (got, sigmas)


def test_weight_1_at_step_3_the_flow_model_gets_the_latent_scaled(boosted, schedule, expected):
    """By (1 - told) / (1 - sigma); steps 0 to 2 are not boosted: the latent at step 3 is the same as without the
    node."""
    import torch

    sigmas, per_step = schedule
    base_calls, base_inputs = boosted[None][1], boosted[None][2]
    on_inputs = boosted[1.0][2]
    first = 3 * per_step
    scale = (1 - expected[3]) / (1 - sigmas[3])
    assert len(on_inputs) == len(base_inputs) == len(base_calls)
    assert scale > 1
    assert all(torch.equal(a, b) for a, b in zip(on_inputs[:first], base_inputs[:first]))
    assert torch.allclose(on_inputs[first], base_inputs[first] * scale, rtol=1e-5, atol=0), scale


def test_weight_1_the_latent_differs(boosted):
    import torch

    on, base = boosted[1.0][0], boosted[None][0]
    assert on is not None and base is not None
    assert not torch.equal(on, base)
