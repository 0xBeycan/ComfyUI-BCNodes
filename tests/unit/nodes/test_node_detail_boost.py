"""Detail Boost (nodes/detail_boost.py): the output is always a clone and the input model is never
changed; weight 0 or eta 0 leave the clone unpatched; otherwise the clone carries one PREDICT_NOISE
wrapper beside the wrappers and the model_function_wrapper the model already had; end_step at or under
start_step is an error. The wrapper hands every call on, with the timestep scaled to the lowered sigma
inside the step range (on a flow model the latent scaled to that sigma's image strength too, on another
model the very same latent) and the very same timestep and latent outside it.

The model is core's ModelPatcher around a torch module holding a model_sampling of core's, built as core's model_base
builds it (model_patcher); the wrapper runs in core's WrapperExecutor for core's CFGGuider, as CFGGuider.predict_noise
runs it, ending in a recording function in place of the guider's own prediction (which needs a real diffusion model).
The wrapper chain through ComfyUI's own sampler is in
tests/unit/nodes/test_node_detail_boost_runtime.py.
"""

import pytest
import torch
from comfy.model_sampling import CONST, EPS, ModelSamplingDiscrete, ModelSamplingDiscreteFlow
from comfy.patcher_extension import WrapperExecutor
from comfy.samplers import CFGGuider


def flow():
    """A flow model's model_sampling (ModelSamplingDiscreteFlow + CONST, core's defaults): sigma_max 1."""
    return type("ModelSampling", (ModelSamplingDiscreteFlow, CONST), {})()


def eps():
    """An SD1 model's model_sampling (ModelSamplingDiscrete + EPS, core's default schedule): sigma_max 14.6146."""
    return type("ModelSampling", (ModelSamplingDiscrete, EPS), {})()


@pytest.fixture
def node(bcnodes):
    return bcnodes["detail_boost"].DetailBoost()


@pytest.fixture
def db(bcnodes):
    return bcnodes["libs.detail_boost"]


def run(node, model, weight=1.0, mode="hard", eta=0.5, start_step=3, end_step=10):
    return node.patch(model, weight, mode, eta, start_step, end_step)[0]


def test_widgets_and_defaults(node, db):
    req = node.INPUT_TYPES()["required"]
    assert list(req) == ["model", "weight", "mode", "eta", "start_step", "end_step"]
    assert req["mode"][0] == list(db.MODES) and req["mode"][1]["default"] == "hard"
    assert [req[k][1]["default"] for k in ("weight", "eta", "start_step", "end_step")] == [1.0, 0.5, 3, 10]


def test_off_leaves_the_clone_unpatched(node, model_patcher):
    model = model_patcher()
    for weight, eta in ((0.0, 0.5), (1.0, 0.0)):
        out = run(node, model, weight=weight, eta=eta)
        assert out is not model and out.wrappers == {} and out.model_options == model.model_options


def test_patch_keeps_the_input_and_the_other_patches(node, model_patcher):
    model = model_patcher()
    unet_wrapper = object()
    other = object()
    model.set_model_unet_function_wrapper(unet_wrapper)
    model.add_wrapper_with_key("predict_noise", "another_pack", other)
    out = run(node, model)
    assert model.wrappers == {"predict_noise": {"another_pack": [other]}}
    assert out.wrappers["predict_noise"]["another_pack"] == [other]
    assert len(out.wrappers["predict_noise"]["bcnodes_detail_boost"]) == 1
    assert out.model_options["model_function_wrapper"] is unet_wrapper
    # a second node on the clone chains another wrapper under the same key
    twice = run(node, out)
    assert len(twice.wrappers["predict_noise"]["bcnodes_detail_boost"]) == 2


def test_step_range_error(node, model_patcher):
    with pytest.raises(ValueError, match=r"end_step \(3\) must be greater than start_step \(3\)"):
        run(node, model_patcher(), start_step=3, end_step=3)
    assert run(node, model_patcher(), start_step=3, end_step=-1).wrappers


def test_none_model(node):
    """No MODEL (the node before gave none) stops the node naming the input: its output is used, and None there
    would fail the next node."""
    with pytest.raises(ValueError, match=r"^Detail Boost: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
        run(node, None)


def predict(out, x, timestep, options, seed):
    """The PREDICT_NOISE wrapper of `out` run by core's WrapperExecutor for a CFGGuider of `out` (its inner_model the
    patcher's model, as outer_sample sets it), as CFGGuider.predict_noise runs it -> (what it returned, the calls that
    reached the end of the chain, each (x, timestep, model_options, seed))."""
    guider = CFGGuider(out)
    guider.inner_model = out.model
    calls = []

    def prediction(x, timestep, model_options, seed):
        calls.append((x, timestep, model_options, seed))
        return "out"

    (boost,) = out.wrappers["predict_noise"]["bcnodes_detail_boost"]
    return WrapperExecutor.new_class_executor(prediction, guider, [boost]).execute(x, timestep, options, seed), calls


def test_wrapper_scales_the_timestep_in_range(node, db, model_patcher):
    out = run(node, model_patcher(model_sampling=flow()))
    schedule = torch.tensor([1.0 - i / 20 for i in range(21)])
    options = {"transformer_options": {"sample_sigmas": schedule}}
    x = torch.full((2, 4), 0.25)
    for step in (2, 3, 9, 10):
        timestep = schedule[step] * torch.ones(2)
        result, calls = predict(out, x, timestep, options, 7)
        assert result == "out"
        got_x, got_t, got_options, seed = calls[0]
        assert len(calls) == 1 and got_options is options and seed == 7
        if 3 <= step < 10:
            sigma, prev = schedule[step].item(), schedule[step - 1].item()
            expected = db.lowered_sigma("hard", sigma, prev, 0.5, True, 1.0)
            assert torch.allclose(got_t, torch.full((2,), expected)) and got_t.dtype == timestep.dtype
            # the latent at the told sigma's image strength: (1 - told) / (1 - sigma)
            scale = (1 - expected) / (1 - sigma)
            assert scale > 1 and torch.allclose(got_x, x * scale) and got_x.dtype == x.dtype
        else:
            assert got_t is timestep and got_x is x


def test_wrapper_leaves_another_models_latent(node, db, model_patcher):
    # a model that is not a flow model scales its input from the sigma it is told: the latent goes on as it is
    out = run(node, model_patcher(model_sampling=eps()))
    schedule = torch.tensor([14.6146 * (1 - i / 20) for i in range(21)])
    options = {"transformer_options": {"sample_sigmas": schedule}}
    x = torch.full((2, 4), 0.25)
    timestep = schedule[5] * torch.ones(2)
    _, calls = predict(out, x, timestep, options, 7)
    got_x, got_t, _, _ = calls[0]
    expected = db.lowered_sigma("hard", schedule[5].item(), schedule[4].item(), 0.5, False, float(eps().sigma_max))
    assert got_x is x and torch.allclose(got_t, torch.full((2,), expected))
