"""Krea 2 Shift (nodes/krea2_shift.py, models/krea2/shift.py): the output is a clone whose model_sampling is core's
ModelSamplingFlux + CONST on the model config at mu 0 (the model's noise_scale kept when it has one), with one
OUTER_SAMPLE wrapper; the input model is never changed, a second node replaces the first one's wrapper, the model's
other wrappers stay. The wrapper rewrites each run's sigmas to time_snr_shift(e^mu, sigmas), which is core's
flux_time_shift(mu, 1, t): raw equals the official timesteps() of krea-ai/krea-2 (sampling.py) for the latent's
size, turbo is mu 1.15 at every size, manual the input, auto turbo below cfg 2.0 and raw at it and above (a guider
without a cfg: turbo, named in the log). model_sampling is at the run's mu for the run and back at 0 after it, also
when the run fails; a model_sampling another node put after it stops the run.

The model is core's ModelPatcher around a torch module holding a model config of core's and its model_sampling, core's
(model_patcher), the set_parameters calls recorded (the model_sampling_calls fixture). The wrapper runs in core's
WrapperExecutor for core's CFGGuider at the run's cfg, as CFGGuider.sample runs it, ending in a recording function in
place of the guider's outer_sample (which samples a real diffusion model); a guider without a cfg is another pack's
(OtherPacksGuider), since every guider of core's has one.
"""

import logging
import math

import pytest
import torch
from comfy.model_sampling import CONST, ModelSamplingDiscreteFlow, ModelSamplingFlux, flux_time_shift
from comfy.patcher_extension import WrapperExecutor
from comfy.samplers import CFGGuider
from comfy_execution.utils import CurrentNodeContext
from comfy.supported_models_base import BASE

pytestmark = pytest.mark.usefixtures("model_sampling_calls")

KEY = "bcnodes_krea2_shift"
OUTER = "outer_sample"
CONFIG = BASE({})  # the model's config: core's defaults


def official_timesteps(seq_len, steps, x1, x2, y1=0.5, y2=1.15, sigma=1.0, mu=None):
    """krea-ai/krea-2 sampling.py timesteps(), Apache-2.0, as published."""
    ts = torch.linspace(1, 0, steps + 1)
    if mu is None:
        slope = (y2 - y1) / (x2 - x1)
        mu = slope * seq_len + (y1 - slope * x1)
    ts = math.exp(mu) / (math.exp(mu) + (1.0 / ts - 1.0) ** sigma)
    return ts.tolist()


# the official sample(): x1, x2 from minres 256 and maxres 1280, ae.compression 8, patch 2
X1, X2 = (256 // (8 * 2)) ** 2, (1280 // (8 * 2)) ** 2


def model_sampling(bases=(ModelSamplingFlux, CONST), **settings):
    """A model_sampling built as core's model_base builds it, on a config with these sampling settings: by default
    Krea 2's own (ModelSamplingFlux + CONST, shift 1.15, no noise_scale)."""
    config = BASE({})
    config.sampling_settings = settings
    return type("ModelSampling", bases, {})(config)


@pytest.fixture
def patcher(model_patcher):
    """patcher(own=None) -> core's ModelPatcher of a model with CONFIG and the model_sampling `own` (Krea 2's own by
    default)."""
    return lambda own=None: model_patcher(model_config=CONFIG, model_sampling=own if own is not None else model_sampling())


def guided(guider, fail=False):
    """(core's WrapperExecutor for `guider` ending in a recording outer_sample, the calls that reached it: each its
    args, kwargs and the model_sampling shift it ran with)."""
    calls = []

    def outer_sample(*args, **kwargs):
        calls.append((args, kwargs, guider.model_patcher.get_model_object("model_sampling").shift))
        if fail:
            raise RuntimeError("the sampler failed")
        return "out"

    return WrapperExecutor.new_class_executor(outer_sample, guider, [wrapper(guider.model_patcher)]), calls


def cfg_guider(patcher, cfg):
    guider = CFGGuider(patcher)
    guider.set_cfg(cfg)
    return guider


class OtherPacksGuider:
    """Another pack's guider, which keeps no cfg: every guider of core's is a CFGGuider (cfg 1.0 until set), so none of
    core's can stand for this case."""

    def __init__(self, patcher):
        self.model_patcher = patcher


@pytest.fixture
def node(bcnodes):
    return bcnodes["krea2_shift"].Krea2Shift()


def wrapper(out):
    (w,) = out.wrappers[OUTER][KEY]
    return w


def grid(steps):
    """A scheduler's plain grid at mu 0: t from 1 down to 0 in even steps, as the official linspace."""
    return torch.linspace(1, 0, steps + 1)


def sample(out, sigmas, latent=(1, 16, 1, 128, 128), cfg=1.0, fail=False, guider=None):
    """-> (the calls that reached the end of the chain, the sigmas the first got). The args as CFGGuider.sample hands
    them to OUTER_SAMPLE; the guider a CFGGuider of `out` at `cfg` unless given."""
    ex, calls = guided(guider or cfg_guider(out, cfg), fail)
    noise, latent_image = torch.randn(latent, generator=torch.Generator().manual_seed(0)), torch.zeros(latent)
    ex.execute(noise, latent_image, "sampler", sigmas, None, None, False, 7, latent_shapes=[latent])
    args, kwargs, _ = calls[0]
    assert args[0] is noise and args[1] is latent_image and args[2:3] + args[4:] == ("sampler", None, None, False, 7)
    assert kwargs == {"latent_shapes": [latent]}
    return calls, args[3]


def test_widgets_and_defaults(node):
    types_ = node.INPUT_TYPES()
    req = types_["required"]
    assert list(types_) == ["required"] and list(req) == ["model", "mode", "mu"]
    assert req["mode"][0] == ["auto", "turbo", "raw", "manual"] and req["mode"][1]["default"] == "auto"
    assert req["mu"][0] == "FLOAT" and [req["mu"][1][k] for k in ("default", "min", "max", "step")] == [1.15, 0.0, 5.0, 0.01]
    cls = type(node)
    assert (cls.RETURN_TYPES, cls.CATEGORY) == (("MODEL",), "BCNodes/model")


def test_none_model(node):
    """No MODEL (the node before gave none) stops the node naming the input: its output is used, and None there
    would fail the next node."""
    with pytest.raises(ValueError, match=r"^Krea 2 Shift: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
        node.patch(None, "auto", 1.15)


@pytest.mark.parametrize("own, kept", [(model_sampling(), None),
                                       (model_sampling((ModelSamplingDiscreteFlow, CONST), noise_scale=0.5), 0.5)])
def test_the_clone_holds_flux_sampling_at_mu_0(node, patcher, own, kept):
    shift = own.shift
    model = patcher(own)
    out = node.patch(model, "raw", 1.15)[0]
    assert out is not model and model.object_patches == {} and model.wrappers == {}
    assert model.model.model_sampling is own and own.shift == shift and getattr(own, "noise_scale", None) == kept
    sampling = out.object_patches["model_sampling"]
    assert type(sampling).__bases__ == (ModelSamplingFlux, CONST) and sampling.model_config is CONFIG
    assert sampling.calls == [0.0] and getattr(sampling, "noise_scale", None) == kept
    w = wrapper(out)
    assert w.sampling is sampling and (w.mode, w.manual) == ("raw", 1.15)


def test_a_second_node_replaces_the_first_and_keeps_other_wrappers(node, patcher):
    model = patcher()
    model.add_wrapper_with_key(OUTER, "other", "theirs")
    once = node.patch(model, "turbo", 1.15)[0]
    twice = node.patch(once, "manual", 0.7)[0]
    assert twice.wrappers[OUTER]["other"] == ["theirs"]
    assert (wrapper(twice).mode, wrapper(twice).manual) == ("manual", 0.7)
    assert wrapper(twice).sampling is twice.object_patches["model_sampling"]


@pytest.mark.parametrize("width, height", [(256, 256), (1024, 1024), (1280, 1280), (2048, 2048), (832, 1216)])
@pytest.mark.parametrize("steps", [28, 52])
def test_raw_is_the_official_schedule(node, patcher, width, height, steps):
    out = node.patch(patcher(), "raw", 1.15)[0]
    _, got = sample(out, grid(steps), latent=(1, 16, 1, height // 8, width // 8))
    want = official_timesteps((height // 16) * (width // 16), steps, X1, X2)
    assert torch.allclose(got, torch.tensor(want), atol=1e-6)


@pytest.mark.parametrize("latent", [(1, 16, 1, 32, 32), (1, 16, 128, 128), (2, 16, 1, 256, 192)])
def test_turbo_is_mu_1_15_at_every_size(node, patcher, latent):
    out = node.patch(patcher(), "turbo", 0.3)[0]
    _, got = sample(out, grid(8), latent=latent, cfg=4.0)
    assert torch.allclose(got, torch.tensor(official_timesteps(0, 8, X1, X2, mu=1.15)), atol=1e-6)


def test_manual_takes_the_input(node, patcher):
    out = node.patch(patcher(), "manual", 0.8)[0]
    calls, got = sample(out, grid(10), cfg=4.0)
    assert torch.allclose(got, torch.tensor(official_timesteps(0, 10, X1, X2, mu=0.8)), atol=1e-6)
    assert calls[0][2] == 0.8


@pytest.mark.parametrize("cfg, side", [(1.0, "turbo"), (1.99, "turbo"), (2.0, "raw"), (4.5, "raw")])
def test_auto_switches_at_cfg_2(node, patcher, cfg, side, bcnodes):
    out = node.patch(patcher(), "auto", 0.3)[0]
    calls, _ = sample(out, grid(8), latent=(1, 16, 1, 96, 64), cfg=cfg)
    want = 1.15 if side == "turbo" else bcnodes["models.krea2.shift"].raw_mu(96, 64)
    assert calls[0][2] == want


def test_auto_without_a_cfg_is_turbo_and_says_so(node, patcher, caplog):
    out = node.patch(patcher(), "auto", 0.3)[0]
    with caplog.at_level(logging.INFO):
        calls, _ = sample(out, grid(8), guider=OtherPacksGuider(out))
    assert calls[0][2] == 1.15
    assert "auto -> turbo (the guider OtherPacksGuider has no cfg)" in caplog.text


def test_the_rewrite_is_flux_time_shift(node, patcher):
    t = torch.tensor([1.0, 0.97, 0.8, 0.51, 0.3, 0.05, 0.001])
    for mode, mu in (("turbo", 1.15), ("manual", 0.42), ("manual", 2.3)):
        out = node.patch(patcher(), mode, mu)[0]
        _, got = sample(out, t.clone())
        assert torch.allclose(got, torch.tensor([flux_time_shift(mu, 1.0, float(x)) for x in t]), atol=1e-6), mode


def test_the_run_at_its_mu_then_back_at_0(node, patcher, caplog):
    out = node.patch(patcher(), "auto", 0.3)[0]
    sampling = out.object_patches["model_sampling"]
    with caplog.at_level(logging.INFO):
        calls, _ = sample(out, grid(28), latent=(1, 16, 1, 128, 128), cfg=4.0)
    mu = 0.5 + 0.65 * (4096 - 256) / (6400 - 256)
    assert calls[0][2] == pytest.approx(mu) and sampling.calls == [0.0, pytest.approx(mu), 0.0]
    assert (f"[BCNodes] Krea 2 Shift: auto -> raw (cfg 4), latent 128x128, tokens 4096, mu {mu:.4f}, "
            f"e^mu {math.exp(mu):.4f}") in caplog.text


def test_back_at_0_when_the_run_fails(node, patcher):
    out = node.patch(patcher(), "turbo", 1.15)[0]
    sampling = out.object_patches["model_sampling"]
    with pytest.raises(RuntimeError, match="the sampler failed"):
        sample(out, grid(8), fail=True)
    assert sampling.calls == [0.0, 1.15, 0.0] and sampling.shift == 0.0


def test_a_replaced_model_sampling_stops_the_run(node, patcher):
    out = node.patch(patcher(), "turbo", 1.15)[0]
    out.add_object_patch("model_sampling", ModelSamplingFlux())  # ModelSamplingAuraFlow or another shift node after it
    ex, calls = guided(cfg_guider(out, 1.0))
    with pytest.raises(ValueError, match=r"^\[BCNodes\] Krea 2 Shift: a node after it replaced the model's "
                                         r"model_sampling"):
        ex.execute(torch.zeros(1), torch.zeros(1), "sampler", grid(8), None, None, False, 0, latent_shapes=[(1, 16, 1, 8, 8)])
    assert calls == []


def test_the_line_once_per_prompt(node, patcher, caplog):
    """Runs of one prompt at the same shift (a Detailer's regions, a stage sampler's passes) log the line once
    (libs/run_log.py, on core's executing context); the next prompt logs it again."""
    out = node.patch(patcher(), "turbo", 1.15)[0]
    with caplog.at_level(logging.INFO):
        for prompt in ("a", "a", "b"):
            with CurrentNodeContext(f"krea2-shift-{prompt}", "1"):
                sample(out, grid(8))
    assert sum(m.startswith("[BCNodes] Krea 2 Shift: turbo, latent 128x128") for m in caplog.messages) == 2
