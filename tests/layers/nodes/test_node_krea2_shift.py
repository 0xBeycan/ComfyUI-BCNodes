"""Krea 2 Shift (nodes/krea2_shift.py, models/krea2/shift.py): the output is a clone whose model_sampling is core's
ModelSamplingFlux + CONST on the model config at mu 0 (the model's noise_scale kept when it has one), with one
OUTER_SAMPLE wrapper; the input model is never changed, a second node replaces the first one's wrapper, the model's
other wrappers stay. The wrapper rewrites each run's sigmas to time_snr_shift(e^mu, sigmas), which is core's
flux_time_shift(mu, 1, t): raw equals the official timesteps() of krea-ai/krea-2 (sampling.py) for the latent's
size, turbo is mu 1.15 at every size, manual the input, auto turbo below cfg 2.0 and raw at it and above (a guider
without a cfg: turbo, named in the log). model_sampling is at the run's mu for the run and back at 0 after it, also
when the run fails; a model_sampling another node put after it stops the run.

The patcher is a stand-in with ModelPatcher's clone semantics for wrappers and object patches; comfy.patcher_extension
and comfy.model_sampling are stubs (time_snr_shift is core's formula).
"""

import logging
import math
import sys
import types

import pytest
import torch

KEY = "bcnodes_krea2_shift"
OUTER = "outer_sample"


class FluxSampling:
    """Stands in for core's ModelSamplingFlux: set_parameters(shift, timesteps), no multiplier; records the shifts."""

    def __init__(self, model_config=None):
        self.model_config = model_config
        self.calls = []
        self.shift = None

    def set_parameters(self, shift=1.15, timesteps=10000):
        self.calls.append(shift)
        self.shift = shift


class CONST:
    pass


def time_snr_shift(alpha, t):
    if alpha == 1.0:
        return t
    return alpha * t / (1 + (alpha - 1) * t)


def flux_time_shift(mu, sigma, t):
    """core's comfy.model_sampling.flux_time_shift."""
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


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


class Patcher:
    def __init__(self, own=None):
        own = {"shift": 1.15} if own is None else own
        self.model = types.SimpleNamespace(model_config="config", model_sampling=types.SimpleNamespace(**own))
        self.object_patches = {}
        self.wrappers = {}

    def clone(self):
        n = Patcher()
        n.model = self.model
        n.object_patches = dict(self.object_patches)
        n.wrappers = {k: {k1: list(w) for k1, w in v.items()} for k, v in self.wrappers.items()}
        return n

    def get_model_object(self, name):
        return self.object_patches.get(name, getattr(self.model, name))

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)

    def remove_wrappers_with_key(self, wrapper_type, key):
        self.wrappers.get(wrapper_type, {}).pop(key, None)


class Guider:
    """CFGGuider as the OUTER_SAMPLE executor's class_obj: its model_patcher and cfg."""

    def __init__(self, patcher, cfg):
        self.model_patcher = patcher
        self.cfg = cfg


class BasicGuider:
    def __init__(self, patcher):
        self.model_patcher = patcher


class Executor:
    """The OUTER_SAMPLE executor: records each call and the model_sampling shift it ran with."""

    def __init__(self, guider, fail=False):
        self.class_obj = guider
        self.fail = fail
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs, self.class_obj.model_patcher.get_model_object("model_sampling").shift))
        if self.fail:
            raise RuntimeError("the sampler failed")
        return "out"


@pytest.fixture
def comfy_api(monkeypatch, comfy_stubs):
    extension = types.ModuleType("comfy.patcher_extension")
    extension.WrappersMP = types.SimpleNamespace(OUTER_SAMPLE=OUTER)
    sampling = types.ModuleType("comfy.model_sampling")
    sampling.ModelSamplingFlux = FluxSampling
    sampling.CONST = CONST
    sampling.time_snr_shift = time_snr_shift
    monkeypatch.setitem(sys.modules, "comfy.patcher_extension", extension)
    monkeypatch.setitem(sys.modules, "comfy.model_sampling", sampling)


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
    """-> (the executor, the sigmas it got). The args as CFGGuider.sample hands them to OUTER_SAMPLE."""
    ex = Executor(guider or Guider(out, cfg), fail)
    noise, latent_image = torch.randn(latent, generator=torch.Generator().manual_seed(0)), torch.zeros(latent)
    wrapper(out)(ex, noise, latent_image, "sampler", sigmas, None, None, False, 7, latent_shapes=[latent])
    args, kwargs, _ = ex.calls[0]
    assert args[0] is noise and args[1] is latent_image and args[2:3] + args[4:] == ("sampler", None, None, False, 7)
    assert kwargs == {"latent_shapes": [latent]}
    return ex, args[3]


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


@pytest.mark.parametrize("own, kept", [({"shift": 1.15}, None), ({"shift": 1.15, "noise_scale": 0.5}, 0.5)])
def test_the_clone_holds_flux_sampling_at_mu_0(node, comfy_api, own, kept):
    model = Patcher(own)
    out = node.patch(model, "raw", 1.15)[0]
    assert out is not model and model.object_patches == {} and model.wrappers == {}
    assert vars(model.model.model_sampling) == own
    sampling = out.object_patches["model_sampling"]
    assert type(sampling).__bases__ == (FluxSampling, CONST) and sampling.model_config == "config"
    assert sampling.calls == [0.0] and getattr(sampling, "noise_scale", None) == kept
    w = wrapper(out)
    assert w.sampling is sampling and (w.mode, w.manual) == ("raw", 1.15)


def test_a_second_node_replaces_the_first_and_keeps_other_wrappers(node, comfy_api):
    model = Patcher()
    model.add_wrapper_with_key(OUTER, "other", "theirs")
    once = node.patch(model, "turbo", 1.15)[0]
    twice = node.patch(once, "manual", 0.7)[0]
    assert twice.wrappers[OUTER]["other"] == ["theirs"]
    assert (wrapper(twice).mode, wrapper(twice).manual) == ("manual", 0.7)
    assert wrapper(twice).sampling is twice.object_patches["model_sampling"]


@pytest.mark.parametrize("width, height", [(256, 256), (1024, 1024), (1280, 1280), (2048, 2048), (832, 1216)])
@pytest.mark.parametrize("steps", [28, 52])
def test_raw_is_the_official_schedule(node, comfy_api, width, height, steps):
    out = node.patch(Patcher(), "raw", 1.15)[0]
    _, got = sample(out, grid(steps), latent=(1, 16, 1, height // 8, width // 8))
    want = official_timesteps((height // 16) * (width // 16), steps, X1, X2)
    assert torch.allclose(got, torch.tensor(want), atol=1e-6)


@pytest.mark.parametrize("latent", [(1, 16, 1, 32, 32), (1, 16, 128, 128), (2, 16, 1, 256, 192)])
def test_turbo_is_mu_1_15_at_every_size(node, comfy_api, latent):
    out = node.patch(Patcher(), "turbo", 0.3)[0]
    _, got = sample(out, grid(8), latent=latent, cfg=4.0)
    assert torch.allclose(got, torch.tensor(official_timesteps(0, 8, X1, X2, mu=1.15)), atol=1e-6)


def test_manual_takes_the_input(node, comfy_api):
    out = node.patch(Patcher(), "manual", 0.8)[0]
    ex, got = sample(out, grid(10), cfg=4.0)
    assert torch.allclose(got, torch.tensor(official_timesteps(0, 10, X1, X2, mu=0.8)), atol=1e-6)
    assert ex.calls[0][2] == 0.8


@pytest.mark.parametrize("cfg, side", [(1.0, "turbo"), (1.99, "turbo"), (2.0, "raw"), (4.5, "raw")])
def test_auto_switches_at_cfg_2(node, comfy_api, cfg, side, bcnodes):
    out = node.patch(Patcher(), "auto", 0.3)[0]
    ex, _ = sample(out, grid(8), latent=(1, 16, 1, 96, 64), cfg=cfg)
    want = 1.15 if side == "turbo" else bcnodes["models.krea2.shift"].raw_mu(96, 64)
    assert ex.calls[0][2] == want


def test_auto_without_a_cfg_is_turbo_and_says_so(node, comfy_api, caplog):
    out = node.patch(Patcher(), "auto", 0.3)[0]
    with caplog.at_level(logging.INFO):
        ex, _ = sample(out, grid(8), guider=BasicGuider(out))
    assert ex.calls[0][2] == 1.15
    assert "auto -> turbo (the guider BasicGuider has no cfg)" in caplog.text


def test_the_rewrite_is_flux_time_shift(node, comfy_api):
    t = torch.tensor([1.0, 0.97, 0.8, 0.51, 0.3, 0.05, 0.001])
    for mode, mu in (("turbo", 1.15), ("manual", 0.42), ("manual", 2.3)):
        out = node.patch(Patcher(), mode, mu)[0]
        _, got = sample(out, t.clone())
        assert torch.allclose(got, torch.tensor([flux_time_shift(mu, 1.0, float(x)) for x in t]), atol=1e-6), mode


def test_the_run_at_its_mu_then_back_at_0(node, comfy_api, caplog):
    out = node.patch(Patcher(), "auto", 0.3)[0]
    sampling = out.object_patches["model_sampling"]
    with caplog.at_level(logging.INFO):
        ex, _ = sample(out, grid(28), latent=(1, 16, 1, 128, 128), cfg=4.0)
    mu = 0.5 + 0.65 * (4096 - 256) / (6400 - 256)
    assert ex.calls[0][2] == pytest.approx(mu) and sampling.calls == [0.0, pytest.approx(mu), 0.0]
    assert (f"[BCNodes] Krea 2 Shift: auto -> raw (cfg 4), latent 128x128, tokens 4096, mu {mu:.4f}, "
            f"e^mu {math.exp(mu):.4f}") in caplog.text


def test_back_at_0_when_the_run_fails(node, comfy_api):
    out = node.patch(Patcher(), "turbo", 1.15)[0]
    sampling = out.object_patches["model_sampling"]
    with pytest.raises(RuntimeError, match="the sampler failed"):
        sample(out, grid(8), fail=True)
    assert sampling.calls == [0.0, 1.15, 0.0] and sampling.shift == 0.0


def test_a_replaced_model_sampling_stops_the_run(node, comfy_api):
    out = node.patch(Patcher(), "turbo", 1.15)[0]
    out.add_object_patch("model_sampling", FluxSampling())  # ModelSamplingAuraFlow or another shift node after it
    ex = Executor(Guider(out, 1.0))
    with pytest.raises(ValueError, match=r"^\[BCNodes\] Krea 2 Shift: a node after it replaced the model's "
                                         r"model_sampling"):
        wrapper(out)(ex, torch.zeros(1), torch.zeros(1), "sampler", grid(8), None, None, False, 0,
                     latent_shapes=[(1, 16, 1, 8, 8)])
    assert ex.calls == []
