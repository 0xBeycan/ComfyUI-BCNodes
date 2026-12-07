"""Qwen Image Shift (nodes/qwen_image_shift.py): the output is a clone whose model_sampling is
ModelSamplingAuraFlow's object (flow, multiplier 1.0, the model's noise_scale), at `shift` in fixed mode and
at 1 in dynamic mode; the input model is never changed. Fixed mode with shift_terminal off carries no
wrapper; otherwise one OUTER_SAMPLE wrapper, a second node replacing the first one's, the model's other
wrappers kept. The wrapper hands the run on with its schedule shifted for the run's latent (dynamic) and
stretched to the terminal sigma, model_sampling at the run's shift for the run only (back at 1 after it,
also when the run fails); it refuses a model_sampling another node put after it, and a terminal stretch on
a run that does not end at 0 or whose only sigma is 1. A refine pass (first sigma below 1, nonzero noise)
above refine_threshold tokens takes mu at threshold + rate x (tokens - threshold); a run from noise, a split
run's later part (zero noise), a refine pass at or below the threshold and fixed mode are unchanged, bit for
bit; the two widgets are optional (an API prompt without them gets their defaults).

The model is core's ModelPatcher around a torch module holding a model config of core's and a model_sampling of core's
with a noise_scale (model_patcher); model_sampling's set_parameters calls are recorded (the model_sampling_calls
fixture). The wrapper runs in core's WrapperExecutor for core's CFGGuider, as CFGGuider.sample runs it, ending in a
recording function in place of the guider's outer_sample (which samples a real diffusion model). The node
through ComfyUI's own sampler and against core's ModelSamplingAuraFlow is in
tests/unit/nodes/test_node_qwen_image_shift_runtime.py.
"""

import logging
import math

import pytest
import torch
from comfy.model_sampling import CONST, ModelSamplingDiscreteFlow, time_snr_shift
from comfy.patcher_extension import WrapperExecutor
from comfy.samplers import CFGGuider
from comfy.supported_models_base import BASE

from _diffusers_sigmas import ATOL, DIFFUSERS, OFFICIAL

pytestmark = pytest.mark.usefixtures("model_sampling_calls")

KEY = "bcnodes_qwen_image_shift"
OUTER = "outer_sample"
CONFIG = BASE({})  # the model's config: core's defaults


@pytest.fixture
def patcher(model_patcher):
    """patcher() -> core's ModelPatcher of a model with CONFIG and a flow model_sampling of core's at noise_scale 0.5,
    built as core's model_base builds it."""
    def make():
        config = BASE({})
        config.sampling_settings = {"noise_scale": 0.5}
        own = type("ModelSampling", (ModelSamplingDiscreteFlow, CONST), {})(config)
        return model_patcher(model_config=CONFIG, model_sampling=own)

    return make


@pytest.fixture
def node(bcnodes):
    return bcnodes["qwen_image_shift"].QwenImageShift()


@pytest.fixture
def fs(bcnodes):
    return bcnodes["libs.flow_shift"]


def run(node, model, mode="dynamic", shift=3.0, multiplier=1.0, shift_terminal=True, terminal=0.02,
        base_seq_len=256, max_seq_len=8192, base_shift=0.5, max_shift=0.9, **refine):
    return node.patch(model, mode, shift, multiplier, shift_terminal, terminal, base_seq_len, max_seq_len,
                      base_shift, max_shift, **refine)[0]


def wrapper(out):
    (w,) = out.wrappers[OUTER][KEY]
    return w


def sample(w, patcher, sigmas, latent=(1, 16, 1, 166, 166), fail=False, add_noise=True):
    """-> (the calls that reached the end of the chain, the sigmas the first got). The OUTER_SAMPLE wrapper `w` run by
    core's WrapperExecutor for a CFGGuider of `patcher`, with the args as CFGGuider.sample hands them on: the noise
    random (KSampler's), or all zeros as core's empty noise (add_noise off). Each call records its args, kwargs and the
    model_sampling shift it ran with."""
    guider, calls = CFGGuider(patcher), []

    def outer_sample(*args, **kwargs):
        calls.append((args, kwargs, guider.model_patcher.get_model_object("model_sampling").shift))
        if fail:
            raise RuntimeError("the sampler failed")
        return "out"

    noise = torch.randn(latent, generator=torch.Generator().manual_seed(0)) if add_noise else torch.zeros(latent)
    latent_image = torch.zeros(latent)
    WrapperExecutor.new_class_executor(outer_sample, guider, [w]).execute(noise, latent_image, "sampler", sigmas, None,
                                                                          None, False, 7, latent_shapes=[latent])
    args, kwargs, _ = calls[0]
    assert args[0] is noise and args[1] is latent_image and args[2:3] + args[4:] == ("sampler", None, None, False, 7)
    assert kwargs == {"latent_shapes": [latent]}
    return calls, args[3]


def grid(steps):
    """The scheduler's sigmas at shift 1 (simple, steps dividing 1000): t from 1 down, then 0."""
    return torch.tensor([1 - i / steps for i in range(steps)] + [0.0])


def test_widgets_and_defaults(node):
    req = node.INPUT_TYPES()["required"]
    assert list(req) == ["model", "mode", "shift", "multiplier", "shift_terminal", "terminal", "base_seq_len",
                         "max_seq_len", "base_shift", "max_shift"]
    assert req["mode"][0] == ["dynamic", "fixed"] and req["mode"][1]["default"] == "dynamic"
    assert [req[k][1]["default"] for k in ("shift", "multiplier", "shift_terminal", "terminal")] == [3.0, 1.0, True, 0.02]
    assert [req[k][1]["default"] for k in ("base_seq_len", "max_seq_len", "base_shift", "max_shift")] == [
        OFFICIAL["base_seq_len"], OFFICIAL["max_seq_len"], OFFICIAL["base_shift"], OFFICIAL["max_shift"]]
    assert OFFICIAL["terminal"] == 0.02
    opt = node.INPUT_TYPES()["optional"]
    assert list(opt) == ["refine_threshold", "refine_rate"]
    assert opt["refine_threshold"][0] == "INT" and opt["refine_rate"][0] == "FLOAT"
    assert [opt["refine_threshold"][1][k] for k in ("default", "min", "max")] == [10816, 0, 1000000]
    assert [opt["refine_rate"][1][k] for k in ("default", "min", "max", "step")] == [0.15, -1.0, 2.0, 0.01]


def test_refine_widgets_missing_take_their_defaults(node, patcher):
    """An API prompt saved before the two widgets: patch gets the ten required inputs only."""
    out = node.patch(patcher(), "dynamic", 3.0, 1.0, True, 0.02, 256, 8192, 0.5, 0.9)[0]
    assert wrapper(out).dynamic == (1.0, 256, 8192, 0.5, 0.9, 10816, 0.15)


def test_none_model(node):
    """No MODEL (the node before gave none) stops the node naming the input: its output is used, and None there
    would fail the next node."""
    with pytest.raises(ValueError, match=r"^Qwen Image Shift: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
        run(node, None)


def test_fixed_is_aura_flows_model_sampling_and_no_wrapper(node, patcher):
    model = patcher()
    out = run(node, model, mode="fixed", shift=3.0, shift_terminal=False)
    assert out is not model and model.object_patches == {} and model.wrappers == {}
    sampling = out.object_patches["model_sampling"]
    assert isinstance(sampling, ModelSamplingDiscreteFlow) and isinstance(sampling, CONST)
    assert sampling.model_config is CONFIG and sampling.calls == [(3.0, 1.0)] and sampling.noise_scale == 0.5
    assert out.wrappers.get(OUTER, {}).get(KEY) is None


def test_fixed_with_terminal_stretches_only(node, fs, patcher):
    out = run(node, patcher(), mode="fixed", shift=2.0, shift_terminal=True, terminal=0.05)
    sampling = out.object_patches["model_sampling"]
    sigmas = torch.tensor([1.0, 0.8, 0.5, 0.25, 0.0])
    calls, got = sample(wrapper(out), out, sigmas)
    assert torch.equal(got, fs.stretch_to_terminal(sigmas, 0.05))
    assert calls[0][2] == 2.0 and sampling.calls == [(2.0, 1.0)]  # model_sampling left alone


def test_dynamic_matches_diffusers_and_restores_the_shift(node, caplog, patcher):
    out = run(node, patcher())
    sampling = out.object_patches["model_sampling"]
    assert sampling.calls == [(1.0, 1.0)]  # outside a run: the scheduler's plain grid
    width, height, steps, seq, mu, expected = DIFFUSERS["1328x1328_8_terminal"]
    with caplog.at_level(logging.INFO):
        calls, got = sample(wrapper(out), out, grid(steps), latent=(1, 16, 1, height // 8, width // 8))
    assert torch.allclose(got, torch.tensor(expected), rtol=0, atol=ATOL), (got - torch.tensor(expected)).abs().max()
    assert math.isclose(calls[0][2], math.exp(mu), rel_tol=1e-12)
    assert sampling.calls == [(1.0, 1.0), (math.exp(mu), 1.0), (1.0, 1.0)] and sampling.shift == 1.0
    assert (f"[BCNodes] Qwen Image Shift: latent 166x166, refine: no, tokens {seq}, mu 0.8343, shift {math.exp(mu):.4f}"
            in caplog.text)


def test_dynamic_without_terminal_and_with_multiplier(node, patcher):
    width, height, steps, _, mu, expected = DIFFUSERS["1328x1328_8_no_terminal"]
    out = run(node, patcher(), shift_terminal=False)
    _, got = sample(wrapper(out), out, grid(steps), latent=(1, 16, 1, height // 8, width // 8))
    assert torch.allclose(got, torch.tensor(expected), rtol=0, atol=ATOL)
    out = run(node, patcher(), shift_terminal=False, multiplier=1.5)
    calls, got = sample(wrapper(out), out, grid(steps), latent=(1, 16, 1, height // 8, width // 8))
    assert math.isclose(calls[0][2], 1.5 * math.exp(mu), rel_tol=1e-12)
    assert torch.allclose(got, time_snr_shift(1.5 * math.exp(mu), grid(steps)))


def test_each_run_gets_its_own_shift(node, patcher):
    """One patched model, two runs: the 1.25x upscaled pass (6400 tokens, below refine_threshold) gets a larger
    shift."""
    out = run(node, patcher())
    w = wrapper(out)
    first, _ = sample(w, out, grid(8), latent=(1, 16, 1, 128, 128))
    second, _ = sample(w, out, grid(8)[-5:], latent=(1, 16, 1, 160, 160))
    assert 2.00 < first[0][2] < 2.01 and 2.24 < second[0][2] < 2.25
    assert out.object_patches["model_sampling"].shift == 1.0


def test_shift_restored_when_the_run_fails(node, patcher):
    out = run(node, patcher())
    with pytest.raises(RuntimeError, match="the sampler failed"):
        sample(wrapper(out), out, grid(8), fail=True)
    assert out.object_patches["model_sampling"].shift == 1.0


def test_other_wrappers_stay_and_a_second_node_replaces_the_first(node, patcher):
    model = patcher()
    other = object()
    model.add_wrapper_with_key(OUTER, "another_pack", other)
    out = run(node, model)
    assert model.wrappers == {OUTER: {"another_pack": [other]}}
    assert out.wrappers[OUTER]["another_pack"] == [other] and len(out.wrappers[OUTER][KEY]) == 1
    again = run(node, out, mode="fixed", shift=3.0, shift_terminal=True)
    assert again.wrappers[OUTER]["another_pack"] == [other] and len(again.wrappers[OUTER][KEY]) == 1
    assert wrapper(again).dynamic is None and wrapper(again).sampling is again.object_patches["model_sampling"]
    plain = run(node, out, mode="fixed", shift=3.0, shift_terminal=False)
    assert KEY not in plain.wrappers[OUTER] and plain.wrappers[OUTER]["another_pack"] == [other]


def test_refuses_a_model_sampling_put_after_it(node, patcher):
    out = run(node, patcher())
    later = out.clone()
    later.add_object_patch("model_sampling", ModelSamplingDiscreteFlow())
    with pytest.raises(ValueError, match="replaced the model's model_sampling"):
        sample(wrapper(later), later, grid(8))
    assert out.object_patches["model_sampling"].calls == [(1.0, 1.0)]


def test_terminal_needs_a_run_ending_at_zero(node, patcher):
    out = run(node, patcher())
    sampling = out.object_patches["model_sampling"]
    # 0.5 at the run's shift (2.3032 for 166 x 166) is 0.6973
    with pytest.raises(ValueError, match="needs a run that ends at sigma 0; this one stops at 0.6973"):
        sample(wrapper(out), out, torch.tensor([1.0, 0.75, 0.5]))
    with pytest.raises(ValueError, match="only sigma is 1"):
        sample(wrapper(out), out, torch.tensor([1.0, 0.0]))
    assert sampling.calls == [(1.0, 1.0)]  # refused before the run: model_sampling untouched
    # off: the same runs go through
    off = run(node, patcher(), shift_terminal=False)
    _, got = sample(wrapper(off), off, torch.tensor([1.0, 0.75, 0.5]))
    assert got.shape == (3,) and got[0].item() == 1.0


def test_seq_len_line_needs_two_points(node, patcher):
    with pytest.raises(ValueError, match=r"max_seq_len \(256\) must differ from base_seq_len \(256\)"):
        run(node, patcher(), max_seq_len=256)
    assert run(node, patcher(), mode="fixed", max_seq_len=256).object_patches["model_sampling"].calls == [(3.0, 1.0)]


TWO_X = (1, 16, 1, 384, 256)          # 2048 x 3072 px (1024 x 1536 upscaled 2x): 24576 tokens
AT_THRESHOLD = (1, 16, 1, 208, 208)   # 1664 x 1664 px (1328 x 1328 upscaled 1.25x): 10816 tokens


def own(fs, sigmas, tokens, multiplier=1.0, terminal=0.02):
    """-> (shift, sigmas) as the node gave them before refine passes: the latent's own shift, then the stretch."""
    shift = math.exp(fs.mu(tokens, 256, 8192, 0.5, 0.9)) * multiplier
    out = time_snr_shift(shift, sigmas)
    return shift, (out if terminal is None else fs.stretch_to_terminal(out, terminal))


def test_from_noise_unchanged_bit_for_bit(node, fs, patcher):
    """A full schedule (denoise 1), with or without noise: the latent's own shift, as before, at every size."""
    for latent in ((1, 16, 1, 128, 128), (1, 16, 1, 166, 166), (1, 16, 1, 192, 128), AT_THRESHOLD, TWO_X,
                   (1, 16, 1, 512, 512), (1, 16, 1, 93, 61)):
        tokens = fs.image_seq_len(*latent[-2:])
        for terminal in (True, False):
            out = run(node, patcher(), shift_terminal=terminal)
            for steps in (8, 50):
                for add_noise in (True, False):
                    calls, got = sample(wrapper(out), out, grid(steps), latent=latent, add_noise=add_noise)
                    shift, expected = own(fs, grid(steps), tokens, terminal=0.02 if terminal else None)
                    assert calls[0][2] == shift and torch.equal(got, expected), (latent, terminal, steps, add_noise)


def test_split_runs_later_part_is_no_refine(node, fs, patcher):
    """KSamplerAdvanced split in two at step 4 of 8: the first part starts at sigma 1, the later one gets no noise
    (add_noise off): both keep the latent's own shift. The later part with add_noise on is a refine pass."""
    out = run(node, patcher(), shift_terminal=False)
    shift, expected = own(fs, grid(8), 24576, terminal=None)
    first, got_first = sample(wrapper(out), out, grid(8)[:5], latent=TWO_X)
    later, got_later = sample(wrapper(out), out, grid(8)[4:], latent=TWO_X, add_noise=False)
    assert first[0][2] == shift and later[0][2] == shift
    assert torch.equal(got_first, expected[:5]) and torch.equal(got_later, expected[4:])
    noised, _ = sample(wrapper(out), out, grid(8)[4:], latent=TWO_X)
    assert round(noised[0][2], 4) == 3.1152


def test_refine_at_or_below_the_threshold_unchanged_bit_for_bit(node, fs, patcher):
    out = run(node, patcher())
    for latent in (AT_THRESHOLD, (1, 16, 1, 240, 160), (1, 16, 1, 160, 160)):
        calls, got = sample(wrapper(out), out, grid(20)[-10:], latent=latent)
        shift, expected = own(fs, grid(20)[-10:], fs.image_seq_len(*latent[-2:]))
        assert calls[0][2] == shift and torch.equal(got, expected)
    assert round(math.exp(fs.mu(10816, 256, 8192, 0.5, 0.9)), 4) == 2.8074


@pytest.mark.parametrize("rate, rounded", [(0.15, 3.1152), (1.0, 5.6170), (0.0, 2.8074), (-1.0, 1.4031)])
def test_refine_above_the_threshold(node, fs, rate, rounded, patcher):
    """2048 x 3072, denoise 0.5: mu = mu(10816) + rate x (mu(24576) - mu(10816)); rate 1 is the latent's own shift
    and rate 0 the threshold's, bit for bit; the stretch on top; model_sampling at that shift for the run only."""
    out = run(node, patcher(), refine_rate=rate)
    sigmas = grid(20)[-11:]
    calls, got = sample(wrapper(out), out, sigmas, latent=TWO_X)
    shift = calls[0][2]
    mu_t, mu_h = (fs.mu(n, 256, 8192, 0.5, 0.9) for n in (10816, 24576))
    assert round(shift, 4) == rounded and math.isclose(math.log(shift), mu_t + rate * (mu_h - mu_t), rel_tol=1e-12)
    assert torch.equal(got, fs.stretch_to_terminal(time_snr_shift(shift, sigmas), 0.02))
    if rate == 1.0:
        own_shift, own_sigmas = own(fs, sigmas, 24576)
        assert shift == own_shift and torch.equal(got, own_sigmas)
    if rate == 0.0:
        assert shift == math.exp(mu_t)
    assert out.object_patches["model_sampling"].calls == [(1.0, 1.0), (shift, 1.0), (1.0, 1.0)]


def test_refine_with_its_widgets_and_the_multiplier(node, fs, patcher):
    out = run(node, patcher(), multiplier=1.5, shift_terminal=False, refine_threshold=4096, refine_rate=0.5)
    calls, got = sample(wrapper(out), out, grid(8)[-5:], latent=TWO_X)
    shift = 1.5 * math.exp(fs.mu(4096 + 0.5 * (24576 - 4096), 256, 8192, 0.5, 0.9))
    assert calls[0][2] == shift and torch.equal(got, time_snr_shift(shift, grid(8)[-5:]))


def test_fixed_mode_has_no_refine(node, fs, patcher):
    for terminal in (True, False):
        out = run(node, patcher(), mode="fixed", shift=3.0, shift_terminal=terminal, refine_rate=0.0)
        sigmas = grid(20)[-11:]
        if terminal:
            calls, got = sample(wrapper(out), out, sigmas, latent=TWO_X)
            assert calls[0][2] == 3.0 and torch.equal(got, fs.stretch_to_terminal(sigmas, 0.02))
        else:
            assert KEY not in out.wrappers.get(OUTER, {})
        assert out.object_patches["model_sampling"].calls == [(3.0, 1.0)]


def test_console_line_names_the_refine_state(node, caplog, patcher):
    out = run(node, patcher())
    with caplog.at_level(logging.INFO):
        sample(wrapper(out), out, grid(8), latent=TWO_X)
        sample(wrapper(out), out, grid(8)[-5:], latent=TWO_X)
        sample(wrapper(out), out, grid(8)[-5:], latent=AT_THRESHOLD)
    assert [r.getMessage() for r in caplog.records] == [
        "[BCNodes] Qwen Image Shift: latent 256x384, refine: no, tokens 24576, mu 1.7258, shift 5.6170",
        "[BCNodes] Qwen Image Shift: latent 256x384, refine: yes, tokens 24576, threshold 10816, rate 0.15, mu 1.1363, "
        "shift 3.1152",
        "[BCNodes] Qwen Image Shift: latent 208x208, refine: yes, tokens 10816 <= threshold 10816, mu 1.0323, "
        "shift 2.8074"]
