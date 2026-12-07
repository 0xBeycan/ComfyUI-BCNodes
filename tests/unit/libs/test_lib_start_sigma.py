"""Where a refine pass starts (libs/start_sigma.py):

- _interp is numpy.interp;
- cut_schedule: steps + 1 sigmas on the schedule's own curve (numpy.interp of it at evenly spaced step indices from
  where it crosses start to its end), falling, the first start, the last 0, the schedule's dtype; start above the
  schedule's first sigma clamped to it; a schedule that rises or does not end at 0 is an error;
- remaining_fraction: the share of the step index left below start, of the schedule or of a longer one it is the
  tail of;
- StartAt: the run's sigmas replaced by the cut, every other argument handed on; auto steps (steps None) are
  ceil(steps_ref x the remaining share), at least 1; the penultimate-discarding samplers' rule;
- radial_profile: unit white noise has power 1 in every band;
- roundtrip_error_density: about 1 on white noise (the round trip loses every band above the small size's Nyquist),
  lower on a 1/f^2 field, more for 2x than for 1.25x there; a 5-D latent as its 4-D view;
- auto_sigma: r / (1 + r), r = strength x sqrt(lam), clamped.
"""

import math

import numpy
import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def ss(bcnodes):
    return bcnodes["libs.start_sigma"]


def curved(n=64):
    """A falling schedule on a curve, ending at 0: (1 - i / n)^2."""
    return (1 - torch.arange(n + 1, dtype=torch.float64) / n) ** 2


def test_interp_is_numpys(ss):
    xp = torch.tensor([0.0, 1.0, 1.0, 3.0, 4.0], dtype=torch.float64)
    fp = torch.tensor([5.0, 3.0, 3.0, 1.0, 0.0], dtype=torch.float64)
    x = torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.0, 3.5, 4.0, 9.0], dtype=torch.float64)
    assert numpy.allclose(ss._interp(x, xp, fp).numpy(), numpy.interp(x.numpy(), xp.numpy(), fp.numpy()))


def test_cut_schedule_lies_on_the_curve(ss):
    sigmas = curved()
    out = ss.cut_schedule(sigmas, 0.25, 7)
    assert out.shape == (8,) and out.dtype == torch.float64
    assert float(out[0]) == 0.25 and float(out[-1]) == 0.0 and bool((out[1:] < out[:-1]).all())
    # 0.25 is crossed at index 32 of 64: eight points from 32 to 64 on the schedule's piecewise-linear curve
    want = numpy.interp(numpy.linspace(32, 64, 8), numpy.arange(65), sigmas.numpy())
    assert numpy.allclose(out.numpy(), want)


def test_cut_schedule_of_a_line_is_even(ss):
    out = ss.cut_schedule(torch.linspace(1, 0, 101), 0.6, 6)
    assert out.dtype == torch.float32 and torch.allclose(out, torch.linspace(0.6, 0, 7), atol=1e-6)


def test_cut_schedule_clamps_start_to_the_first_sigma(ss):
    sigmas = curved()[4:]  # starts below 1
    assert torch.equal(ss.cut_schedule(sigmas, 0.99, 5), ss.cut_schedule(sigmas, float(sigmas[0]), 5))
    assert float(ss.cut_schedule(sigmas, 0.99, 5)[0]) == float(sigmas[0])


@pytest.mark.parametrize("sigmas", [torch.tensor([1.0, 0.5, 0.6, 0.0]), torch.tensor([1.0, 0.5, 0.1]),
                                    torch.tensor([0.0])])
def test_cut_schedule_needs_a_falling_schedule_ending_at_zero(ss, sigmas):
    with pytest.raises(ValueError, match="must fall and end at sigma 0"):
        ss.cut_schedule(sigmas, 0.4, 4)


def test_remaining_fraction(ss):
    line = torch.linspace(1, 0, 201)
    assert math.isclose(ss.remaining_fraction(line, 0.45), 0.45, abs_tol=1e-6)
    assert math.isclose(ss.remaining_fraction(line, 2.0), 1.0)
    # the tail of a 400-step schedule: the same 90 steps below 0.45, a share of 400
    assert math.isclose(ss.remaining_fraction(line, 0.45, 400), 90 / 400, abs_tol=1e-6)


def test_start_at_cuts_the_runs_sigmas_and_hands_the_rest_on(ss):
    seen = []

    def executor(*args, **kwargs):
        seen.append((args, kwargs))
        return "samples"

    line = torch.linspace(1, 0, 257)
    wrapper = ss.StartAt(0.4, 5, 9, 256, False, "test")
    assert wrapper(executor, "noise", "latent", "sampler", line, "mask", "cb", True, 7, latent_shapes=[(1,)]) == "samples"
    (args, kwargs), = seen
    assert args[:3] == ("noise", "latent", "sampler") and args[4:] == ("mask", "cb", True, 7)
    assert kwargs == {"latent_shapes": [(1,)]}
    assert torch.allclose(args[3], torch.linspace(0.4, 0, 6), atol=1e-6)


@pytest.mark.parametrize("start, steps_ref, total, want", [(0.45, 9, None, 5), (0.4, 9, None, 4), (0.4, 10, None, 4),
                                                           (0.001, 9, None, 1), (0.4, 9, 512, 2), (1.0, 9, None, 9)])
def test_auto_steps(ss, start, steps_ref, total, want):
    seen = []
    ss.StartAt(start, None, steps_ref, total, False, "auto")(lambda *a, **k: seen.append(a[3]), None, None, None,
                                                            torch.linspace(1, 0, 257), None, None, False, 0)
    assert len(seen[0]) == want + 1


def test_the_penultimate_discarding_samplers(ss):
    seen = []
    ss.StartAt(0.5, 4, 9, None, True, "uni_pc")(lambda *a, **k: seen.append(a[3]), None, None, None,
                                                torch.linspace(1, 0, 257), None, None, False, 0)
    # as core's KSampler: one more step, the penultimate sigma dropped
    five = ss.cut_schedule(torch.linspace(1, 0, 257), 0.5, 5)
    assert torch.equal(seen[0], torch.cat([five[:-2], five[-1:]])) and len(seen[0]) == 5


def white(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def falling(n=128, seed=1):
    """A field whose power falls as 1 / f^2, unit variance."""
    f = torch.sqrt(torch.fft.fftfreq(n)[:, None] ** 2 + torch.fft.fftfreq(n)[None, :] ** 2)
    f[0, 0] = 1
    field = torch.fft.ifft2(torch.fft.fft2(white(1, 16, n, n, seed=seed)) / f).real
    return field / field.std()


def bilinear(x, h, w):
    return F.interpolate(x.reshape(-1, 1, *x.shape[-2:]), size=(h, w), mode="bilinear").reshape(*x.shape[:-2], h, w)


def test_white_noise_has_unit_power_in_every_band(ss):
    power = ss.radial_profile(white(2, 16, 128, 96))
    assert len(power) > 30 and bool((power > 0.7).all()) and bool((power < 1.3).all())
    assert math.isclose(float(power.mean()), 1.0, abs_tol=0.03)
    assert torch.allclose(ss.radial_profile(white(2, 16, 128, 96) * 3), power * 9, rtol=0.3)


def test_the_round_trip_error_density(ss):
    noise, field = white(1, 16, 128, 128), falling()
    for scale in ((1.25, 1.25), (2.0, 2.0)):
        assert 0.9 < ss.roundtrip_error_density(noise, scale, bilinear) < 1.15, scale
        assert ss.roundtrip_error_density(field, scale, bilinear) < 0.5, scale
    assert ss.roundtrip_error_density(field, (2.0, 2.0), bilinear) > ss.roundtrip_error_density(field, (1.25, 1.25), bilinear)


def test_the_round_trip_takes_a_5d_latent_and_two_factors(ss):
    seen = []

    def upscale(x, h, w):
        seen.append((tuple(x.shape), h, w))
        return bilinear(x, h, w)

    latent = falling()[:, :, None]  # (1, 16, 1, 128, 128): Qwen-Image's layout
    five = ss.roundtrip_error_density(latent, (2.0, 1.25), upscale)
    assert seen == [((1, 16, 1, 64, 102), 128, 128)]
    assert math.isclose(five, ss.roundtrip_error_density(latent[:, :, 0], (2.0, 1.25), bilinear), rel_tol=1e-5)


def test_auto_sigma(ss):
    assert ss.auto_sigma(1.0, 1.0, 0.0, 1.0) == 0.5
    assert math.isclose(ss.auto_sigma(0.25, 1.0, 0.0, 1.0), 1 / 3)
    assert ss.auto_sigma(0.25, 2.0, 0.0, 1.0) == 0.5
    assert ss.auto_sigma(0.0, 1.0, 0.15, 0.75) == 0.15
    assert ss.auto_sigma(100.0, 1.0, 0.15, 0.75) == 0.75
