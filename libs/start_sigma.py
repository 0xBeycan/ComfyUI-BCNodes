"""Where a refine pass starts: a sampler run's schedule cut at a start sigma (cut_schedule, StartAt), and the start
sigma an upscaled latent needs, measured on the latent (radial_profile, roundtrip_error_density, auto_sigma).

The cut: core's denoise is no noise amount. KSampler.set_steps runs int(steps / denoise) steps and keeps the last
steps + 1 sigmas, so the sigma a denoise starts at depends on the scheduler, the shift and the steps. cut_schedule
takes a fine schedule (a sampler run's, after the shift its wrappers apply) and returns `steps` steps on its own
curve, evenly spaced in its step index from where it crosses `start` to its end: the tail core's denoise would give
for the denoise that starts there.

The start sigma: a flow model adds noise as sigma * noise + (1 - sigma) * latent. An upscale's error e in the latent
is scaled by (1 - sigma), the new noise by sigma; in a band where e has lam times the power of unit noise, the noise
covers the error when sigma / (1 - sigma) >= sqrt(lam), so sigma >= r / (1 + r) with r = sqrt(lam) (auto_sigma).
roundtrip_error_density estimates lam on the latent itself: the latent downscaled by the upscale's factor and
upscaled back by the same method, the error's power taken band by band. It assumes the upscale loses as much one
scale up as the round trip loses one scale down.
"""

import logging
import math

import torch
import torch.nn.functional as F


def _interp(x, xp, fp):
    """numpy.interp in torch: the piecewise-linear curve through (xp, fp) at x, xp increasing; x outside xp's range
    takes the end value. A flat step of xp (two equal points) takes its first value."""
    i = torch.searchsorted(xp, x, right=True).clamp(1, len(xp) - 1)
    x0, x1, y0, y1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
    dx = x1 - x0
    t = torch.where(dx > 0, (x - x0) / torch.where(dx > 0, dx, 1), 0).clamp(0, 1)
    return y0 + t * (y1 - y0)


def _crossing(sigmas, start):
    """(the schedule in float64 on the CPU, start clamped to its first sigma, the step index where it crosses start).
    ValueError for a schedule that rises anywhere or does not end at 0."""
    s = sigmas.detach().to("cpu", torch.float64)
    if len(s) < 2 or bool((s[1:] > s[:-1]).any()) or float(s[-1]) != 0.0:
        raise ValueError(f"start sigma: a schedule must fall and end at sigma 0; this one is {s.tolist()}")
    start = min(float(start), float(s[0]))
    index = torch.arange(len(s), dtype=torch.float64)
    x = float(_interp(torch.tensor([start], dtype=torch.float64), s.flip(0), index.flip(0))[0])
    return s, start, x


def cut_schedule(sigmas, start, steps):
    """`steps` + 1 sigmas on the curve of `sigmas` (falling, ending at 0), evenly spaced in its step index from where
    it crosses `start` (clamped to its first sigma) to its end; the first is start, the last 0. sigmas' dtype and
    device."""
    s, start, x = _crossing(sigmas, start)
    n = len(s) - 1
    out = _interp(torch.linspace(x, n, steps + 1, dtype=torch.float64), torch.arange(n + 1, dtype=torch.float64), s)
    out[0], out[-1] = start, 0.0
    return out.to(dtype=sigmas.dtype, device=sigmas.device)


def remaining_fraction(sigmas, start, total_steps=None):
    """The share of the schedule's step index from where it crosses `start` to its end, of `total_steps` (the steps of
    the whole schedule `sigmas` is the tail of), or of the steps of `sigmas` itself."""
    s, _, x = _crossing(sigmas, start)
    return (len(s) - 1 - x) / (total_steps or len(s) - 1)


class StartAt:
    """The OUTER_SAMPLE wrapper: (executor, noise, latent_image, sampler, sigmas, denoise_mask, callback,
    disable_pbar, seed, latent_shapes=...), as CFGGuider.outer_sample. It puts cut_schedule(sigmas, start, steps) in
    place of the run's sigmas. Added last on a model, it is the innermost OUTER_SAMPLE wrapper, so it cuts the sigmas
    the other wrappers (a per-run shift, a terminal stretch) hand on.

    `steps` None: auto steps, max(1, ceil(steps_ref x remaining_fraction(sigmas, start, total_steps))), steps_ref the
    first pass's steps. `discard_penultimate`: the samplers core's KSampler gives one more step and drops the
    penultimate sigma (dpm_2, uni_pc) get the same here. `note`: what chose start, for the log."""

    def __init__(self, start, steps, steps_ref, total_steps, discard_penultimate, note):
        self.start = start
        self.steps = steps
        self.steps_ref = steps_ref
        self.total_steps = total_steps
        self.discard_penultimate = discard_penultimate
        self.note = note

    def __call__(self, executor, *args, **kwargs):
        args = list(args)
        sigmas = args[3]
        steps, how = self.steps, ""
        if steps is None:
            share = remaining_fraction(sigmas, self.start, self.total_steps)
            steps = max(1, math.ceil(self.steps_ref * share))
            how = f" (auto: {self.steps_ref} x {share:.4f} of the schedule)"
        if self.discard_penultimate:
            cut = cut_schedule(sigmas, self.start, steps + 1)
            cut = torch.cat([cut[:-2], cut[-1:]])
        else:
            cut = cut_schedule(sigmas, self.start, steps)
        logging.info("[BCNodes] %s -> start sigma %.4f, %d steps%s; the run's schedule starts at %.4f", self.note,
                     float(cut[0]), steps, how, float(sigmas[0]))
        args[3] = cut
        return executor(*args, **kwargs)


def radial_profile(latent):
    """The power spectrum of `latent` per cell, |FFT|^2 / (h x w) of each map with its mean removed, averaged over
    every axis before height and width (unit white noise: 1 in every band), in radial bands of the frequency over
    0 .. sqrt(2) Nyquist units (min(h, w) // 2 bands, the empty ones left out; the zero frequency, the removed mean,
    in none), lowest first."""
    h, w = latent.shape[-2:]
    maps = latent.reshape(-1, h, w).float()
    maps = maps - maps.mean(dim=(-2, -1), keepdim=True)
    power = (torch.fft.fft2(maps).abs() ** 2).mean(0).flatten() / (h * w)
    fy = torch.fft.fftfreq(h, device=power.device) * 2
    fx = torch.fft.fftfreq(w, device=power.device) * 2
    radius = (fy[:, None] ** 2 + fx[None, :] ** 2).sqrt().flatten()
    power, radius = power[1:], radius[1:]  # the mean, removed: no band of its own
    bands = max(1, min(h, w) // 2)
    band = (radius / math.sqrt(2) * bands).long().clamp(max=bands - 1)
    total = torch.zeros(bands, device=power.device).index_add_(0, band, power)
    count = torch.zeros(bands, device=power.device).index_add_(0, band, torch.ones_like(power))
    return total[count > 0] / count[count > 0]


def roundtrip_error_density(latent, scale, upscale_fn):
    """What an upscale by `scale` ((height, width) factors) loses on this content, in units of unit-variance noise:
    `latent` downscaled by scale (area), upscaled back to its size by upscale_fn(x, height, width) (the upscale the
    caller runs), and the 90th percentile of the error's radial power profile (latent - round trip). Assumes the
    loss one scale down matches the loss one scale up."""
    h, w = latent.shape[-2:]
    size = (max(1, round(h / scale[0])), max(1, round(w / scale[1])))
    small = F.interpolate(latent.reshape(-1, 1, h, w).float(), size=size, mode="area")
    small = small.reshape(*latent.shape[:-2], *size)
    back = upscale_fn(small.to(latent.dtype), h, w)
    return float(torch.quantile(radial_profile(latent.float() - back.float()), 0.9))


def auto_sigma(lam, strength, low, high):
    """The lowest start sigma whose noise covers an error of `lam` x unit-noise power: r / (1 + r), r = strength x
    sqrt(lam) (the module's docstring), clamped to [low, high]."""
    r = strength * math.sqrt(lam)
    return min(high, max(low, r / (1 + r)))
