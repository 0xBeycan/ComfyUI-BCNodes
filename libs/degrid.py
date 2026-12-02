"""VAE DeGrid: the faint 2-pixel grid a VAE decoder can leave in flat areas (skin, sky), removed by a notch at the
Nyquist frequency.

A pattern of 2-pixel period is a sum of three Nyquist components, each a carrier times a slowly varying amplitude:
(-1)^x (columns alternate), (-1)^y (rows alternate) and (-1)^(x+y) (a checkerboard). Per image and per channel, in
float32:

  - amplitude: the image times the carrier (this moves that component to frequency 0 and the image's own low
    frequencies to the Nyquist frequency), a [1, 2, 1] / 4 filter on both axes (an exact zero at the Nyquist
    frequency: a flat area or a linear ramp gives 0 exactly) and a Gaussian low-pass of SIGMA px: the component's
    local amplitude. Carrier x amplitude, summed over the three, is a narrow notch at each Nyquist point: the grid
    estimate.
  - local content: real detail has energy at the Nyquist frequency too. Its notch power is at most
    E / (6 sqrt(2 pi) SIGMA), E being the local energy of the second differences along x and y of the image without
    the estimate, averaged by the same Gaussian: the bound of a one-pixel line, the worst case (an edge gives 1/8,
    noise far less), and 0 on flat areas and ramps. Each pixel keeps max(0, 1 - ALPHA x bound / notch power) of the
    estimate: 1 on a grid over flat skin or sky, 0 where the notch holds no more than the detail explains (pores,
    fabric, hair, edges).
  - correction: that share of the estimate, clamped per pixel to +-limit, subtracted; the result clamped to [0, 1].
    auto: the limit is AUTO_HEADROOM x the RMS of the correction where the grid dominates (share >= 1/2), never
    above `limit`.
  - strength per axis: the RMS over the image of the share kept x the amplitude (the grid found), the strongest
    channel. An image whose strength is below CLEAN on every axis is clean.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .filters import gauss_reflect
from .image import float_frame, output_dtype

SIGMA = 4.0  # the notch's Gaussian, px: the grid's amplitude may change over a few times this
RADIUS = math.ceil(3.0 * SIGMA)  # gauss_reflect's reach
# the extension around the image: the estimate reaches 1 + RADIUS px in, the energy of its second differences 2 + 2 x
# RADIUS; even, so the carriers keep their parity
PAD = 2 * RADIUS + 2
ALPHA = 2.0  # margin over the one-pixel-line bound
LINE_BOUND = 1.0 / (6.0 * math.sqrt(2.0 * math.pi) * SIGMA)
CLEAN = 0.25 / 255  # a quarter of an 8-bit level
AUTO_HEADROOM = 3.0  # the peak of three components of one amplitude is sqrt(3) x their RMS; the rest is its variation
AXES = ("x", "y", "checker")


@dataclass
class FrameReport:
    """One image: the grid strength per axis (x, y, checker; RMS in 0..1 units, the strongest channel), the limit
    the correction took (the largest of the channels'), and whether it was corrected (False: returned unchanged)."""
    strength: tuple
    limit: float
    corrected: bool

    @property
    def clean(self):
        return max(self.strength) < CLEAN


def carriers(height, width, device):
    """(3, H, W): (-1)^x, (-1)^y, (-1)^(x+y)."""
    x = 1.0 - 2.0 * (torch.arange(width, device=device) % 2).float()
    y = 1.0 - 2.0 * (torch.arange(height, device=device) % 2).float()
    return torch.stack((x.expand(height, width), y[:, None].expand(height, width), y[:, None] * x))


def _extend(t):
    """(C, H, W) -> (C, H + 2 PAD, W + 2 PAD): reflected about each edge, with twice the edge's slope times the
    distance taken off, so a ramp or a parabola continues smoothly and the 2-px grid keeps its phase. A plain
    reflection would put a kink at the edge, whose Nyquist energy the notch would take for a grid. The slope is
    taken from every second sample (exact for a parabola, blind to the grid) and smoothed along the edge, so fine
    texture at the edge gives no ramp that changes row by row."""

    def slope(a, b, c):
        # (C, N) along the edge; the blur along N, a constant width of RADIUS + 1 for gauss_reflect's other axis
        v = (-3.0 * a + 4.0 * b - c) / 4.0
        return gauss_reflect(v[None, :, :, None].expand(-1, -1, -1, RADIUS + 1), SIGMA)[0, :, :, 0]

    def along_x(t):
        k = torch.arange(PAD, 0, -1, dtype=t.dtype, device=t.device)
        first = slope(t[..., 0], t[..., 2], t[..., 4])
        last = -slope(t[..., -1], t[..., -3], t[..., -5])
        left = t[..., 1:PAD + 1].flip(-1) - 2.0 * k * first[..., None]
        right = t[..., -PAD - 1:-1].flip(-1) + 2.0 * k.flip(0) * last[..., None]
        return torch.cat((left, t, right), dim=-1)

    return along_x(along_x(t).transpose(-1, -2)).transpose(-1, -2)


def _nyquist_zero(t):
    """[1, 2, 1] / 4 along x and along y of (N, C, H, W), reflect-padded."""
    p = F.pad(t, (1, 1, 1, 1), mode="reflect")
    rows = p[..., :-2] + 2.0 * p[..., 1:-1] + p[..., 2:]
    return (rows[..., :-2, :] + 2.0 * rows[..., 1:-1, :] + rows[..., 2:, :]) / 16.0


def _second_difference_energy(t):
    """The squared second differences along x plus along y of (N, C, H, W), reflect-padded."""
    p = F.pad(t, (1, 1, 1, 1), mode="reflect")
    centre = p[..., 1:-1, 1:-1]
    dx = p[..., 1:-1, :-2] - 2.0 * centre + p[..., 1:-1, 2:]
    dy = p[..., :-2, 1:-1] - 2.0 * centre + p[..., 2:, 1:-1]
    return dx.square_() + dy.square_()


def measure(frame):
    """`frame` (C, H, W) float32 -> (amplitude (3, C, H, W), estimate (C, H, W), share (C, H, W)): each component's
    local amplitude, the grid estimate, and the share of it each pixel keeps. Measured on the frame extended by PAD px
    (_extend), so the edges are measured as the inside is."""
    c, h, w = frame.shape
    frame = _extend(frame)
    ph, pw = frame.shape[-2:]
    waves = carriers(ph, pw, frame.device)
    amplitude = gauss_reflect(_nyquist_zero((waves[:, None] * frame[None]).reshape(1, 3 * c, ph, pw)), SIGMA)
    amplitude = amplitude.reshape(3, c, ph, pw)
    estimate = (amplitude * waves[:, None]).sum(0)
    # the energy averaged over the image's own pixels: the extension continues ramps and parabolas, not the rest
    inside = (..., slice(PAD, PAD + h), slice(PAD, PAD + w))
    mask = torch.zeros((1, 1, ph, pw), device=frame.device)
    mask[inside] = 1.0
    energy = _second_difference_energy((frame - estimate)[None]).mul_(mask)
    energy = (gauss_reflect(energy, SIGMA) / gauss_reflect(mask, SIGMA))[0]
    power = amplitude.square().sum(0)
    share = (1.0 - ALPHA * LINE_BOUND * energy / power.clamp_min(torch.finfo(torch.float32).tiny)).clamp_min_(0.0)
    return amplitude[inside], estimate[inside], share[inside]


def correct(frame, mode, limit):
    """`frame` (C, H, W) float32 -> (corrected frame, correction, FrameReport): the grid found, clamped per pixel
    (manual: to `limit`; auto: to the limit its strength gives, at most `limit`), subtracted."""
    amplitude, estimate, share = measure(frame)
    strength = (share[None] * amplitude).square().mean(dim=(-2, -1)).sqrt().amax(dim=1)
    correction = share * estimate
    if mode == "auto":
        dominant = (share >= 0.5).float()
        count = dominant.sum(dim=(-2, -1))
        rms = ((correction.square() * dominant).sum(dim=(-2, -1)) / count.clamp_min(1.0)).sqrt()
        bound = (AUTO_HEADROOM * rms).clamp_max(limit)
    else:
        bound = torch.full((frame.shape[0],), float(limit), device=frame.device)
    bound = bound[:, None, None]
    correction = torch.maximum(torch.minimum(correction, bound), -bound)
    report = FrameReport(tuple(float(s) for s in strength), float(bound.max()), True)
    return (frame - correction).clamp_(0.0, 1.0), correction, report


def degrid(image, mode, limit, skip_when_clean, want_removed):
    """`image` (B, H, W, C) -> (image, removed grid or None, [FrameReport]). The first three channels are corrected,
    one image at a time in float32 on the image's device (a half image read through float_frame); a fourth (alpha)
    passes. An image found clean with `skip_when_clean` comes back unchanged, and a batch of clean images is
    `image` itself. The output keeps the input's dtype (output_dtype) and device. The removed grid (`want_removed`):
    0.5 + 0.5 x correction / `limit`, so the clamp reaches 0 and 1 (0.5: nothing removed), RGB."""
    batch, height, width, channels = image.shape
    if batch and min(height, width) <= PAD:
        raise ValueError(f"VAE DeGrid: the images are {width}x{height}; it needs at least {PAD + 1} px a side")
    n = min(channels, 3)
    dtype = output_dtype(image)
    removed = torch.full((batch, height, width, n), 0.5, dtype=dtype, device=image.device) if want_removed else None
    out, reports = None, []
    for i in range(batch):
        frame = float_frame(image[i, ..., :n]).float().permute(2, 0, 1)
        corrected, correction, report = correct(frame, mode, limit)
        if skip_when_clean and report.clean:
            report.corrected = False
            if out is not None:
                out[i].copy_(image[i])
        else:
            if out is None:
                out = torch.empty(image.shape, dtype=dtype, device=image.device)
                out[:i].copy_(image[:i])
            out[i, ..., :n].copy_(corrected.permute(1, 2, 0))
            out[i, ..., n:].copy_(image[i, ..., n:])
            if removed is not None and limit > 0:
                removed[i].copy_(correction.mul_(0.5 / limit).add_(0.5).permute(1, 2, 0))
        reports.append(report)
    return (image if out is None else out), removed, reports


def report_text(reports, mode):
    """The node's report: one line per image, the strengths in 8-bit levels."""
    lines = [f"VAE DeGrid ({mode}): grid strength per axis in 8-bit levels (RMS of the grid found, strongest channel)"]
    for i, r in enumerate(reports, 1):
        axes = ", ".join(f"{name} {s * 255:.2f}" for name, s in zip(AXES, r.strength))
        done = f"removed, limit {r.limit:.4f}" if r.corrected else "clean, unchanged"
        lines.append(f"image {i}: {axes} -> {done}")
    return "\n".join(lines)
