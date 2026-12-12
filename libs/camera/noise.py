"""Sensor noise in linear light: Var[x] = a*x + b in a raw-like camera space, a = 1 / sat_e
and b = (RN_e / sat_e)^2 from the full well, base ISO and read noise of a device; the output seen at 1-2 MP
is the sensor's noise after a downscale by f (sigma / f, times the Bayer factor k_c of a colour channel);
row noise falls only by sqrt(f). The camera space is the mean camera -> sRGB matrix of the unprocessing
paper's four matrices (google-research/unprocessing, Apache-2.0) with
mid-range white-balance gains, so the noise picks up the chroma correlation of a real ISP; with no noise
the stage returns its input."""

import math

import torch

from .common import blur

CAM_TO_SRGB = ((1.622, -0.566, -0.056), (-0.182, 1.476, -0.294), (0.023, -0.426, 1.403))
WB_GAINS = (2.15, 1.0, 1.70)  # red 1.9-2.4, blue 1.5-1.9: the middles of unprocessing's ranges
# sigma * f per channel after an area downscale by f, measured: G and R / B against f
BAYER_F = (1.0, 2.0, 3.0, 4.0, 6.0)
BAYER_G = (0.79, 1.09, 1.20, 1.26, 1.31)
BAYER_RB = (0.75, 1.25, 1.50, 1.63, 1.75)
DEMOSAIC_SIGMA = 0.77  # per-channel sigma left by a bilinear demosaic of iid raw noise


def read_noise(table, iso):
    """Input-referred read noise (e-) at `iso` from [[iso, e-], ...], linear in log-log, held at the ends."""
    pts = sorted((float(i), float(e)) for i, e in table)
    if iso <= pts[0][0]:
        return pts[0][1]
    for (i0, e0), (i1, e1) in zip(pts, pts[1:]):
        if iso <= i1:
            t = (math.log(iso) - math.log(i0)) / (math.log(i1) - math.log(i0))
            return math.exp(math.log(e0) + t * (math.log(e1) - math.log(e0)))
    return pts[-1][1]


def noise_ab(fwc, iso_base, read_noise_table, iso):
    """(a, b) of the raw noise at `iso`: sat_e = FWC * ISO_base / ISO (the full well below the base ISO)."""
    sat = fwc * iso_base / max(float(iso), float(iso_base))
    rn = read_noise(read_noise_table, iso)
    return 1.0 / sat, (rn / sat) ** 2


def view_scale(sensor_mp, height, width):
    """f, the linear downscale from a sensor of `sensor_mp` megapixels to a height x width frame (1 or more)."""
    return max(1.0, math.sqrt(sensor_mp * 1e6 / (height * width)))


def _interp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return ys[-1]


def bayer_factor(f):
    """k_c (R, G, B) at view scale f: the measured table, linear in f, held at f = 6 (only 1/2 or 1/4 of the
    photosites carry a colour, so the limits are sqrt(2) and 2). At f = 1 the demosaic's own factors; there the
    noise field is also blurred and renormalised to DEMOSAIC_SIGMA, so the table's f = 1 entry is 1."""
    if f < 2.0:
        t = f - 1.0
        g, rb = 1.0 + (BAYER_G[1] / DEMOSAIC_SIGMA - 1.0) * t, 1.0 + (BAYER_RB[1] / DEMOSAIC_SIGMA - 1.0) * t
        return (rb, g, rb)
    g, rb = _interp(f, BAYER_F, BAYER_G), _interp(f, BAYER_F, BAYER_RB)
    return (rb, g, rb)


def _matrices(device):
    m = torch.tensor(CAM_TO_SRGB, dtype=torch.float32, device=device)
    wb = torch.tensor(WB_GAINS, dtype=torch.float32, device=device).view(3, 1, 1)
    return m, torch.linalg.inv(m), wb


def sensor_noise(lin, a, b, f, row_frac, generator, under_ev=0.0):
    """Noisy linear sRGB (3, H, W), unclipped. `a`, `b`: the raw variance terms (a multi-frame merge of N frames
    passes a / N, b / N); `f`: the view scale; `row_frac`: row noise sigma as a fraction of the read noise;
    `under_ev`: stops the capture fell short, brought back by digital gain after the noise (noise rises with
    it). Below f = 2 the noise gets the demosaic's ~1.5 px correlation, fading out toward f = 2 (a 1.7x downscale
    of a CCD frame keeps little of it: real Canon A540 grain lag-1 0.37 against 0.62 at full strength, calibration
    2026-12-06)."""
    m, m_inv, wb = _matrices(lin.device)
    cam = torch.einsum("ij,jhw->ihw", m_inv, lin) / wb
    gain = 2.0 ** float(under_ev)
    cam = cam / gain
    k = torch.tensor(bayer_factor(f), dtype=torch.float32, device=lin.device).view(3, 1, 1)
    # shortcut: Gaussian approximation of the shot noise, off below ~5 e- per pixel; Poisson for deep shadows at f = 1
    sigma = k * torch.sqrt((a * cam + b).clamp_min(0.0)) / f
    n = torch.randn(cam.shape, generator=generator, device=lin.device, dtype=torch.float32)
    if f < 2.0:
        nb = blur(n, 0.6)
        nb = nb / nb.std().clamp_min(1e-6)
        # the demosaic's share falls linearly to f = 2: lag-1 correlation (2 - f) x the full blur's
        w = f - 1.0
        white = torch.randn(cam.shape, generator=generator, device=lin.device, dtype=torch.float32)
        n = (math.sqrt(1.0 - w) * nb + math.sqrt(w) * white) * DEMOSAIC_SIGMA
    noisy = cam + sigma * n
    if row_frac > 0 and b > 0:
        rows = torch.randn((1, cam.shape[1], 1), generator=generator, device=lin.device, dtype=torch.float32)
        noisy = noisy + rows * (row_frac * math.sqrt(b) / math.sqrt(f))
    return torch.einsum("ij,jhw->ihw", m, noisy * gain * wb)
