"""Output-referred device noise: the noise as it is seen in a device's processed photo or video frame, at its own
pixel size, so it can be measured on real samples (flat patches) and compared.

- Level: sigma in 8-bit levels at mid grey (sRGB 0.46), shaped over the tones like Poisson-Gaussian sensor noise
  (variance a * x + b in linear light, Foi et al. 2008; Brooks et al. 2019) carried through the sRGB curve, held
  to SHADOW_CAP times the mid-grey level in the shadows (a phone's tone map and noise reduction flatten them) and
  faded to 0 at white (clipped pixels carry no noise).
- View: the frame stands for the device's whole picture scaled to its size, view scale f >= 1. A field with
  Gaussian correlation of grain_px device px, area-averaged by f, keeps about sqrt((1 + A) / (f^2 + A)) of its
  sigma (A = 4 pi grain_px^2, the field's coherence area; 1 at f = 1) and a correlation of sqrt(grain_px^2 + (f^2 - 1) / 12) / f
  frame px.
- Colour: a luma field, Cb / Cr fields at chroma_ratio of it, and low-frequency chroma blotches in the shadows.
- A still draws its fields once; a clip runs them through VideoNoise, an AR(1) process in time that keeps the
  sigma and changes the grain slowly, as a phone's temporal noise reduction leaves it."""

import math

import torch
import torch.nn.functional as F

from ..color import srgb_to_linear
from .common import blur

MID_GREY = 0.46  # sRGB of 18 % linear
SHADOW_CAP = 2.0  # the shadows' noise is held to twice mid grey's [estimate]
WHITE_FADE = 0.05  # noise fades to 0 over the last 5 % below white
WHITE_NOISE_PX = 0.35  # a correlation below this many frame px is drawn as white noise
FIELDS = 5  # luma, Cb, Cr, blotch Cb, blotch Cr


def view_scale(native_mp, height, width):
    """f, the linear downscale from a device picture of `native_mp` megapixels to a height x width frame (1 or
    more)."""
    return max(1.0, math.sqrt(native_mp * 1e6 / (height * width)))


def seen(grain_px, f):
    """(correlation sigma in frame px, sigma factor) of a field of `grain_px` device px seen at view scale f."""
    area = 4.0 * math.pi * grain_px * grain_px
    return math.sqrt(grain_px * grain_px + (f * f - 1.0) / 12.0) / f, math.sqrt((1.0 + area) / (f * f + area))


def _unit(shape, sigma, generator, device):
    """A (C, H, W) standard normal field with Gaussian correlation `sigma` px, rescaled to sigma 1 per channel."""
    n = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    if sigma >= WHITE_NOISE_PX:
        n = blur(n, sigma)
        n = n / n.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    return n


def draw(h, w, grain_px, blotch_px, f, generator, device):
    """(FIELDS, H, W) unit fields of one frame: three fine fields correlated as `grain_px` device px seen at view
    scale f, and two blotch fields correlated over `blotch_px` device px (drawn at a coarse grid, then enlarged)."""
    fine = _unit((3, h, w), seen(grain_px, f)[0], generator, device)
    sigma = max(blotch_px / f, 1.0)
    q = max(1, int(sigma // 2))
    coarse = _unit((2, max(2, -(-h // q)), max(2, -(-w // q))), sigma / q, generator, device)
    blotch = F.interpolate(coarse[None], size=(h, w), mode="bicubic", align_corners=False)[0]
    blotch = blotch / blotch.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    return torch.cat([fine, blotch])


def tone_shape(y):
    """(H, W) noise sigma over the sRGB luma `y`, relative to mid grey's: sqrt(x + 0.25 * 0.18) times the sRGB
    curve's slope at the linear value x, held to SHADOW_CAP, faded to 0 at white."""
    def shape(v):
        x = srgb_to_linear(v.clamp(0.0, 1.0)).clamp_min(0.0031308)
        return (x + 0.045).sqrt() * (1.055 / 2.4) * x.pow(1.0 / 2.4 - 1.0)

    mid = float(shape(torch.tensor(MID_GREY)))
    rel = (shape(y) / mid).clamp(max=SHADOW_CAP)
    return rel * ((1.0 - y) / WHITE_FADE).clamp(0.0, 1.0)


def apply(srgb, fields, luma_dn, chroma_ratio, blotch_dn, grain_px, f, amount):
    """sRGB frame plus the noise of `fields` (draw / VideoNoise): luma_dn 8-bit levels at mid grey at the device's
    own px, times the view's sigma factor and `amount`; Cb / Cr at chroma_ratio of it; blotch_dn levels of chroma
    in the shadows (weight 1 at black to 0 at luma 0.3). Unclipped."""
    from .isp import from_ycc, to_ycc

    if amount <= 0 or (luma_dn <= 0 and blotch_dn <= 0):
        return srgb
    ycc = to_ycc(srgb)
    sigma = (luma_dn / 255.0) * seen(grain_px, f)[1] * amount * tone_shape(ycc[0])
    shadows = ((0.3 - ycc[0]) / 0.3).clamp(0.0, 1.0) * (blotch_dn / 255.0) * amount
    ycc[0] += sigma * fields[0]
    ycc[1:] += sigma * chroma_ratio * fields[1:3] + shadows * fields[3:5]
    return from_ycc(ycc)


class VideoNoise:
    """A clip's noise fields: n_0 = e_0, n_t = rho n_(t-1) + sqrt(1 - rho^2) e_t, each n_t again unit sigma, so the
    grain drifts instead of being drawn anew (boiling) or stuck. Holds only the previous fields."""

    def __init__(self, rho):
        self.rho = float(rho)
        self.fields = None

    def step(self, e):
        """The next frame's fields from its fresh unit fields `e`."""
        if self.fields is None or self.fields.shape != e.shape:
            self.fields = e
        else:
            self.fields = self.rho * self.fields + math.sqrt(max(0.0, 1.0 - self.rho * self.rho)) * e
        return self.fields
