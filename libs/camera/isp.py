"""In-camera processing of one (3, H, W) float32 frame: white balance, local tone map (linear light); chroma and
luma noise reduction, the black-holding contrast curve, the black point, saturation and vibrance, unsharp-mask
sharpening with a halo (sRGB); and the spatial clean that comes before the look. Radii in the frame's px."""

import math

import torch
import torch.nn.functional as F

from .common import LUMA, blur, luma


def to_ycc(x):
    """RGB -> (Y, Cb, Cr) with Rec. 709 luma, Cb = (B - Y) / 1.8556, Cr = (R - Y) / 1.5748."""
    y = luma(x)
    return torch.stack([y, (x[2] - y) / 1.8556, (x[0] - y) / 1.5748])


def from_ycc(ycc):
    y, cb, cr = ycc[0], ycc[1], ycc[2]
    r = y + 1.5748 * cr
    b = y + 1.8556 * cb
    g = (y - LUMA[0] * r - LUMA[2] * b) / LUMA[1]
    return torch.stack([r, g, b])


def white_balance(lin, illuminant, neutralise, temp, tint):
    """Linear frame white-balanced toward a neutral `illuminant` (r, g, b) by `neutralise` (0 keeps the cast, 1
    removes it), then biased by `temp` (above 0 warmer: red up, blue down; 0.1 is about 5 % each way) and `tint`
    (above 0 magenta: green down). The gains keep luma."""
    illum = torch.tensor(illuminant, dtype=torch.float32, device=lin.device).clamp_min(1e-4)
    gains = (1.0 / 3.0 / illum) ** float(neutralise)
    gains = gains * torch.tensor([1.0 + 0.5 * temp, 1.0 - 0.5 * tint, 1.0 - 0.5 * temp], device=lin.device)
    gains = gains / (gains * torch.tensor(LUMA, device=lin.device)).sum()
    return lin * gains.view(3, 1, 1)


def chroma_nr(x, strength, sigma):
    """Chroma pulled toward its Gaussian low-pass of `sigma` px, computed at quarter resolution."""
    if strength <= 0:
        return x
    ycc = to_ycc(x)
    c = ycc[1:]
    h, w = c.shape[-2:]
    q = 4 if min(h, w) >= 16 else 1
    small = F.avg_pool2d(c[None], q, ceil_mode=True)[0] if q > 1 else c
    low = blur(small, sigma / q)
    if q > 1:
        low = F.interpolate(low[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    ycc = torch.cat([ycc[:1], c + min(strength, 1.0) * (low - c)])
    return from_ycc(ycc)


def _box(x, r):
    """Separable mean over (2r + 1)^2, edges averaged over the pixels inside."""
    k = 2 * r + 1
    x = F.avg_pool2d(x[None], (1, k), stride=1, padding=(0, r), count_include_pad=False)
    return F.avg_pool2d(x, (k, 1), stride=1, padding=(r, 0), count_include_pad=False)[0]


def _guided_luma(x, radius, eps, amount):
    """Luma moved by `amount` toward its self-guided filter (He et al.) of `radius` px and `eps`: texture whose
    contrast is below sqrt(eps) flattens, edges stay. Chroma untouched."""
    r = max(1, int(round(radius)))
    ycc = to_ycc(x)
    y = ycc[:1]
    mean = _box(y, r)
    var = (_box(y * y, r) - mean * mean).clamp_min(0.0)
    a = var / (var + eps)
    b = mean - a * mean
    smooth = _box(a, r) * y + _box(b, r)
    return from_ycc(torch.cat([y + amount * (smooth - y), ycc[1:]]))


def luma_nr(x, strength, radius):
    """Edge-preserving luma smoothing: a self-guided filter of `radius` px, eps = (0.002 + 0.03 strength)^2: flat
    low-contrast texture goes to the phone's watercolour, edges stay."""
    if strength <= 0 or radius < 0.5:
        return x
    return _guided_luma(x, radius, (0.002 + 0.03 * strength) ** 2, 1.0)


CLEAN_EPS = 0.02 ** 2  # texture under ~2 % contrast is flattened [estimate]
CLEAN_GAIN = 0.8  # clean 1 moves the luma 80 % of the way to the filtered one [estimate]
CLEAN_PX = 1600.0  # the clean radius is 1 px per 1600 px of the long side, at least 1 [estimate]


def clean(x, amount):
    """The spatial clean of an sRGB frame: the over-sharp fine texture and sharpening halos an upscaler or a sampler
    leaves, softened by a small self-guided luma filter; edges keep their step."""
    if amount <= 0:
        return x
    return _guided_luma(x, max(1.0, max(x.shape[-2:]) / CLEAN_PX), CLEAN_EPS, CLEAN_GAIN * amount)


def _guided_base(log_y, sigma, eps, scale=4):
    """Edge-aware smooth of a (H, W) log-luminance (He et al.'s guided filter, self-guided, Gaussian means; the
    fast variant: coefficients at 1 / `scale` resolution, applied at full resolution). Flat where the input
    varies less than sqrt(eps) stops over sigma px, the input itself across stronger edges, so no halo."""
    h, w = log_y.shape
    small = F.interpolate(log_y[None, None], scale_factor=1.0 / scale, mode="area")[0] if min(h, w) >= 4 * scale \
        else log_y[None]
    k = max(sigma * small.shape[-1] / w, 0.5)
    mean = blur(small, k)
    var = (blur(small * small, k) - mean * mean).clamp_min(0.0)
    a = var / (var + eps)
    b = mean - a * mean
    a, b = blur(a, k), blur(b, k)
    if small.shape[-2:] != (h, w):
        a = F.interpolate(a[None], size=(h, w), mode="bilinear", align_corners=False)[0]
        b = F.interpolate(b[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    return a[0] * log_y + b[0]


def local_tone_map(lin, shadow_stops, highlight_stops, sigma, eps=0.25):
    """Phone local tone mapping on an edge-aware log-luminance base (sigma px, guided filter with eps in
    stops^2): shadows up to `shadow_stops` lifted (full at 4 stops below mid grey), highlights compressed by up
    to `highlight_stops` (full at 2.5 stops above), every pixel scaled by its base's gain so local contrast
    stays; the edge-aware base keeps a dark region's lift right up to a bright edge (no halo).
    shortcut: a single guided-filter base instead of HDR+'s multi-exposure fusion; upgrade if banding or
    flat-looking skies show on real phone comparisons."""
    if shadow_stops == 0 and highlight_stops == 0:
        return lin
    y = luma(lin).clamp_min(1e-5)
    lb = _guided_base(torch.log2(y), sigma, eps) - math.log2(0.18)
    stops = shadow_stops * (-lb / 4.0).clamp(0.0, 1.0) - highlight_stops * (lb / 2.5).clamp(0.0, 1.0)
    return lin * torch.exp2(stops)


def contrast_curve(x, amount, pivot=0.45):
    """S-curve contrast on an sRGB frame that holds black and white: f(0) = 0, f(1) = 1, f(pivot) = pivot, slope
    1 + amount at the pivot and at most 1 at both ends, so crushed blacks are never lifted to grey. Each side of the
    pivot is a cubic Hermite segment, monotone for amount in -1..2; amount 0 is the identity, negative values
    flatten. Values outside 0..1 keep their distance from the clipped curve."""
    if amount == 0:
        return x
    m = 1.0 + float(amount)
    t = x.clamp(0.0, 1.0)
    lo = t / pivot
    hi = (t - pivot) / (1.0 - pivot)
    # Hermite on [0, pivot]: end slopes (in normalised units) 1 at 0 and m at the pivot; [pivot, 1]: m then 1
    low = pivot * (lo ** 3 * (1.0 + m - 2.0) + lo ** 2 * (3.0 - 2.0 - m) + lo)
    high = pivot + (1.0 - pivot) * (hi ** 3 * (m + 1.0 - 2.0) + hi ** 2 * (3.0 - 2.0 * m - 1.0) + m * hi)
    out = torch.where(t <= pivot, low, high)
    return out + (x - t)


def black_clip(x, percent):
    """The black point: the `percent` luma percentile goes to 0, values below 7 % white remapped linearly, above
    unchanged."""
    if percent <= 0:
        return x
    p = float(torch.quantile(luma(x).flatten()[::max(1, x[0].numel() // 262144)], percent / 100.0))
    p = min(max(p, 0.0), 0.06)
    return torch.where(x < 0.07, ((x - p) * (0.07 / (0.07 - p))).clamp_min(0.0), x)


def saturate(x, saturation, vibrance):
    """Saturation (times, 1 = unchanged) and vibrance (above 0 lifts low-saturation pixels most) in YCbCr."""
    if saturation == 1 and vibrance == 0:
        return x
    ycc = to_ycc(x)
    c = ycc[1:]
    gain = float(saturation)
    if vibrance:
        chroma = c.square().sum(0, keepdim=True).sqrt()
        gain = gain * (1.0 + vibrance * (1.0 - (chroma / 0.25).clamp(0.0, 1.0)))
    return from_ycc(torch.cat([ycc[:1], c * gain]))


def sharpen_params(sigma_native, amount, f):
    """(sigma, amount) at the frame's px for a sharpening of sigma_native device px seen at view scale f: sigma /
    f, and below 0.5 px the sigma held at 0.5 with the amount scaled by sigma / 0.5."""
    s = sigma_native / f
    return (max(s, 0.5), amount * min(1.0, s / 0.5))


def sharpen(x, amount, sigma, halo):
    """Unsharp mask on luma, Y += amount (Y - G_sigma Y) + halo (Y - G_3sigma Y), the change added to each
    channel."""
    if amount <= 0 and halo <= 0:
        return x
    y = luma(x)[None]
    d = amount * (y - blur(y, sigma))
    if halo > 0:
        d = d + halo * (y - blur(y, 3 * sigma))
    return x + d
