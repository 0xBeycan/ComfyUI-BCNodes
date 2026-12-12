"""In-camera processing after the sensor: chroma and luma noise reduction,
a local tone map, the dehaze black clip, unsharp-mask sharpening with a halo, the residual grain and chroma
blotches an ISP leaves, and the sky hue boost. One (3, H, W) float32 frame in, one out; radii in output px
(the caller scales native sensor px by 1 / f)."""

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


def chroma_nr(x, strength, sigma):
    """Chroma pulled toward its Gaussian low-pass of `sigma` px, computed at quarter resolution;
    what survives is the low-frequency chroma noise phones leave."""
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
    ycc = torch.cat([ycc[:1], c + strength * (low - c)])
    return from_ycc(ycc)


def _box(x, r):
    """Separable mean over (2r + 1)^2, edges averaged over the pixels inside."""
    k = 2 * r + 1
    x = F.avg_pool2d(x[None], (1, k), stride=1, padding=(0, r), count_include_pad=False)
    return F.avg_pool2d(x, (k, 1), stride=1, padding=(r, 0), count_include_pad=False)[0]


def luma_nr(x, strength, radius):
    """Edge-preserving luma smoothing: a self-guided filter of `radius` px, eps = (0.002 + 0.03 strength)^2
   : flat low-contrast texture goes to the phone's watercolour, edges stay."""
    if strength <= 0 or radius < 0.5:
        return x
    r = max(1, int(round(radius)))
    ycc = to_ycc(x)
    y = ycc[:1]
    eps = (0.002 + 0.03 * strength) ** 2
    mean = _box(y, r)
    var = (_box(y * y, r) - mean * mean).clamp_min(0.0)
    a = var / (var + eps)
    b = mean - a * mean
    ycc = torch.cat([_box(a, r) * y + _box(b, r), ycc[1:]])
    return from_ycc(ycc)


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
    shortcut: a single guided-filter base instead of HDR+'s two-exposure Laplacian fusion; upgrade if banding
    or flat-looking skies show on real phone comparisons."""
    if shadow_stops == 0 and highlight_stops == 0:
        return lin
    y = luma(lin).clamp_min(1e-5)
    lb = _guided_base(torch.log2(y), sigma, eps) - math.log2(0.18)
    stops = shadow_stops * (-lb / 4.0).clamp(0.0, 1.0) - highlight_stops * (lb / 2.5).clamp(0.0, 1.0)
    return lin * torch.exp2(stops)


def black_clip(x, percent):
    """The dehaze black clip: the `percent` luma percentile goes to 0, values below 7 % white remapped linearly,
    above unchanged."""
    if percent <= 0:
        return x
    p = float(torch.quantile(luma(x).flatten()[::max(1, x[0].numel() // 262144)], percent / 100.0))
    p = min(max(p, 0.0), 0.06)
    return torch.where(x < 0.07, ((x - p) * (0.07 / (0.07 - p))).clamp_min(0.0), x)


def sharpen_params(sigma_native, amount, f):
    """(sigma, amount) at output px for a sharpening of sigma_native sensor px: sigma / f, and below 0.5 px the
    sigma held at 0.5 with the amount scaled by sigma / 0.5."""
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


def residual_noise(x, luma_dn, chroma_dn, f, generator):
    """The fine grain an ISP leaves (8-bit DN at sensor scale, ~1.5 px correlated): white noise
    of luma_dn / 255 / max(1, f / 1.5) on Y, chroma_dn likewise on Cb / Cr."""
    if luma_dn <= 0 and chroma_dn <= 0:
        return x
    scale = 1.0 / 255.0 / max(1.0, f / 1.5)
    n = torch.randn(x.shape, generator=generator, device=x.device, dtype=torch.float32)
    ycc = to_ycc(x)
    ycc = ycc + n * torch.tensor([luma_dn, chroma_dn, chroma_dn], device=x.device).view(3, 1, 1) * scale
    return from_ycc(ycc)


def blotch(x, amount_dn, sigma, generator):
    """Low-frequency chroma noise of amount_dn 8-bit DN, correlated over `sigma` px, in the shadows (weight 1 at
    black to 0 at luma 0.3): what a strong chroma NR leaves of night chroma noise."""
    if amount_dn <= 0:
        return x
    h, w = x.shape[-2:]
    q = max(1, int(sigma // 2))
    field = torch.randn((2, max(2, -(-h // q)), max(2, -(-w // q))), generator=generator, device=x.device)
    field = blur(field, sigma / q)
    field = F.interpolate(field[None], size=(h, w), mode="bicubic", align_corners=False)[0]
    field = field / field.std().clamp_min(1e-6)
    ycc = to_ycc(x)
    weight = ((0.3 - ycc[0]) / 0.3).clamp(0.0, 1.0)
    ycc = torch.cat([ycc[:1], ycc[1:] + field * weight * (amount_dn / 255.0)])
    return from_ycc(ycc)


def hue_boost(x, amount):
    """Pixel-style sky colour: saturation up by 20 % x amount on blue pixels (blue above red and green)."""
    if amount <= 0:
        return x
    y = luma(x)[None]
    blue = ((x[2] - torch.maximum(x[0], x[1])) * 4.0).clamp(0.0, 1.0)
    return y + (1.0 + 0.2 * amount * blue) * (x - y)

