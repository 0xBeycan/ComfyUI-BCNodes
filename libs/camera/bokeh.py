"""Depth of field from relative inverse depth: the thin-lens blur disc is linear
in disparity, b = b_inf (1 - s / d_far) |d - d_f| / d_f on Depth Anything's min-max normalised inverse depth
(near = 1), with a dead zone that keeps the subject sharp; the frame is split into signed-CoC bands with
overlapping tents and composited far to near, each band blurred by the aperture (a disc, or a rounded blade
polygon when stopped down) through the FFT (radius-adaptive downsampling), the in-focus band at full resolution; the
depth snapped to the image's edges first (guided filter) and the near side dilated 1 px; off-axis highlight discs
clipped to a cat's eye."""

import math

import torch
import torch.nn.functional as F

from .common import luma


def thin_lens_blur_mm(focal_mm, f_number, focus_m):
    """b_inf: the blur disc diameter (mm on the sensor) of a point at infinity, A f / (s - f), A = f / N."""
    s = focus_m * 1000.0
    if s <= focal_mm:
        raise ValueError(f"bokeh.focus_m {focus_m} m is inside the focal length {focal_mm} mm; set it farther")
    return (focal_mm / f_number) * focal_mm / (s - focal_mm)


def robust_normalise(depth):
    """Inverse depth renormalised on its 0.5 / 99.5 percentiles to 0..1 (one outlier pixel cannot squeeze the
    range); a flat map is all 0."""
    q = torch.quantile(depth.flatten().float(), torch.tensor([0.005, 0.995], device=depth.device))
    span = float(q[1] - q[0])
    if span <= 1e-6:
        return torch.zeros_like(depth)
    return ((depth - q[0]) / span).clamp(0.0, 1.0)


def auto_focus(depth):
    """(focus disparity, dead zone) without ML: pixels weighted by a centre prior (sigma 0.3 of the
    diagonal) and nearness (d^0.5), a 64-bin weighted histogram smoothed over 3 bins, the peak with the most
    mass x (1 + 0.5 d); the focus is the weighted median of that peak, the dead zone half its 10-90 % spread in
    [0.01, 0.08]. Under 5 % of the mass in every peak: the weighted median of the central 20 % box."""
    h, w = depth.shape
    k = max(1.0, max(h, w) / 256)
    d = F.interpolate(depth[None, None], size=(max(1, round(h / k)), max(1, round(w / k))), mode="area")[0, 0] if k > 1 else depth
    sh, sw = d.shape
    ys = torch.arange(sh, device=d.device, dtype=torch.float32) - (sh - 1) / 2
    xs = torch.arange(sw, device=d.device, dtype=torch.float32) - (sw - 1) / 2
    sigma = 0.3 * math.hypot(sh, sw)
    wgt = torch.exp(-(ys.view(-1, 1) ** 2 + xs.view(1, -1) ** 2) / (2 * sigma * sigma)) * d.clamp_min(0).sqrt()
    flat, wf = d.flatten(), wgt.flatten()
    bins = (flat * 63.999).long().clamp(0, 63)
    hist = torch.zeros(64, device=d.device).index_add_(0, bins, wf)
    hist = F.conv1d(hist.view(1, 1, -1), torch.tensor([[[0.25, 0.5, 0.25]]], device=d.device), padding=1).view(-1)
    total = float(hist.sum())
    best, best_score = None, -1.0
    for i in range(64):
        left = hist[i - 1] if i > 0 else -1.0
        right = hist[i + 1] if i < 63 else -1.0
        if hist[i] <= 0 or hist[i] < left or hist[i] < right:
            continue
        lo, hi = i, i
        while lo > 0 and hist[lo - 1] > 0.25 * hist[i]:
            lo -= 1
        while hi < 63 and hist[hi + 1] > 0.25 * hist[i]:
            hi += 1
        mass = float(hist[lo:hi + 1].sum())
        score = mass * (1 + 0.5 * (i + 0.5) / 64)
        if mass > 0.05 * total and score > best_score:
            best, best_score = (lo, hi), score
    if best is None:
        box = torch.zeros_like(d, dtype=torch.bool)
        box[int(0.4 * sh): max(int(0.6 * sh), int(0.4 * sh) + 1), int(0.4 * sw): max(int(0.6 * sw), int(0.4 * sw) + 1)] = True
        sel = box.flatten()
    else:
        sel = (bins >= best[0]) & (bins <= best[1])
    vals, ws = flat[sel], wf[sel]
    order = torch.argsort(vals)
    vals, cum = vals[order], torch.cumsum(ws[order], 0)
    cum = cum / cum[-1].clamp_min(1e-12)

    def at(q):
        return float(vals[min(int(torch.searchsorted(cum, torch.tensor(q, device=cum.device))), vals.numel() - 1)])

    return at(0.5), min(max((at(0.9) - at(0.1)) / 2, 0.01), 0.08)


def _box(x, r):
    """(C, H, W) mean over (2r + 1)^2, edges averaged over the pixels inside."""
    k = 2 * r + 1
    x = F.avg_pool2d(x[None], (1, k), stride=1, padding=(0, r), count_include_pad=False)
    return F.avg_pool2d(x, (k, 1), stride=1, padding=(r, 0), count_include_pad=False)[0]


def refine_depth(depth, guide, radius, eps=1e-3):
    """Depth (H, W) through a guided filter (He et al. 2010) with the frame's `guide` (H, W, e.g. luma) and a box of
    `radius` px: a soft, low-resolution depth edge snaps to the image's edge, so the blur does not halo hair and
    shoulders (Wadhwa et al. upsample depth edge-aware), then the near side is dilated 1 px so the
    in-focus cut keeps the background's fringe out."""
    r = max(1, int(round(radius)))
    i, p = guide[None], depth[None]
    mi, mp = _box(i, r), _box(p, r)
    a = (_box(i * p, r) - mi * mp) / ((_box(i * i, r) - mi * mi).clamp_min(0.0) + eps)
    q = _box(a, r) * i + _box(mp - a * mi, r)
    return F.max_pool2d(q[None], 3, 1, 1)[0, 0].clamp(0.0, 1.0)


def coc_radius(depth, b_inf_px, focus, dead_zone, far_factor, rmax):
    """Signed blur radius in px (+ in front of the focus plane, - behind): b_inf_px / 2 x far_factor x
    max(0, |d - focus| - dead_zone) / focus, clamped to +-rmax; far_factor = 1 - s / d_far (1 with sky)."""
    diff = depth - focus
    mag = (diff.abs() - dead_zone).clamp_min(0.0) * (0.5 * b_inf_px * far_factor / max(focus, 0.02))
    return (torch.sign(diff) * mag).clamp(-rmax, rmax)


def _kernel(radius, device, blades=0, roundness=1.0, cat=None):
    """The aperture's footprint of `radius` px, anti-aliased: a disc, or with `blades` >= 3 a regular
    polygon rounded toward the disc by `roundness` (1 = the disc). `cat` = (ux, uy, offset): the cat's eye, the
    footprint cut by a second disc of 1.15 radius whose centre sits `offset` x radius toward the frame centre (from a
    point in direction (ux, uy)); normalised by the uncut footprint's sum, so the cut light is lost (optical
    vignetting of the out-of-focus parts)."""
    r = max(radius, 0.5)
    p = int(math.ceil(r * 1.2))
    t = torch.arange(-p, p + 1, device=device, dtype=torch.float32)
    ty, tx = t.view(-1, 1).expand(2 * p + 1, -1), t.view(1, -1).expand(-1, 2 * p + 1)
    rho = torch.sqrt(tx * tx + ty * ty)
    edge = torch.full_like(rho, r)
    if blades >= 3 and roundness < 1.0:
        seg = 2 * math.pi / blades
        theta = torch.remainder(torch.atan2(ty, tx), seg) - seg / 2
        edge = r * math.cos(math.pi / blades) / torch.cos(theta) * (1.0 - roundness) + r * roundness
    k = (edge + 0.5 - rho).clamp(0.0, 1.0)
    total = k.sum()
    if cat is not None:
        ux, uy, off = cat
        k = k * (1.15 * r + 0.5 - torch.sqrt((tx + off * r * ux) ** 2 + (ty + off * r * uy) ** 2)).clamp(0.0, 1.0)
    return k / total


def _disc(radius, device):
    return _kernel(radius, device)


def _disc_blur(x, radius, kernel=None):
    """(C, h, w) convolved with an anti-aliased disc of `radius` px (or `kernel`) through the FFT, zero-padded (the
    alpha channel carries the edge, so the composite's division restores it)."""
    k = _disc(radius, x.device) if kernel is None else kernel
    p = (k.shape[0] - 1) // 2
    h, w = x.shape[-2:]
    size = (h + 2 * p, w + 2 * p)
    spec = torch.fft.rfft2(F.pad(x, (p, p, p, p)), s=size) * torch.fft.rfft2(k, s=size)
    return torch.fft.irfft2(spec, s=size)[..., 2 * p:2 * p + h, 2 * p:2 * p + w]


def _band_centres(coc, bands):
    """Signed radius of each band, far (most negative) to near: one in-focus band at 0, the rest geometric
    from 1 px to the largest radius on each side, split by the sides' radii."""
    back, front = float((-coc).clamp_min(0).max()), float(coc.clamp_min(0).max())
    n = max(bands - 1, 0)
    nb = 0 if back < 1 else (n if front < 1 else max(1, round(n * back / (back + front))))
    nf = 0 if front < 1 else n - nb
    side = lambda r, m: [r ** ((i + 1) / m) for i in range(m)] if m else []
    return [-c for c in reversed(side(back, nb))] + [0.0] + side(front, nf)


def _smoothstep(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


CAT_EYE_MIN_PX = 4.0  # below this radius a disc's shape does not show


def render(lin, coc, highlight_gain, bands, blades=0, roundness=1.0, cat_eye=0.0):
    """The frame seen through the blur radii `coc` (H, W): highlights lifted by up to `highlight_gain` x where out
    of focus (x (1 + (G - 1) smoothstep(0.70, 1, Y)^2 smoothstep(1, 3, |CoC|)), the render's clipped
    speculars being 10-1000x brighter in a real scene), then each band's premultiplied layer blurred by the aperture
    (`blades`, `roundness`) and composited far to near, normalised by the composited alpha. `cat_eye` (kappa): the
    highlights of bands of 4 px or more are blurred again by the cat's-eye footprints toward the four corners and
    blended in by (radius / half diagonal)^2 and direction.
    shortcut: four corner footprints blended, not one per pixel; upgrade if discs mid-edge look doubled."""
    h, w = lin.shape[-2:]
    hl = _smoothstep(0.70, 1.0, luma(lin)) ** 2 * _smoothstep(1.0, 3.0, coc.abs())
    lin = lin * (1.0 + (highlight_gain - 1.0) * hl)
    cats = []
    if cat_eye > 0:
        ys = (torch.arange(h, device=lin.device, dtype=torch.float32) - (h - 1) / 2).view(-1, 1).expand(h, w)
        xs = (torch.arange(w, device=lin.device, dtype=torch.float32) - (w - 1) / 2).view(1, -1).expand(h, w)
        half = math.hypot((h - 1) / 2, (w - 1) / 2)
        rn2 = (xs * xs + ys * ys) / max(half * half, 1e-6)
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            ux, uy = sx * (w - 1) / 2 / half, sy * (h - 1) / 2 / half
            wk = ((xs * ux + ys * uy) / torch.sqrt(xs * xs + ys * ys).clamp_min(1e-6)).clamp_min(0.0) ** 2
            cats.append((ux, uy, wk))
        total = sum(c[2] for c in cats).clamp_min(1e-6)
        cats = [(ux, uy, wk / total * rn2) for ux, uy, wk in cats]
    centres = _band_centres(coc, bands)
    out = torch.zeros_like(lin)
    acc = torch.zeros_like(coc)
    for j, c in enumerate(centres):
        alpha = torch.ones_like(coc)
        if j > 0:
            alpha = alpha * ((coc - centres[j - 1]) / (c - centres[j - 1])).clamp(0.0, 1.0)
        if j < len(centres) - 1:
            alpha = alpha * ((centres[j + 1] - coc) / (centres[j + 1] - c)).clamp(0.0, 1.0)
        if not bool((alpha > 0).any()):
            continue
        layer = torch.cat([lin * alpha, alpha[None]])
        r = abs(c)
        if r >= 0.5:
            step = 2 ** min(max(int(math.floor(math.log2(max(r, 1) / 3))), 0), 3)

            def down(x):
                return F.avg_pool2d(x[None], step, ceil_mode=True)[0] if step > 1 else x

            def up(x):
                return F.interpolate(x[None], size=(h, w), mode="bilinear", align_corners=False)[0] if step > 1 else x

            base = _kernel(r / step, lin.device, blades, roundness)
            if cats and r >= CAT_EYE_MIN_PX:
                spec = layer[:3] * hl
                layer = up(_disc_blur(down(layer - torch.cat([spec, torch.zeros_like(alpha)[None]])), r / step, base))
                round_spec = up(_disc_blur(down(spec), r / step, base))
                cut = round_spec * (1.0 - sum(wk for _, _, wk in cats))
                for ux, uy, wk in cats:
                    k = _kernel(r / step, lin.device, blades, roundness, (ux, uy, cat_eye))
                    cut = cut + up(_disc_blur(down(spec), r / step, k)) * wk
                layer = torch.cat([layer[:3] + cut, layer[3:]])
            else:
                layer = up(_disc_blur(down(layer), r / step, base))
        a = layer[3].clamp(0.0, 1.0)
        out = layer[:3] + out * (1.0 - a)
        acc = a + acc * (1.0 - a)
    return out / acc.clamp_min(1e-4)
