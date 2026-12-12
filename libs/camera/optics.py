"""Optics in linear light, before the sensor noise: flash relight from
relative depth, soft lens, point-light bloom and the mirrored ghost, CCD smear, purple fringe, distortion and
lateral CA in one resample, vignetting, light leak and handheld motion blur. Every op takes and returns one
(3, H, W) float32 frame; strength 0 returns the input."""

import math

import torch
import torch.nn.functional as F

from .common import blur, luma, radius_grid

GHOST_TINT = (0.6, 1.0, 0.6)  # the green ghost dot of phone lenses
FRINGE_TINT = (0.55, 0.2, 1.0)


def depth_at(depth, h, w):
    """A (H', W') relative inverse depth (near = 1) resampled bilinearly to h x w."""
    if depth.shape == (h, w):
        return depth
    return F.interpolate(depth[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]


def subject_disparity(depth):
    """The subject's relative disparity: the 90th percentile of the central 50 %."""
    h, w = depth.shape
    centre = depth[h // 4: h - h // 4 or h, w // 4: w - w // 4 or w]
    return float(torch.quantile(centre.flatten().float(), 0.9))


def metric_disparity(depth, subject_m, far_m):
    """1 / metres of each pixel of a relative inverse depth (near = 1): the subject's disparity (subject_disparity)
    lies at `subject_m`, disparity 0 at `far_m` (inf: a sky at infinity); linear in between, as inverse depth is."""
    if not far_m > subject_m > 0:
        raise ValueError(f"camera flash: flash.subject_m {subject_m} must be positive and nearer than bokeh.d_far_m "
                         f"{far_m}; set one of them")
    m_far = 0.0 if math.isinf(far_m) else 1.0 / far_m
    return m_far + (1.0 / subject_m - m_far) * depth / max(subject_disparity(depth), 1e-3)


def flash_shadow(m, k_px, angle_deg, step=0.05):
    """(H, W) 0..1, the hard shadow of an on-camera flash that sits a baseline off the lens axis toward `angle_deg`
    (0 = right of the lens, 90 = above). A nearer pixel q shades p = q + s u (u pointing away from the flash) when its
    disparity exceeds p's by s / k_px, k_px = f_px x baseline (m) px per 1/m: the edge offset f_px B (1/d_s - 1/d_b)
    (QuickSnap at 2 MP: ~16 px). `m` is metric disparity (1/m); steps under `step` 1/m are a sloped
    surface, not an edge. Computed at a scale where the offset is at most 24 px."""
    h, w = m.shape
    reach = int(math.ceil(k_px * float(m.max() - m.min())))
    if reach < 1:
        return torch.zeros_like(m)
    q = max(1, math.ceil(reach / 24))
    small = F.avg_pool2d(m[None, None], q, ceil_mode=True)[0, 0] if q > 1 else m
    sh, sw = small.shape
    ux, uy = -math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))  # image y points down
    n = int(math.ceil(reach / q))
    pad = F.pad(small[None, None], (n, n, n, n), value=-1e9)[0, 0]
    shadow = torch.zeros_like(small, dtype=torch.bool)
    for s in range(1, n + 1):
        dx, dy = int(round(s * ux)), int(round(s * uy))
        occluder = pad[n - dy:n - dy + sh, n - dx:n - dx + sw]
        gap = occluder - small
        shadow |= (gap >= max(s * q / k_px, step))
    out = shadow.float()
    if q > 1:
        out = F.interpolate(out[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    return out


def flash_relight(lin, depth, ambient_ev, flash_ev, falloff, flatten, cos_n, tan_half_diag, ambient_rgb=None,
                  subject_m=1.5, far_m=math.inf, shadow=None, key=None):
    """On-camera flash on a frame: ambient * 2^ambient_ev + flash light * 2^flash_ev. The flash
    light falls with distance as rho^-falloff, rho = the pixel's distance over the subject's from metric_disparity
    (subject at `subject_m`, depth 0 at `far_m`: a wall 4 m behind a 1.5 m subject gets -2.8 EV), clamped to
    [0.5, 8] (no depth: rho = 1), and off axis as cos^cos_n; `shadow` (H, W, 0..1) blocks it. Its surface is the
    frame with its shading flattened by `flatten` (0 = as rendered, 1 = the shading of a 5 % Gaussian divided out).
    `ambient_rgb` (3,), the ambient illuminant with luma 1, is divided out of the flash's surface: the flash lights
    it white, so the ambient keeps its cast and the flash-lit subject does not. `key` (linear luma)
    sets the flash's own exposure: the subject (rho <= 1.25, no depth: the central half) averages `key` under the
    flash at 0 EV whatever the ambient render left it at (a flash meters or is rated for the subject:
    a night render's dark subject still comes out exposed); None keeps the render's level."""
    h, w = lin.shape[-2:]
    shade = _wide_blur(luma(lin)[None], 0.05 * min(h, w))[0]
    # held to +-2 EV: past that a dark region is a dark surface (a black dress), not shading, and stays dark
    albedo = lin * (shade.median() / shade.clamp_min(1e-3)).clamp(0.25, 4.0)
    surface = lin + flatten * (albedo - lin)
    if ambient_rgb is not None:
        surface = surface / ambient_rgb.clamp_min(1e-3).view(3, 1, 1)
    r = radius_grid(h, w, lin.device)
    light = (1.0 / torch.sqrt(1.0 + (r * tan_half_diag) ** 2)) ** cos_n
    subject = torch.zeros(h, w, dtype=torch.bool, device=lin.device)
    subject[h // 4: h - h // 4 or h, w // 4: w - w // 4 or w] = True
    if depth is not None:
        m = metric_disparity(depth_at(depth, h, w).clamp_min(0.0), subject_m, far_m)
        rho = (1.0 / subject_m / m.clamp_min(1e-6)).clamp(0.5, 8.0)
        light = light * rho ** (-falloff)
        subject = rho <= 1.25 if bool((rho <= 1.25).any()) else subject
    if shadow is not None:
        light = light * (1.0 - shadow)
    if key is not None:
        level = float(luma(surface * light)[subject].mean())
        light = light * min(key / max(level, 1e-6), 64.0)  # 64: +6 EV at most, a black frame stays black
    return lin * 2.0 ** ambient_ev + surface * (light * 2.0 ** flash_ev)


def soft_lens(lin, sigma_center, sigma_corner, power=2.0):
    """Field-dependent lens blur: a Gaussian of sigma_center px at the centre to sigma_corner px at the corners,
    blended by r^power."""
    if sigma_center <= 0.2 and sigma_corner <= 0.2:
        return lin
    centre = blur(lin, sigma_center)
    corner = blur(lin, sigma_corner)
    t = radius_grid(*lin.shape[-2:], lin.device) ** power
    return centre + (corner - centre) * t


def _lights(lin, threshold=0.85):
    """The near-clipped light sources of a linear frame, weighted up from `threshold` to 1, held at the clip (a
    light source's headroom above it, light_stage's, does not scale the glow)."""
    lin = lin.clamp(max=1.0)
    return lin * ((luma(lin) - threshold) / (1.0 - threshold)).clamp(0.0, 1.0)


def _wide_blur(x, sigma):
    """blur() of a smooth glow, at 1/2 or 1/4 size once sigma reaches 4 / 8 px (the glow has no detail to lose)."""
    q = 8 if sigma >= 32 else 4 if sigma >= 8 else 2 if sigma >= 4 else 1
    if q == 1 or min(x.shape[-2:]) < 8 * q:
        return blur(x, sigma)
    small = blur(F.avg_pool2d(x[None], q, ceil_mode=True)[0], sigma / q)
    return F.interpolate(small[None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0]


def point_bloom(lin, sigma, strength):
    """Glow of sigma px around near-clipped light sources, added (veiling glare)."""
    if strength <= 0 or sigma <= 0:
        return lin
    return lin + _wide_blur(_lights(lin), sigma) * strength


def ghost(lin, sigma, strength):
    """The lens ghost: the light sources mirrored through the frame centre (p' = 2c - p), blurred by sigma px,
    green-tinted, at 4 % x strength of their intensity."""
    if strength <= 0:
        return lin
    tint = torch.tensor(GHOST_TINT, device=lin.device).view(3, 1, 1)
    return lin + _wide_blur(_lights(lin).flip(-1, -2), sigma) * tint * (0.04 * strength)


def ccd_smear(lin, ratio, over, tint=(1.0, 0.85, 0.95)):
    """CCD vertical smear (Sony ICX252AQ datasheet): every row of a column gains
    ratio x over x the column's clipped fraction. `ratio` is the datasheet smear ratio 10^(Sm/20) (8.7e-5 for
    a still frame); `over` is how many times the light source exceeds the clip, which an 8-bit render no
    longer holds, so the caller supplies it (sun-class sources ~3e4, lamps ~30: only the sun streaks)."""
    if ratio <= 0 or over <= 0:
        return lin
    column = (luma(lin) >= 0.98).float().mean(dim=0)
    return lin + column.view(1, 1, -1) * (ratio * over) * torch.tensor(tint, device=lin.device).view(3, 1, 1)


def purple_fringe(lin, radius, strength, threshold=0.95):
    """A purple band of `radius` px around clipped areas, on the darker side only."""
    if strength <= 0:
        return lin
    y = luma(lin)
    clipped = (y >= threshold).float()
    band = (blur(clipped[None], radius)[0] - clipped).clamp(0.0, 1.0) * (y < 0.5)
    tint = torch.tensor(FRINGE_TINT, device=lin.device).view(3, 1, 1)
    return lin + strength * band * (1.0 - y).clamp_min(0.0) * tint


PROJECTIONS = ("rectilinear", "equidistant", "equisolid", "stereographic")


def projection_factor(r, projection, tan_half_diag):
    """Source radius / output radius (both normalised to the half diagonal) that remaps a rectilinear frame of
    half-diagonal field tan_half_diag = tan(theta_max) to a fisheye `projection` with the same field: the output
    radius is g(theta) / g(theta_max), g = theta (equidistant), 2 sin(theta / 2) (equisolid), 2 tan(theta / 2)
    (stereographic); the source radius tan(theta) / tan(theta_max). Corners stay, the centre is magnified, straight
    lines bow outward."""
    if projection == "rectilinear":
        return torch.ones_like(r)
    t_max = math.atan(tan_half_diag)
    if projection == "equidistant":
        theta = r * t_max
    elif projection == "equisolid":
        theta = 2.0 * torch.asin((r * math.sin(t_max / 2)).clamp(max=1.0))
    elif projection == "stereographic":
        theta = 2.0 * torch.atan(r * math.tan(t_max / 2))
    else:
        raise ValueError(f"optics.projection {projection!r} is not one of {', '.join(PROJECTIONS)}")
    return torch.tan(theta) / tan_half_diag / r.clamp_min(1e-6)


def kappa_factor(r, kappa, tan_half_diag):
    """Source radius / output radius for the one-parameter fisheye family r = tan(kappa theta) / kappa:
    kappa 1 is rectilinear, kappa -> 0 equidistant. The rectilinear render's half-diagonal angle
    theta_c = atan(tan_half_diag) stays at the corner: rho_max = tan(kappa theta_c) / kappa, theta =
    atan(kappa rho rho_max) / kappa, source = tan(theta) / tan(theta_c)."""
    t_c = math.atan(tan_half_diag)
    if kappa < 1e-3:
        theta = r * t_c
    else:
        theta = torch.atan(kappa * r * (math.tan(kappa * t_c) / kappa)) / kappa
    return torch.tan(theta) / tan_half_diag / r.clamp_min(1e-6)


def fit_kappa(fov_deg, tan_half_diag):
    """The kappa whose fisheye r = f tan(kappa theta) / kappa spans `fov_deg` diagonally on the half diagonal
    tan_half_diag x f (GoPro Wide: 156 deg at 15 mm-eq -> ~0.30), by bisection; kappa 1 is the rectilinear field."""
    half = math.radians(fov_deg) / 2
    if not math.atan(tan_half_diag) <= half < math.pi / 2 or tan_half_diag < half:
        raise ValueError(f"optics.fisheye_fov_deg {fov_deg} cannot be reached from a {2 * math.degrees(math.atan(tan_half_diag)):.0f} "
                         f"deg rectilinear field (the lens's focal_eq_mm); give a wider field below "
                         f"{2 * math.degrees(tan_half_diag):.0f} deg or 0")
    lo, hi = 1e-6, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if math.tan(mid * half) / mid < tan_half_diag:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def distort(lin, k, ca, projection="rectilinear", tan_half_diag=1.0, kappa=1.0):
    """Radial distortion, a fisheye `projection` (projection_factor) or the kappa fisheye family (kappa_factor,
    kappa < 1) and lateral CA in one bilinear resample per
    channel. Radius normalised to the half diagonal; each output pixel samples the source at r (1 + k r^2), so
    k > 0 is barrel (the physical sign; postfx's barrel_distortion samples the same way), scaled by 1 / (1 + k) for
    k > 0 so the corners stay in the frame; `ca` magnifies red by 1 + ca and shrinks blue by 1 - ca (postfx's
    chromatic_aberration)."""
    if kappa < 1 and projection != "rectilinear":
        raise ValueError(f"optics: a fisheye_kappa below 1 and the projection {projection!r} are two fisheyes; set "
                         "projection to rectilinear or fisheye_kappa to 1")
    if k == 0 and ca == 0 and projection == "rectilinear" and kappa >= 1:
        return lin
    h, w = lin.shape[-2:]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    norm = math.hypot(cx, cy)
    ys = (torch.arange(h, device=lin.device, dtype=torch.float32) - cy).view(-1, 1).expand(h, w)
    xs = (torch.arange(w, device=lin.device, dtype=torch.float32) - cx).view(1, -1).expand(h, w)
    r2 = (xs * xs + ys * ys) / (norm * norm)
    factor = 1.0 + k * r2
    if k > 0:
        factor = factor / (1.0 + k)
    r = torch.sqrt(r2)
    factor = factor * (kappa_factor(r, kappa, tan_half_diag) if kappa < 1 else projection_factor(r, projection,
                                                                                                 tan_half_diag))
    scales = torch.tensor([1.0 / (1.0 + ca), 1.0, 1.0 / (1.0 - ca)], device=lin.device).view(3, 1, 1)
    gx = (xs * factor).unsqueeze(0) * scales / max(cx, 0.5)
    gy = (ys * factor).unsqueeze(0) * scales / max(cy, 0.5)
    grid = torch.stack([gx, gy], dim=-1)
    out = F.grid_sample(lin.unsqueeze(1), grid, mode="bilinear", padding_mode="reflection", align_corners=True)
    return out[:, 0]


def vignette(lin, corner_ev, power=2.0):
    """Multiply by 2^(corner_ev r^power), r = 1 at the corner: the lens falloff (corner_ev < 0), or the
    camera's devignetting gain after the noise (corner_ev > 0, which raises the corner noise)."""
    if corner_ev == 0:
        return lin
    return lin * 2.0 ** (corner_ev * radius_grid(*lin.shape[-2:], lin.device) ** power)


def light_leak(lin, strength, edge, width, generator):
    """A warm leak from one edge ("left", "right", "top", "bottom"; "auto" picks one with the generator): a
    falloff of `width` x the frame size, broken up by a coarse random field, red at its far end to yellow at
    the edge, added (light on the film)."""
    if strength <= 0:
        return lin
    edges = ("left", "right", "top", "bottom")
    if edge == "auto":
        edge = edges[int(torch.randint(0, 4, (1,), generator=generator, device=generator.device))]
    if edge not in edges:
        raise ValueError(f"film.leak_edge {edge!r} is not one of auto, {', '.join(edges)}")
    h, w = lin.shape[-2:]
    size = w if edge in ("left", "right") else h
    t = torch.arange(size, device=lin.device, dtype=torch.float32) / max(size - 1, 1)
    if edge in ("right", "bottom"):
        t = 1.0 - t
    g = torch.exp(-t / max(width, 1e-3))
    g = g.view(1, -1).expand(h, w) if edge in ("left", "right") else g.view(-1, 1).expand(h, w)
    coarse = torch.rand((1, 1, 4, 4), generator=generator, device=generator.device).to(lin.device)
    g = g * (0.5 + F.interpolate(coarse, size=(h, w), mode="bicubic", align_corners=False)[0, 0].clamp(0, 1))
    tint = torch.stack([torch.ones_like(g), 0.35 + 0.45 * g, 0.1 + 0.3 * g * g])
    return lin + strength * g * tint


def shake_px(shake, shutter, stab_stops, focal_eq_mm, long_px):
    """Handheld blur length in px: angular shake `shake` (rad/s) x the shutter x the 35 mm-equivalent focal length,
    over 36 mm of frame width, divided by 2^stab_stops of stabilisation. 0.03 rad/s is the 1/focal rule: at
    t = 1 / focal_eq a 0.03 mm blur on 36 mm, the usual circle of confusion."""
    if not shake or not shutter:
        return 0.0
    return shake * shutter * focal_eq_mm / 36.0 * long_px / 2.0 ** stab_stops


POINT_LIGHT_FRAC = 0.006  # half the width of the largest "point" light, a fraction of the long side


def point_lights(lin, threshold=0.85):
    """(H, W) 0..1: near-clipped light sources narrower than POINT_LIGHT_FRAC x 2 of the frame (an opening removes
    larger bright areas: sky, a white wall), weighted up from `threshold` to 1."""
    h, w = lin.shape[-2:]
    bright = ((luma(lin) - threshold) / (1.0 - threshold)).clamp(0.0, 1.0)
    q = 4 if min(h, w) >= 256 else 1  # the opening at quarter size (max-pooled: a lamp survives), separable
    small = F.max_pool2d(bright[None, None], q, q, ceil_mode=True) if q > 1 else bright[None, None]
    r = max(1, int(round(POINT_LIGHT_FRAC * max(h, w) / q)))

    def dilate(x, r):
        x = F.max_pool2d(x, (1, 2 * r + 1), 1, (0, r))
        return F.max_pool2d(x, (2 * r + 1, 1), 1, (r, 0))

    opened = dilate(-dilate(-small, r), r)
    if q > 1:  # back to full size, grown by one cell so a large area's own rim is not taken for a lamp
        opened = dilate(F.interpolate(opened, size=(h, w), mode="nearest"), q)
    return (bright - opened[0, 0]).clamp(0.0, 1.0)


def motion_blur(lin, length, angle_deg):
    """Handheld shake: the mean of the frame shifted along a line of `length` px at `angle_deg`, edges
    replicated."""
    if length < 1:
        return lin
    taps = int(math.ceil(length)) + 1
    dx, dy = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    pad = int(math.ceil(length / 2)) + 1
    h, w = lin.shape[-2:]
    padded = F.pad(lin.unsqueeze(0), (pad, pad, pad, pad), mode="replicate")[0]
    out = torch.zeros_like(lin)
    for i in range(taps):
        s = (i / (taps - 1) - 0.5) * length
        ox, oy = pad + int(round(s * dx)), pad + int(round(s * dy))
        out += padded[:, oy:oy + h, ox:ox + w]
    return out / taps
