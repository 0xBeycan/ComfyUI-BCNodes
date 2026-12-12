"""Scene analysis without ML: classical statistics on a thumbnail, a rule cascade with point scores, the
scene EV100, the virtual auto-exposure and the flash rule.

Every threshold is an estimate, not calibrated on a measured photo set. scipy is imported inside the functions that label connected components."""

import math

import torch
import torch.nn.functional as F

from ..color import srgb_to_linear
from .common import blur, luma

# EV100 = EV_BASE + clamp(ALPHA * log2(Lav / LAV_REF), -EV_SPAN, +EV_SPAN) + extra
# night_lights 2.5 with the lit-area bonus capped at 1 EV: real night frames read +2.2 EV with 3.5 and a 3 EV cap
# (calibration 2026-12-06, the 6 real night frames classed night: bias +2.19 -> +0.07 EV)
EV_BASE = {"day_sunny": 15.0, "overcast": 12.5, "indoor": 6.5, "night_lights": 2.5, "very_dark": -0.5}
LAV_REF = {"day_sunny": 0.18, "overcast": 0.12, "indoor": 0.08, "night_lights": 0.03, "very_dark": 0.008}
EV_SPAN = {"day_sunny": 1.0, "overcast": 1.5, "indoor": 1.5, "night_lights": 2.0, "very_dark": 2.0}
ALPHA = 0.5  # the render's own brightness is trusted halfway: an over-bright AI night stays night
SHIFT_LIMIT = 2.5
SRGB_TO_XYZ = ((0.4124, 0.3576, 0.1805), (0.2126, 0.7152, 0.0722), (0.0193, 0.1192, 0.9505))


def mccamy_cct(rgb_lin):
    """Correlated colour temperature (K) of a linear sRGB triple (McCamy 1992), clamped to 1700-12000 K."""
    r, g, b = (max(float(c), 1e-8) for c in rgb_lin)
    x_, y_, z_ = (m[0] * r + m[1] * g + m[2] * b for m in SRGB_TO_XYZ)
    s = x_ + y_ + z_
    x, y = x_ / s, y_ / s
    if abs(0.1858 - y) < 1e-9:
        return 12000.0
    n = (x - 0.3320) / (0.1858 - y)
    return float(min(max(449.0 * n ** 3 + 3525.0 * n ** 2 + 6823.3 * n + 5520.33, 1700.0), 12000.0))


def _labels(mask):
    """Connected components of a (h, w) bool tensor: (label array, sizes per label from 1)."""
    import numpy as np
    from scipy import ndimage

    lab, n = ndimage.label(mask.cpu().numpy())
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    return lab, sizes, n


def _illuminant(lin, valid):
    """Per-channel median of four estimators over the valid pixels (gray-world, shades-of-gray p = 6, gray-edge
    sigma 1, white-patch at the 99th percentile), each normalised to sum 1."""
    px = lin[:, valid]
    if px.shape[1] < 16:
        return (1 / 3, 1 / 3, 1 / 3)
    edge = blur(lin, 1.0)
    gx = (edge[:, :, 1:] - edge[:, :, :-1]).abs().mean(dim=(1, 2))
    gy = (edge[:, 1:, :] - edge[:, :-1, :]).abs().mean(dim=(1, 2))
    estimates = torch.stack([px.mean(dim=1), px.pow(6).mean(dim=1).pow(1 / 6), gx + gy,
                             torch.quantile(px, 0.99, dim=1)])
    estimates = estimates / estimates.sum(dim=1, keepdim=True).clamp_min(1e-8)
    e = estimates.median(dim=0).values
    e = e / e.sum().clamp_min(1e-8)
    return tuple(float(v) for v in e)


def features(srgb, max_side=512):
    """Track E's feature set (F1-F15; the skin-texture cue left out: AI skin is smooth whatever the light) of one
    (3, H, W) sRGB frame, computed on an area thumbnail no longer than `max_side`, plus the studio-backdrop and window
    cues. Returns a dict of floats / strings."""
    h, w = srgb.shape[-2:]
    clip = float((srgb[:, ::2, ::2].amax(dim=0) >= 250 / 255).float().mean())
    k = max(1.0, max(h, w) / max_side)
    small = F.interpolate(srgb[None], size=(max(1, round(h / k)), max(1, round(w / k))), mode="area")[0] if k > 1 else srgb
    small = small.clamp(0, 1)
    lin = srgb_to_linear(small)
    y = luma(lin)
    th, tw = y.shape
    n = y.numel()
    q = torch.quantile(y.flatten(), torch.tensor([0.01, 0.05, 0.5, 0.95, 0.99, 0.999], device=y.device))
    p1, p5, p50, p95, p99, p999 = (float(v) for v in q)
    lav = float(torch.exp(torch.log(1e-4 + y).mean()))
    lo, hi = max(p1, 1e-4), max(p99, 1e-4)
    span = math.log2(hi) - math.log2(lo)
    key = (2 * math.log2(lav) - math.log2(lo) - math.log2(hi)) / span if span > 1e-6 else 0.0
    f = {"p1": p1, "p5": p5, "p50": p50, "p95": p95, "p99": p99, "p999": p999, "lav": lav, "key": key,
         "dr": math.log2(hi / lo), "clip": clip}

    # F6 light blobs and F7 lit-area fraction
    _, sizes, count = _labels(y > max(0.6, 16 * p50))
    keep = [i for i in range(1, count + 1) if 3 <= sizes[i] <= max(3, 0.003 * n)]
    f["n_blobs"] = float(len(keep))
    _, sizes_lit, _ = _labels(y > 4 * p50)
    f["lit_frac"] = float(sum(int(s) for s in sizes_lit[1:] if s > 0.003 * n)) / n

    # F8 sky: low-texture components that touch the top border, in the upper 55 %
    logy = torch.log(y + 0.01)
    gx = F.pad(logy[:, 1:] - logy[:, :-1], (0, 1))
    gy = F.pad(logy[1:, :] - logy[:-1, :], (0, 0, 0, 1))
    texture = blur(torch.sqrt(gx * gx + gy * gy)[None], 1.0)[0]
    rows = torch.arange(th, device=y.device).view(-1, 1).expand(th, tw)
    lab_sky, _, _ = _labels((texture < 0.08) & (rows < 0.55 * th))
    top = set(int(v) for v in lab_sky[0]) - {0}
    import numpy as np

    sky_mask = torch.from_numpy(np.isin(lab_sky, list(top))).to(y.device) if top else torch.zeros_like(y, dtype=torch.bool)
    sky_frac = float(sky_mask.float().mean())
    sat = (lin.amax(dim=0) - lin.amin(dim=0)) / (lin.amax(dim=0) + 1e-4)
    f["sky_frac"], f["sky_type"], f["r_sg"], f["sky_y"] = sky_frac, "none", 1.0, 0.0
    if sky_frac >= 0.05 and (~sky_mask).any():
        sky_rgb = small[:, sky_mask].mean(dim=1)
        rr, gg, bb = (float(c) for c in sky_rgb)
        total = rr + gg + bb + 1e-6
        sky_y = float(y[sky_mask].median())
        sky_sat = float(sat[sky_mask].median())
        ground = float(y[~sky_mask].median())
        f["sky_y"], f["r_sg"] = sky_y, sky_y / max(ground, 1e-4)
        if sky_y < 0.03 or (f["r_sg"] < 0.8 and sky_y < 0.15):
            f["sky_type"] = "night"
        elif bb / total >= 0.38 and sky_y >= 0.15:
            f["sky_type"] = "blue"
        elif rr / total >= 0.40 and sky_y >= 0.05:
            f["sky_type"] = "sunset"
        elif (sky_sat < 0.12 and sky_y >= 0.35) or clip > 0.5:
            f["sky_type"] = "white"
        else:
            f["sky_type"] = "other"
    # a studio backdrop: the smooth "sky" goes on down both sides at its own brightness, where a real sky meets ground
    lowtex = texture < 0.08
    side = torch.zeros_like(lowtex)
    side[int(0.55 * th):, : max(1, int(0.12 * tw))] = True
    side[int(0.55 * th):, tw - max(1, int(0.12 * tw)):] = True
    f["backdrop"] = 0.0
    if f["sky_type"] in ("white", "other", "blue") and side.any():
        same = (torch.log2(y.clamp_min(1e-4) / max(f["sky_y"], 1e-4)).abs() < 0.5) & lowtex
        f["backdrop"] = float(same[side].float().mean())
        if f["backdrop"] >= 0.6:
            f["sky_type"] = "backdrop"
    f["sky"] = f["sky_type"] != "none"

    # F9 illuminant, F10 saturation, F11 colourfulness
    valid = (y > 0.01) & (lin.amax(dim=0) < 0.95)
    illum = _illuminant(lin, valid)
    f["illuminant"] = illum
    f["cct"] = mccamy_cct(illum)
    f["gm"] = illum[1] / math.sqrt(max(illum[0] * illum[2], 1e-12))
    f["sat"] = float(sat.median())
    shadows = y < p50
    f["shadow_sat"] = float(sat[shadows].median()) if shadows.any() else f["sat"]
    s255 = small * 255
    rg = s255[0] - s255[1]
    yb = 0.5 * (s255[0] + s255[1]) - s255[2]
    f["colourfulness"] = float(torch.sqrt(rg.var(unbiased=False) + yb.var(unbiased=False))
                               + 0.3 * torch.sqrt(rg.mean() ** 2 + yb.mean() ** 2))

    # F13 radial falloff in stops (log2 Y = a + b r^2), F14 centre / edge
    r2 = _radius2(th, tw, y.device)
    fit = (y < max(p99, 1e-4)) & (y > 1e-4)
    if int(fit.sum()) > 8:
        xr, yr = r2[fit], torch.log2(y[fit])
        xm, ym = xr.mean(), yr.mean()
        f["b_radial"] = float(((xr - xm) * (yr - ym)).sum() / ((xr - xm) ** 2).sum().clamp_min(1e-8))
    else:
        f["b_radial"] = 0.0
    box = torch.zeros_like(y, dtype=torch.bool)
    box[th // 4: th - th // 4, tw // 4: tw - tw // 4] = True
    ring = ~box
    f["ce"] = float(y[box].mean() / y[ring].mean().clamp_min(1e-4)) if ring.any() else 1.0
    f["bg_dark"] = float(y[ring].median()) if ring.any() else p50
    f["cct_centre"] = mccamy_cct(lin[:, box].mean(dim=1))
    f["cct_edge"] = mccamy_cct(lin[:, ring].mean(dim=1)) if ring.any() else f["cct_centre"]
    f["top15"] = float(y[: max(1, int(0.15 * th))].mean())
    hl = y > p95
    sh = shadows & (y > 0.005)
    if hl.any() and sh.any():
        f["shadow_blue_shift"] = float(lin[2][sh].mean() / lin[0][sh].mean().clamp_min(1e-4)
                                       - lin[2][hl].mean() / lin[0][hl].mean().clamp_min(1e-4))
    else:
        f["shadow_blue_shift"] = 0.0

    # F15 skin, the fixed YCbCr box of Chai & Ngan (a rule, not a detector)
    cb = 128 - 0.168736 * s255[0] - 0.331264 * s255[1] + 0.5 * s255[2]
    cr = 128 + 0.5 * s255[0] - 0.418688 * s255[1] - 0.081312 * s255[2]
    skin = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
    f["skin_frac"] = float(skin.float().mean())
    # tiny clipped, colourless highlights on skin: a flash's speculars
    smax = small.amax(dim=0)
    spec = (smax >= 0.98) & ((smax - small.amin(dim=0)) / smax.clamp_min(1e-4) < 0.1)
    near_skin = F.max_pool2d(skin.float()[None, None], 5, 1, 2)[0, 0] > 0
    _, sizes_spec, count_spec = _labels(spec & near_skin)
    f["skin_spec"] = float(sum(1 for i in range(1, count_spec + 1) if sizes_spec[i] <= max(3, 0.001 * n)))
    # a window: a smooth bright region, daylight-coloured (indoor +1.5 EV)
    win = lowtex & (y > max(4 * p50, 0.2))
    f["window_frac"] = float(win.float().mean()) if win.any() and mccamy_cct(lin[:, win].mean(dim=1)) > 5500 else 0.0
    f["dr_ground"] = f["dr"] if not f["sky"] else (
        math.log2(max(float(torch.quantile(y[~sky_mask], 0.99)), 1e-4) / max(float(torch.quantile(y[~sky_mask], 0.01)), 1e-4))
        if (~sky_mask).sum() > 16 else f["dr"])
    return f


def _radius2(h, w, device):
    ys = (torch.arange(h, device=device, dtype=torch.float32) - (h - 1) / 2) / max((h - 1) / 2, 1)
    xs = (torch.arange(w, device=device, dtype=torch.float32) - (w - 1) / 2) / max((w - 1) / 2, 1)
    return (ys.view(-1, 1) ** 2 + xs.view(1, -1) ** 2) / 2.0


def classify(f):
    """Track E's cascade (flash, then night, then outdoor day, then indoor). Returns (class, ambient class,
    margins): `ambient` is the class without the flash; margins are the scores against their thresholds."""
    fp = 2 * (f["ce"] >= 2.5 and f["bg_dark"] < 0.02)
    fp += 1 * (f["b_radial"] <= -2.0)
    fp += 1 * (f["cct_centre"] >= 5000 and f["cct_edge"] <= 4000)
    fp += 1 * (f["skin_spec"] >= 1 and f["skin_frac"] > 0.03)
    nb = f["n_blobs"]
    npts = 2 * (f["sky"] and f["r_sg"] < 0.8)
    npts += 2 * (nb >= 3) + 1 * (1 <= nb <= 2)
    npts += 1 * (f["p50"] < 0.03)
    npts += 1 * (f["p999"] / max(f["p50"], 1e-4) > 40)
    npts += 1 * (f["shadow_sat"] < 0.15)
    npts += 1 * (f["top15"] < 0.5 * f["p50"])
    npts -= 2 * (f["sky"] and f["r_sg"] > 1.5 and f["sky_y"] > 0.3)
    npts -= 1 * (f["p50"] > 0.20)
    margins = {"night": npts - 4, "flash": fp - 3, "day": 0}
    if npts >= 4:
        cls = "very_dark" if (nb == 0 and f["lit_frac"] < 0.01 and f["p99"] < 0.25) else "night_lights"
    else:
        cls = _not_night(f, margins)
    return ("flash" if fp >= 3 else cls), cls, margins


def _daylight_sky(f):
    return f["sky_type"] in ("blue", "sunset") or (f["sky_type"] == "white" and f["cct"] >= 5000) \
        or (f["sky_type"] == "other" and f["cct"] >= 5500)


def _not_night(f, margins):
    """The cascade past the night rule (very dark, outdoor day, indoor); sets margins["day"]."""
    # only a daylight sky is outdoor evidence: a smooth bright wall or ceiling at the top under a warm cast is the
    # sky detector's indoor false positive, while a pale daylight sky can miss the "blue" share (real-image test,
    # 2026-12-05: lamp-lit rooms 3557 / 4825 K, a sunny beach's pale sky "other" at 6265 K)
    if f["p99"] < 0.08 and f["p50"] < 0.005:
        return "very_dark"
    if (_daylight_sky(f) and f["r_sg"] >= 1.2) or (not f["sky"] and 5000 <= f["cct"] <= 8000
                                                 and f["colourfulness"] >= 33 and f["dr"] >= 6):
        sp = 2 * (f["sky_type"] == "blue") + (f["dr_ground"] >= 6) + (f["shadow_blue_shift"] >= 0.1) \
            + (0.005 <= f["clip"] <= 0.10) + (f["colourfulness"] >= 40)
        op = 2 * (f["sky_type"] == "white") + (f["dr_ground"] <= 5) + (f["colourfulness"] < 30)
        margins["day"] = sp - op - 1
        return "day_sunny" if sp >= op + 1 else "overcast"
    return "indoor"


def _weight(margin):
    """The share of a rule's own class at its margin (the class holds from margin 0): margins -1 / 0 mix the two
    classes 1/3 / 2/3, farther out one class alone."""
    return min(1.0, max(0.0, (margin + 0.5) / 3.0 + 0.5))


def blended_ev(f, ambient, margins):
    """(EV100, shift_ev) of the cascade's `ambient`, mixed with the neighbouring class's where the decision is close
    (research 3.4: a margin within 1 blends the two class EVs instead of a 3-8 stop switch). An outdoor-day call
    without a daylight sky (the colour path) is half indoor: real AWB-neutral indoor frames take that path
    (calibration 2026-12-06: 10 of 32 indoor / overcast frames called day; EV MAE 2.88 -> 2.68)."""
    def mix(a, b, w):
        return tuple(w * x + (1.0 - w) * y for x, y in zip(a, b))
    night = ambient in ("night_lights", "very_dark")
    ev = scene_ev(f, ambient)
    if ambient in ("day_sunny", "overcast"):
        ev = mix(scene_ev(f, "day_sunny"), scene_ev(f, "overcast"), _weight(margins["day"]))
        if not (_daylight_sky(f) and f["r_sg"] >= 1.2):
            ev = mix(ev, scene_ev(f, "indoor"), 0.5)
    if margins["night"] in (-1, 0):
        if night:
            rest = dict(margins, night=-9)
            ev = mix(ev, blended_ev(f, _not_night(f, rest), rest), _weight(margins["night"]))
        else:
            ev = mix(scene_ev(f, "night_lights"), ev, _weight(margins["night"]))
    return ev


def scene_ev(f, ambient):
    """(EV100, shift_ev) of the ambient class: the class base moved by half the render's
    log-average brightness, clamped; shift_ev is the darken-first correction that brings the render to the
    class's own brightness (negative for an over-bright night), clamped to +-2.5 EV."""
    offset = math.log2(max(f["lav"], 1e-6) / LAV_REF[ambient])
    ev = EV_BASE[ambient] + max(-EV_SPAN[ambient], min(EV_SPAN[ambient], ALPHA * offset))
    if ambient == "day_sunny" and f["p50"] > 0.35 and f["sat"] < 0.1:
        ev += 1.0
    elif ambient == "overcast" and f["sky_type"] == "sunset":
        ev -= 1.5
    elif ambient == "indoor" and f["window_frac"] > 0.05:
        ev += 1.5
    elif ambient == "night_lights":
        ev += min(1.0, math.log2(1 + 20 * f["lit_frac"]))
    elif ambient == "very_dark" and f["n_blobs"] == 0 and f["sky"]:
        ev -= 1.5
    shift = max(-SHIFT_LIMIT, min(SHIFT_LIMIT, -(1 - ALPHA) * offset))
    return ev, shift


def phone_program(ev100, p):
    """HDR+-style program: shutter to t1 at the base ISO, then gain to 4x, then both in log space
    to (t_max, iso_max); under_ev is what is left, the ISP's digital gain. `p` holds f_number, iso_min, t1,
    t_max, iso_max, t_min."""
    x = 100.0 * p["f_number"] ** 2 * 2.0 ** (-ev100)  # ISO-seconds t*S at the target brightness
    s0, t1 = p["iso_min"], p["t1"]
    s1 = 4 * s0
    if x <= s0 * t1:
        return {"iso": s0, "shutter": max(x / s0, p["t_min"]), "under_ev": 0.0}
    if x <= s1 * t1:
        return {"iso": x / t1, "shutter": t1, "under_ev": 0.0}
    top = p["t_max"] * p["iso_max"]
    u = min(1.0, math.log(x / (t1 * s1)) / math.log(top / (t1 * s1)))
    return {"iso": s1 * (p["iso_max"] / s1) ** u, "shutter": t1 * (p["t_max"] / t1) ** u,
            "under_ev": max(0.0, math.log2(x / top))}


def night_mode(ev100, p):
    """Multi-frame night capture: per-frame time capped (333 ms handheld on Pixel), frames
    2..frames_max, per-frame ISO; iso_eq is the single-frame ISO of the same noise after the merge."""
    x = 100.0 * p["f_number"] ** 2 * 2.0 ** (-ev100)
    t_f = min(p["night_t_frame"], x / p["night_iso_cap"])
    frames = int(min(max(math.ceil(x / (t_f * p["night_iso_cap"])), 2), p["night_frames_max"]))
    iso_f = x / (frames * t_f)
    under = max(0.0, math.log2(iso_f / p["iso_max"]))
    iso_f = min(iso_f, p["iso_max"])
    return {"iso": iso_f, "shutter": t_f, "frames": frames, "iso_eq": iso_f / frames, "under_ev": under}


def dslr_program(ev100, p):
    """P mode + Auto ISO: wide open up to 1/60 s, then half the extra EV to the aperture
    (`aperture_priority`: always wide open, the shutter takes it all); the shutter held at 1/(focal x crop) by raising
    ISO to iso_max, below that the shutter falls."""
    av_open = 2 * math.log2(p["f_number"])
    av_max = 2 * math.log2(p["f_number_max"])
    iso = p["iso_min"]
    e = ev100 + math.log2(iso / 100)
    if p["aperture_priority"] or e <= av_open + 6:
        av = av_open
    else:
        av = min(av_open + (e - av_open - 6) / 2, av_max)
    tv = e - av
    tv_min = math.log2(p["focal_eq_mm"])
    if tv < tv_min:
        iso = min(iso * 2 ** (tv_min - tv), p["iso_max"])
        tv = ev100 + math.log2(iso / 100) - av
    return {"iso": iso, "shutter": 2.0 ** (-tv), "f_number": math.sqrt(2.0 ** av), "under_ev": 0.0}


def fixed_program(ev100, p):
    """A film camera with an exposure range [ev_lo, ev_hi] (EV100 at the film's speed; one value for a
    fixed-exposure disposable): over_ev / under_ev are the distance outside it."""
    return {"iso": p["iso_min"], "shutter": None, "under_ev": max(0.0, p["ev_lo"] - ev100),
            "over_ev": max(0.0, ev100 - p["ev_hi"])}


def flash_fires(rule, ambient, ran_out, night):
    """Whether the flash fires under a device's rule: "never", "always", "dark_classes" (indoor,
    night_lights, very_dark), "very_dark" (a camera without a built-in flash whose accessory flash is assumed only
    where the frame would be black: SX-70 Flashbar, Holga hot shoe), "auto" (AE ran out of range in a non-day scene) or "auto_no_night" (as auto, but
    a night-mode capture keeps the flash off, Apple's rule)."""
    if rule == "never":
        return False
    if rule == "always":
        return True
    if rule == "dark_classes":
        return ambient in ("indoor", "night_lights", "very_dark")
    if rule == "very_dark":
        return ambient == "very_dark"
    day = ambient in ("day_sunny", "overcast")
    if rule == "auto":
        return ran_out and not day
    if rule == "auto_no_night":
        return ran_out and not night and not day
    raise ValueError(f"exposure.flash_rule {rule!r} is not one of never, always, dark_classes, very_dark, auto, "
                     "auto_no_night")
