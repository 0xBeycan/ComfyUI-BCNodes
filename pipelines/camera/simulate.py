"""The camera look: each frame of a batch as the chosen camera would have recorded it, in the physical order:

    scene -> exposure plan -> light (exposure shift, flash relight from depth, light leak) -> bokeh from depth ->
    lens (soft lens, shake, bloom, ghost, smear, fringe, distortion + CA, vignetting) -> sensor noise (linear,
    at the plan's ISO, frames merged, digital gain, devignetting gain) -> ISP (AWB, chroma NR, local tone map,
    sRGB, black clip, postfx colour look, luma NR, hue, residual grain, blotches, sharpening, digital vignette)
    -> film (dust, instant frame) -> encode (JPEG round trip)

Frames are read one at a time (libs/image.float_frame) and computed in float32 on `device`; the postfx look and
the encode run on the CPU."""

import logging
import math

import torch

from ...libs.camera import bokeh as lb
from ...libs.camera import film as lf
from ...libs.camera import isp as li
from ...libs.camera import noise as ln
from ...libs.camera import optics as lo
from ...libs.camera import scene as ls
from ...libs.camera.common import LUMA, luma
from ...libs.color import linear_to_srgb, srgb_to_linear
from ...libs.image import float_frame, output_dtype
from . import presets as pr
from .contract import ExposurePlan, SceneInfo

VIEWS = ("full frame", "100% crop")
LIGHT_CHOICES = ("auto",) + pr.LIGHTS
FLASH_CHOICES = ("auto", "on", "off")
SOFT_REF_PX = 1000.0  # soft lens, shake, fringe and dust sizes are px at a 1000 px long side


# --- scene and plan -------------------------------------------------------------------------------------

def analyse_frame(srgb):
    """SceneInfo of one (3, H, W) sRGB frame."""
    f = ls.features(srgb.clamp(0.0, 1.0))
    cls, ambient, margins = ls.classify(f)
    ev, shift = ls.blended_ev(f, ambient, margins)
    return SceneInfo(cls, ambient, ev, shift, f)


def _program(prog, ev, p, night_allowed):
    """(program result, night) at EV100 `ev`."""
    if prog == "phone":
        if night_allowed and p["night_mode"] and ev < p["ev_nm"]:
            return ls.night_mode(ev, p), True
        return ls.phone_program(ev, p), False
    if prog == "dslr":
        return ls.dslr_program(ev, p), False
    if prog == "fixed":
        return ls.fixed_program(ev, p), False
    raise ValueError(f"exposure.program {prog!r} is not one of phone, dslr, fixed")


def noise_ratio(r, ref, merge_frames):
    """How much noisier this capture is than the device's capture at its class's typical EV100 (EV_BASE): the
    shot-noise ratio sqrt(ISO 2^digital gain / frames) over the reference's, held to 0.5..2. The ISP tables are
    written for the typical capture; an ISO-adaptive ISP scales its NR and leaves more residue as the noise grows
    (a night-mode merge of more frames lowers it)."""
    def eff(x):
        return x["iso"] * 2.0 ** x["under_ev"] / x.get("frames", merge_frames)
    return min(max(math.sqrt(eff(r) / eff(ref)), 0.5), 2.0)


def plan_frame(scene, raw, light="auto", flash="auto"):
    """The ExposurePlan of one frame: `light` "auto" takes the scene's class, a class name forces it ("flash":
    treat the frame as flash-lit already); `flash` "auto" follows the preset's flash rule, "on" / "off" force it."""
    if light not in LIGHT_CHOICES:
        raise ValueError(f"Camera Look: light {light!r} is not one of {', '.join(LIGHT_CHOICES)}")
    if flash not in FLASH_CHOICES:
        raise ValueError(f"Camera Look: flash {flash!r} is not one of {', '.join(FLASH_CHOICES)}")
    ambient = scene.ambient if light in ("auto", "flash") else light
    ev, shift = (scene.ev100, scene.shift_ev) if ambient == scene.ambient else ls.scene_ev(scene.features, ambient)
    lit = scene.cls == "flash" if light == "auto" else light == "flash"
    pre = pr.resolve(raw, ambient, ambient)
    exp, geo = pre["exposure"], pre["geometry"]
    prog = exp["program"]
    p = dict(exp, f_number=geo["f_number"], focal_eq_mm=geo["focal_eq_mm"])
    r, night = _program(prog, ev, p, True)
    fires = not lit and (flash == "on" or (flash == "auto" and ls.flash_fires(exp["flash_rule"], ambient,
                                                                               r["under_ev"] > 0, night)))
    exposure_ev = exp["ev_bias"]
    if fires:
        # a fixed shutter still overexposes a bright ambient under fill flash (Instax in sun); the
        # dark side is the flash block's ambient_ev
        if prog == "fixed":
            exposure_ev += r["over_ev"] * exp["film_over_gain"]
        r, night = _program(prog, max(ev, pre["flash"]["subject_ev"]), p, False)
    else:
        exposure_ev += exp["darken_first"] * min(shift, 0.0)
        if prog == "fixed":
            exposure_ev += r["over_ev"] * exp["film_over_gain"] - r["under_ev"] * exp["film_under_gain"]
    taken = "flash" if fires or lit else ambient
    ratio = 1.0
    if not (fires or lit) and prog != "fixed" and pre["sensor"]["model"] == "bayer":
        ref, _ = _program(prog, ls.EV_BASE[ambient], p, True)
        ratio = noise_ratio(r, ref, exp["merge_frames"])
    return ExposurePlan(
        params=pr.resolve(raw, taken, ambient), scene=scene, ambient=ambient, iso=float(r["iso"]),
        shutter=r["shutter"], f_number=float(r.get("f_number", geo["f_number"])),
        frames=int(r.get("frames", 1 if fires else exp["merge_frames"])), flash=fires,
        under_ev=0.0 if prog == "fixed" else float(r["under_ev"]), exposure_ev=float(exposure_ev), noise_ratio=ratio)


# --- stages, one frame each ----------------------------------------------------------------------------

def _generator(device, seed, frame, stage):
    g = torch.Generator(device=device)
    g.manual_seed((int(seed) * 1000003 + frame * 16 + stage) % (2 ** 63))
    return g


def _ambient_rgb(plan, device):
    """The scene's estimated illuminant scaled to luma 1."""
    illum = torch.tensor(plan.scene.features["illuminant"], device=device).clamp_min(1e-4)
    return illum / (illum * torch.tensor(LUMA, device=device)).sum()


FLASH_KEY = 0.18  # linear: a flash exposes its subject's average to mid grey (TTL metering, a GN's 18 % card)


def flash_exposure_ev(plan):
    """The flash's exposure error on the subject: a manual flash (disposable) is right at range_m and
    gives 2 log2(range_m / subject_m) stops at the subject, through the film's over / under gains on a film camera;
    an auto (ttl) flash holds the subject inside its range and falls short beyond it."""
    fl, exp = plan.params["flash"], plan.params["exposure"]
    d = 2.0 * math.log2(fl["range_m"] / fl["subject_m"])
    if fl["mode"] == "ttl":
        return min(d, 0.0)
    if fl["mode"] != "manual":
        raise ValueError(f"flash.mode {fl['mode']!r} is not one of ttl, manual")
    if exp["program"] == "fixed":
        d *= exp["film_over_gain"] if d > 0 else exp["film_under_gain"]
    return d


def light_stage(lin, plan, depth, gen):
    """Exposure shift, flash relight (falloff and hard shadow from the depth) and
    light leak, in linear. Point light sources keep `optics.light_ev` stops of headroom over the render's clip: a
    darken-first shift or the flash's ambient cut leaves them at the clip while that headroom lasts, and up to one
    stop over it, so the sensor clips their cores to white per channel."""
    p = plan.params
    rendered, lights = lin, lo.point_lights(lin)
    lin = lin * 2.0 ** plan.exposure_ev
    if plan.flash:
        fl, g = p["flash"], p["geometry"]
        h, w = lin.shape[-2:]
        far = p["bokeh"]["d_far_m"]
        shadow = None
        if fl["shadow"] > 0 and fl["baseline_cm"] > 0:
            m = lo.metric_disparity(lo.depth_at(depth, h, w).clamp_min(0.0), fl["subject_m"], far)
            k_px = g["focal_eq_mm"] / 36.0 * max(h, w) * fl["baseline_cm"] / 100.0
            shadow = fl["shadow"] * lo.flash_shadow(m, k_px, fl["angle_deg"])
        lin = lo.flash_relight(lin, depth, fl["ambient_ev"], fl["flash_ev"] + flash_exposure_ev(plan), fl["falloff"],
                               fl["flatten"], fl["cos_n"], 21.63 / g["focal_eq_mm"], _ambient_rgb(plan, lin.device),
                               fl["subject_m"], far, shadow, FLASH_KEY * 2.0 ** plan.exposure_ev)
    ev = plan.exposure_ev + (p["flash"]["ambient_ev"] if plan.flash else 0.0)
    target = rendered * 2.0 ** max(min(p["optics"]["light_ev"] + ev, 1.0), ev)
    lin = lin + lights * (target - lin).clamp_min(0.0)
    fm = p["film"]
    return lo.light_leak(lin, fm["leak"], fm["leak_edge"], fm["leak_width"], gen)


REFINE_FRAC = 0.003  # the depth's guided-filter radius / the long side (~5 px at 2 MP) [estimate]


def bokeh_stage(lin, plan, depth, level):
    """Depth of field from relative inverse depth (near = 1) at the preset's level x `level`."""
    b, g = plan.params["bokeh"], plan.params["geometry"]
    amount = b["level"] * level
    if amount <= 0:
        return lin
    h, w = lin.shape[-2:]
    d = lb.robust_normalise(lo.depth_at(depth, h, w))
    d = lb.refine_depth(d, luma(lin.clamp(0.0, 1.0)).sqrt(), REFINE_FRAC * max(h, w))
    focus, dead = lb.auto_focus(d)
    b_inf_px = lb.thin_lens_blur_mm(g["focal_mm"], plan.f_number, b["focus_m"]) / g["sensor_long_mm"] * max(h, w)
    far = max(0.0, 1.0 - b["focus_m"] / b["d_far_m"])
    coc = lb.coc_radius(d, b_inf_px * amount, focus, dead, far, b["rmax_frac"] * max(h, w))
    # wide open the blades are retracted (a disc) and the barrel clips off-axis discs; stopping down undoes both
    stopped = plan.f_number > g["f_number"] * 1.05
    cat = b["cat_eye"] * (g["f_number"] / plan.f_number) ** 2 if stopped else b["cat_eye"]
    return lb.render(lin, coc, b["highlight_gain"], int(b["bands"]), int(b["blades"]),
                     b["blade_round"] if stopped else 1.0, cat)


# How far a clipped source exceeds the clip, by the ambient class (a still CCD frame streaks only
# for sun-class sources); shortcut: a scene-class constant, not measured per blob; upgrade if blob-level
# brightness estimates land in libs/camera/scene.
SMEAR_OVER_SUN = 3.0e4
SMEAR_OVER_LAMP = 30.0


def lens_stage(lin, plan, gen):
    """Soft lens, shake, bloom, ghost, CCD smear, purple fringe, distortion + projection + CA and vignetting, in
    linear. The handheld shake comes from the plan's shutter (per frame in night mode: the merge aligns the frames),
    in a random direction unless `motion_px` sets one."""
    o, g = plan.params["optics"], plan.params["geometry"]
    h, w = lin.shape[-2:]
    s = max(h, w) / SOFT_REF_PX
    lin = lo.soft_lens(lin, o["soft_center"] * s, o["soft_corner"] * s)
    shake = lo.shake_px(o["shake"], plan.shutter, o["stab_stops"], g["focal_eq_mm"], max(h, w))
    angle = o["motion_angle"] if o["motion_px"] > 0 else float(torch.rand(1, generator=gen, device=gen.device)) * 180.0
    lin = lo.motion_blur(lin, o["motion_px"] * s + shake, angle)
    lin = lo.point_bloom(lin, o["bloom_sigma"] * w, o["bloom"])
    lin = lo.ghost(lin, o["ghost_sigma"] * w, o["ghost"])
    lin = lo.ccd_smear(lin, o["smear"], SMEAR_OVER_SUN if plan.ambient == "day_sunny" else SMEAR_OVER_LAMP)
    lin = lo.purple_fringe(lin, o["fringe_radius_px"] * s, o["fringe"])
    tan_half = 21.63 / g["focal_eq_mm"]
    # the device's own diagonal field, when given, fits kappa (GoPro Wide 156 deg -> ~0.30)
    kappa = lo.fit_kappa(o["fisheye_fov_deg"], tan_half) if o["fisheye_fov_deg"] else o["fisheye_kappa"]
    lin = lo.distort(lin, o["distortion_k"], o["ca"], o["projection"], tan_half, kappa)
    return lo.vignette(lin, o["vignette_ev"])


def view_scale(plan, view, h, w):
    if view not in VIEWS:
        raise ValueError(f"Camera Look: view {view!r} is not one of {', '.join(VIEWS)}")
    b = plan.params["sensor"]["binning"]
    return 1.0 if view == "100% crop" else ln.view_scale(plan.params["geometry"]["sensor_mp"] / (b * b), h, w)


def sensor_stage(lin, plan, f, gen):
    """Sensor noise at the plan's ISO (a / N, b / N for N merged frames), the digital gain, then the camera's
    devignetting gain (kappa x the lens falloff, kappa halved by ISO 6400). Film presets pass through."""
    s, o = plan.params["sensor"], plan.params["optics"]
    if s["model"] == "film":
        return lin
    if s["model"] != "bayer":
        raise ValueError(f"sensor.model {s['model']!r} is not one of bayer, film")
    # binning n x n photosites into one output pixel: n^2 the full well, n the read noise (the reads summed; a
    # charge-binned sensor reads once: lower, by its datasheet). geometry.sensor_mp counts the photosites.
    n = s["binning"]
    a, b = ln.noise_ab(s["fwc"] * n * n, s["iso_base"], [[i, e * n] for i, e in s["read_noise"]], plan.iso)
    lin = ln.sensor_noise(lin.clamp(0.0, 1.0), a / plan.frames, b / plan.frames, f, s["row_frac"], gen, plan.under_ev)
    kappa = o["devignette"] * min(max(1.0 - 0.5 * math.log2(max(plan.iso, 1.0) / 800.0) / 3.0, 0.5), 1.0)
    return lo.vignette(lin, -kappa * o["vignette_ev"])


def isp_stage(lin, plan, f, gen, colour_look):
    """The in-camera processing of a linear frame; returns sRGB in [0, 1]. `colour_look(srgb, look)` applies the
    preset's colour look to a (3, H, W) sRGB frame."""
    p, k = plan.params["isp"], plan.noise_ratio
    h, w = lin.shape[-2:]
    illum = torch.tensor(plan.scene.features["illuminant"], device=lin.device).clamp_min(1e-4)
    # with the flash fired the camera balances for the flash (white), so the ambient cast stays
    gains = (1.0 / 3.0 / illum) ** (0.0 if plan.flash else p["awb_neut"])
    gains = gains / (gains * torch.tensor(LUMA, device=lin.device)).sum()
    lin = lin * gains.view(3, 1, 1)
    lin = li.chroma_nr(lin, min(1.0, p["nr_chroma"] * k), p["chroma_px"] / f)
    lin = li.local_tone_map(lin, p["ltm_shadow"], p["ltm_hl"], p["ltm_radius"] * min(h, w))
    srgb = linear_to_srgb(lin.clamp(max=1.0))
    srgb = li.black_clip(srgb, p["black_clip"])
    srgb = colour_look(srgb, plan.params["look"])
    srgb = li.luma_nr(srgb, p["nr_luma"] * k, p["smear_px"] / f)
    srgb = li.hue_boost(srgb, p["hue_sky"])
    srgb = li.residual_noise(srgb, p["res_luma"] * k, p["res_chroma"] * k, f, gen)
    srgb = li.blotch(srgb, p["blotch"] * k, p["blotch_px"] / f, gen)
    sigma, amount = li.sharpen_params(p["sharp_sig"], p["sharp_amt"], f)
    srgb = li.sharpen(srgb, amount, sigma, li.sharpen_params(p["sharp_sig"], p["halo_amt"], f)[1])
    if p["vign"] > 0:
        srgb = lo.vignette(srgb, math.log2(1.0 - p["vign"]))
    return srgb.clamp(0.0, 1.0)


def film_stage(srgb, plan, gen):
    """The date imprint, dust and the instant frame on an sRGB frame (the frame changes its size)."""
    fm = plan.params["film"]
    srgb = lf.date_stamp(srgb, fm["date"], fm["date_color"], fm["date_glow"])
    srgb = lf.dust(srgb, fm["dust"], fm["dust_px"] * max(srgb.shape[-2:]) / SOFT_REF_PX, gen)
    if fm["frame"]:
        # a landscape shot on a portrait print is the camera held sideways: frame it turned, then turn the card back
        ww, wh = fm["window_mm"]
        turn = srgb.shape[-1] > srgb.shape[-2] and ww < wh
        if turn:
            srgb = torch.rot90(srgb, 1, dims=(-2, -1))
        srgb = lf.instant_frame(srgb, fm["window_mm"], fm["card_mm"], fm["offset_mm"], fm["paper"], fm["rim"],
                                fm["spread"], fm["streaks"], gen, fm["window_radius_mm"], fm["card_radius_mm"],
                                fm["matte"])
        if turn:
            srgb = torch.rot90(srgb, -1, dims=(-2, -1))
    return srgb


def to_device_size(x, plan):
    """(frame, scale): `x` area-downscaled to the device's native long side `encode.resize_long_px` when it is larger
    (never enlarged; 0 = off). The chain does it right after the lens, so the sensor noise, the ISP
    and the file are at the device's own pixel size (view scale 1 for a VGA phone)."""
    long_px = plan.params["encode"]["resize_long_px"]
    if not long_px or max(x.shape[-2:]) <= long_px:
        return x, 1.0
    k = long_px / max(x.shape[-2:])
    size = (max(1, round(x.shape[-2] * k)), max(1, round(x.shape[-1] * k)))
    return torch.nn.functional.interpolate(x[None], size=size, mode="area")[0], k


def encode_stage(srgb, plan, scale=1.0):
    """The decoded sRGB frame of the device's file (at its native size: to_device_size again, a no-op when
    the lens stage did it); format "none" passes through. `encode.upscale_back` enlarges the decoded file by
    1 / `scale` (bicubic), the factor the chain took it down by, for display at the render's size."""
    from ...libs.camera import encode as le
    from ...libs.image import tensor_to_u8

    e = plan.params["encode"]
    srgb, k = to_device_size(srgb, plan)
    scale *= k
    if e["format"] == "none":
        return _upscale_back(srgb, e, scale)
    if e["format"] != "jpeg":
        raise ValueError(f"encode.format {e['format']!r} is not one of jpeg, none")
    dec = le.jpeg_roundtrip(tensor_to_u8(srgb.permute(1, 2, 0)), e["quality"], e["subsampling"])
    return _upscale_back(torch.from_numpy(dec).to(srgb.device).permute(2, 0, 1).float() / 255.0, e, scale)


def _upscale_back(x, e, scale):
    if not e["upscale_back"] or scale >= 1.0:
        return x
    size = (round(x.shape[-2] / scale), round(x.shape[-1] / scale))
    return torch.nn.functional.interpolate(x[None], size=size, mode="bicubic", align_corners=False)[0].clamp(0.0, 1.0)


# --- the batch ------------------------------------------------------------------------------------------

def _store(out, i, frame, image):
    if out is None:
        out = torch.empty((image.shape[0],) + tuple(frame.shape[1:]) + (3,), dtype=output_dtype(image))
    out[i].copy_(frame.permute(1, 2, 0).cpu())
    return out


def _warn_dark(i, plan):
    """A film camera's fixed exposure in the dark records next to nothing, as the real one: said once per frame."""
    if plan.params["exposure"]["program"] == "fixed" and not plan.flash and plan.exposure_ev <= -2.5:
        logging.warning("[BCNodes] Camera Look: frame %d comes out nearly black: %s has a fixed exposure, %.1f EV short "
                        "in this light. Set flash to on, or light to a brighter class.",
                        i, plan.params["label"], -plan.exposure_ev)


def simulate(image, camera, seed, device, estimate_depth, colour_look, strength=1.0, flash="auto", depth_of_field=1.0, light="auto",
             view="full frame", overrides=""):
    """The IMAGE batch through `camera` (presets.names). `strength` blends the ISP's output with the input before the
    film and encode stages (0 = only the frame and the file). `estimate_depth(frame)` gives the (H, W) relative inverse
    depth (near = 1) of one (1, H, W, 3) frame; it is called only for a frame whose flash fires or that gets bokeh. `colour_look(srgb, look, seed)`
    applies a preset's postfx look to one (3, H, W) sRGB frame (pipelines/postfx.camera_look)."""
    raw = pr.preset(camera, pr.parse_overrides(overrides))
    out, held = None, []  # held: half-frame pictures waiting for their neighbour on the strip
    for i in range(image.shape[0]):
        x = float_frame(image[i, ..., :3]).to(device=device, dtype=torch.float32).permute(2, 0, 1)
        p = plan_frame(analyse_frame(x), raw, light, flash)
        _warn_dark(i, p)
        depth = None
        if p.flash or p.params["bokeh"]["level"] * depth_of_field > 0:
            depth = estimate_depth(image[i:i + 1, ..., :3]).to(device=device, dtype=torch.float32)
        lin = light_stage(srgb_to_linear(x.clamp(0.0, 1.0)), p, depth, _generator(device, seed, i, 0))
        lin = bokeh_stage(lin, p, depth, depth_of_field)
        lin, k = to_device_size(lens_stage(lin, p, _generator(device, seed, i, 1)), p)
        f = view_scale(p, view, *lin.shape[-2:])
        lin = sensor_stage(lin, p, f, _generator(device, seed, i, 2))
        y = isp_stage(lin, p, f, _generator(device, seed, i, 3), lambda srgb, look: colour_look(srgb, look, seed + i))
        if strength != 1.0:
            x0 = to_device_size(x, p)[0]
            y = (x0 + strength * (y - x0)).clamp(0.0, 1.0)
        y = film_stage(y, p, _generator(device, seed, i, 4))
        if p.params["film"]["diptych"]:
            held.append((y, p))
            continue
        out = _store(out, i, encode_stage(y, p, k), image)
    for i, (y, p) in enumerate(held):
        mate = held[(i + 1) % len(held)][0] if len(held) > 1 else None
        out = _store(out, i, encode_stage(lf.diptych(y, mate), p), image)
    return out
