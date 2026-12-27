"""The camera look over an IMAGE batch, in two passes:

    measure (each frame: EV100, darken shift, illuminant, cut signature; numbers only) -> shots (cuts; a shot of one
    frame is a still, of more a clip) -> per shot: the light held at its median EV, the white balance smoothed
    -> each frame: clean -> look (white balance, night darken, local tone map, NR, contrast, black point,
    saturation, sharpening; blended by strength) -> noise (a still's grain, a clip's drifting grain) -> a still's
    JPEG file

Frames are read one at a time (libs/image.float_frame), computed in float32 on `device` and written into one
preallocated output of the input's dtype; the JPEG runs on the CPU. Working memory holds one frame's tensors and a
clip's previous noise fields, whatever the frame count."""

import logging
import math
from dataclasses import dataclass

import torch

from ...libs.camera import isp
from ...libs.camera import noise as ln
from ...libs.camera import scene
from ...libs.color import linear_to_srgb, srgb_to_linear
from ...libs.image import float_frame, output_dtype
from . import presets as pr

BATCH_MODES = ("auto", "video", "images")
LIGHT_CHOICES = ("auto",) + tuple(pr.LIGHTS)
BATCH_SEEDS = ("fixed", "increment")
AWB_SIGMA_FRAMES = 12.0  # the white balance follows a clip's colour smoothed over ~0.5 s at 24 fps [estimate]


@dataclass
class Shot:
    start: int
    stop: int
    ev: float              # the held scene EV100
    shift: float           # the held night darken shift (stops, <= 0 darkens)
    illuminants: list      # per frame, smoothed

    @property
    def clip(self):
        return self.stop - self.start > 1


def _frame(image, i, device):
    return float_frame(image[i, ..., :3]).to(device=device, dtype=torch.float32).permute(2, 0, 1)


def measure(image, device, light, batch):
    """Per frame (ev, shift, illuminant) and the cut flags, from pass 1. A forced `light` replaces the EV (and leaves
    no darken shift)."""
    readings, cuts, previous = [], [], None
    for i in range(image.shape[0]):
        x = _frame(image, i, device)
        ev, shift, illum = scene.measure(x)
        if light != "auto":
            ev, shift = pr.LIGHTS[light], 0.0
        readings.append((ev, shift, illum))
        signature = scene.cut_signature(x) if batch == "auto" else None
        cuts.append(i == 0 or batch == "images" or (batch == "auto" and scene.is_cut(previous, signature)))
        previous = signature
    return readings, cuts


def _median(values):
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _smooth(illuminants, sigma):
    """Zero-phase Gaussian over a shot's illuminants (each renormalised to sum 1)."""
    n = len(illuminants)
    if n == 1:
        return list(illuminants)
    radius = int(3 * sigma)
    out = []
    for i in range(n):
        acc, total = [0.0, 0.0, 0.0], 0.0
        for j in range(max(0, i - radius), min(n, i + radius + 1)):
            w = math.exp(-0.5 * ((j - i) / sigma) ** 2)
            total += w
            acc = [a + w * c for a, c in zip(acc, illuminants[j])]
        s = sum(acc)
        out.append(tuple(a / s for a in acc) if total > 0 and s > 0 else illuminants[i])
    return out


def shots(readings, cuts):
    """The batch's shots: the light held at the median EV and darken shift, the white balance smoothed."""
    starts = [i for i, c in enumerate(cuts) if c] + [len(cuts)]
    out = []
    for a, b in zip(starts, starts[1:]):
        part = readings[a:b]
        out.append(Shot(a, b, _median([r[0] for r in part]), _median([r[1] for r in part]),
                        _smooth([r[2] for r in part], AWB_SIGMA_FRAMES)))
    return out


def style(x, p, illuminant, shift, f):
    """The look of one sRGB frame with the resolved preset `p`, at view scale f; returns sRGB (unclipped)."""
    awb, tone, nr, sh = p["awb"], p["tone"], p["nr"], p["sharpen"]
    lin = srgb_to_linear(x.clamp(0.0, 1.0))
    lin = isp.white_balance(lin, illuminant, awb["neutralise"], awb["temp"], awb["tint"])
    darken = p["exposure"]["night_darken"] * min(shift, 0.0)
    if darken:
        lin = lin * 2.0 ** darken
    lin = isp.local_tone_map(lin, tone["ltm_shadow"], tone["ltm_highlight"], tone["ltm_radius"] * min(x.shape[-2:]))
    y = linear_to_srgb(lin.clamp(0.0, 1.0))
    y = isp.chroma_nr(y, nr["chroma"], nr["chroma_px"] / f)
    y = isp.luma_nr(y, nr["luma"], nr["luma_px"] / f)
    y = isp.contrast_curve(y, tone["contrast"])
    y = isp.black_clip(y, tone["black_point"])
    y = isp.saturate(y, tone["saturation"], tone["vibrance"])
    sigma, amount = isp.sharpen_params(sh["sigma_px"], sh["amount"], f)
    return isp.sharpen(y, amount, sigma, isp.sharpen_params(sh["sigma_px"], sh["halo"], f)[1])


def _generator(device, seed, frame):
    g = torch.Generator(device=device)
    g.manual_seed((int(seed) * 1000003 + frame) % (2 ** 63))
    return g


def _encode(y, e):
    from ...libs.camera import encode as le
    from ...libs.image import tensor_to_u8

    if e["format"] == "none":
        return y
    if e["format"] != "jpeg":
        raise ValueError(f"Camera Look: encode.format {e['format']!r} is not one of jpeg, none")
    dec = le.jpeg_roundtrip(tensor_to_u8(y.clamp(0.0, 1.0).permute(1, 2, 0)), e["quality"], e["subsampling"])
    return torch.from_numpy(dec).to(y.device).permute(2, 0, 1).float() / 255.0


def _check(camera, batch, light, batch_seed):
    for value, choices, what in ((camera, pr.names(), "camera"), (batch, BATCH_MODES, "batch"),
                                 (light, LIGHT_CHOICES, "light"), (batch_seed, BATCH_SEEDS, "batch_seed")):
        if value not in choices:
            raise ValueError(f"Camera Look: {what} {value!r} is not one of {', '.join(choices)}")


def _device_frame(y, p, shot, k, i, strength, noise, seed, batch_seed, video, device):
    """One clean frame `y` (index `i`, the shot's `k`-th) through the device: look, noise, a still's file."""
    h, w = y.shape[-2:]
    f = ln.view_scale(p["device"]["video_mp" if shot.clip else "output_mp"], h, w)
    if strength > 0:
        y = y + strength * (style(y, p, shot.illuminants[k], shot.shift, f) - y)
    if noise > 0:
        n = p["noise"]
        fields = ln.draw(h, w, n["grain_px"], n["blotch_px"], f,
                         _generator(device, seed, 0 if batch_seed == "fixed" else i), device)
        if video is not None and batch_seed == "increment":
            fields = video.step(fields)
        y = ln.apply(y, fields, n["luma_dn"], n["chroma_ratio"], n["blotch_dn"], n["grain_px"], f, noise)
    if strength > 0 and not shot.clip:
        y = _encode(y, p["encode"])
    return y


def camera_look(image, camera, strength, clean, noise, seed, batch_seed="increment", light="auto", batch="auto",
                config="", device=torch.device("cpu")):
    """The IMAGE batch through `camera` (presets.names()). Returns `image` itself when nothing would change it:
    (`camera` none, or `strength` and `noise` 0) and `clean` 0. With `camera` none only clean runs."""
    _check(camera, batch, light, batch_seed)
    if camera == pr.NONE:
        strength = noise = 0.0
    if strength <= 0 and noise <= 0 and clean <= 0:
        return image
    out = torch.empty((*image.shape[:3], 3), dtype=output_dtype(image))
    if camera == pr.NONE:
        for i in range(image.shape[0]):
            out[i].copy_(isp.clean(_frame(image, i, device), clean).clamp(0.0, 1.0).permute(1, 2, 0).cpu())
        return out
    raw = pr.preset(camera, pr.parse_overrides(config))
    for shot in shots(*measure(image, device, light, batch)):
        p = pr.at_ev(raw, shot.ev, shot.clip)
        video = ln.VideoNoise(p["noise"]["rho"]) if shot.clip else None
        logging.debug("[BCNodes] Camera Look: frames %d-%d, %s at EV %.1f", shot.start, shot.stop - 1,
                      "clip" if shot.clip else "still", shot.ev)
        for k, i in enumerate(range(shot.start, shot.stop)):
            y = _device_frame(isp.clean(_frame(image, i, device), clean), p, shot, k, i, strength, noise, seed,
                              batch_seed, video, device)
            out[i].copy_(y.clamp(0.0, 1.0).permute(1, 2, 0).cpu())
    return out
