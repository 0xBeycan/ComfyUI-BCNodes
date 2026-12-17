"""The physical print and scan: the instant-film card around the picture window with
the rim shadow, rounded corners and the chemistry's marks (spread failure at the far edge, roller streaks), the
date back's seven-segment imprint, and dust specks. sRGB (3, H, W) frames; the frame changes the size of the
output."""

import torch

from .common import blur

# seven-segment glyphs: a top, b top right, c bottom right, d bottom, e bottom left, f top left, g middle
SEGMENTS = {"0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg", "5": "acdfg", "6": "acdefg",
            "7": "abc", "8": "abcdefg", "9": "abcdfg", "-": "g", " ": ""}
DATE_HEIGHT = 0.016  # digit height / picture height
DIPTYCH_STRIP = 0.025  # the black strip between two half frames on a scan / the pair's width


def _rounded(h, w, r, device):
    """(h, w) coverage of a rectangle with corners rounded to r px (anti-aliased, 1 inside)."""
    if r <= 0:
        return torch.ones((h, w), device=device)
    yy = torch.arange(h, device=device, dtype=torch.float32).view(-1, 1) + 0.5
    xx = torch.arange(w, device=device, dtype=torch.float32).view(1, -1) + 0.5
    dy = (r - torch.minimum(yy, h - yy)).clamp_min(0.0)
    dx = (r - torch.minimum(xx, w - xx)).clamp_min(0.0)
    return (r + 0.5 - torch.sqrt(dx * dx + dy * dy)).clamp(0.0, 1.0)


def instant_frame(x, window_mm, card_mm, offset_mm, paper, rim, spread, streaks, generator, window_radius_mm=0.0,
                  card_radius_mm=0.0, matte=(1.0, 1.0, 1.0)):
    """The picture centre-cropped to the window's aspect and pasted on a card of `card_mm` (w, h) at `offset_mm`
    (left, top), px per mm from the picture's width; `rim` darkens the picture toward the window edge (1 % of
    its width), `spread` (0..1) leaves an undeveloped, wavy band at the window's top edge (the narrow border, away from
    the reagent pod in the wide bottom one), `streaks` adds that
    many faint vertical roller marks. The window's corners are rounded to `window_radius_mm` (paper shows there),
    the card's to `card_radius_mm` with the `matte` colour (the scanner lid) outside them. Returns (3, card_h, card_w)."""
    _, h, w = x.shape
    ww, wh = window_mm
    if w / h > ww / wh:
        cw, ch = max(1, round(h * ww / wh)), h
    else:
        cw, ch = w, max(1, round(w * wh / ww))
    top, left = (h - ch) // 2, (w - cw) // 2
    pic = x[:, top:top + ch, left:left + cw]
    ppm = cw / ww
    yy = torch.arange(ch, device=x.device, dtype=torch.float32).view(-1, 1)
    xx = torch.arange(cw, device=x.device, dtype=torch.float32).view(1, -1)
    if rim > 0:
        d = torch.minimum(torch.minimum(yy, ch - 1 - yy), torch.minimum(xx, cw - 1 - xx))
        pic = pic * (1.0 - rim * torch.exp(-d / max(0.01 * cw, 1.0)))
    paper_t = torch.tensor(paper, device=x.device, dtype=torch.float32).view(3, 1, 1)
    if spread > 0:
        phase = torch.rand(2, generator=generator, device=generator.device).to(x.device) * 6.2832
        wave = 0.5 + 0.25 * torch.sin(xx / cw * 6.2832 * 2 + phase[0]) + 0.25 * torch.sin(xx / cw * 6.2832 * 5 + phase[1])
        band = spread * 0.12 * ch * wave
        undeveloped = ((band - yy) / max(0.01 * ch, 1.0)).clamp(0.0, 1.0)
        pic = pic + (paper_t * 0.97 - pic) * undeveloped
    for _ in range(int(streaks)):
        col = float(torch.rand(1, generator=generator, device=generator.device)) * cw
        width = 0.004 * cw + 1.0
        mark = torch.exp(-((xx - col) / width) ** 2) * 0.06
        pic = pic + (1.0 - pic) * mark
    card_w, card_h = max(cw, round(card_mm[0] * ppm)), max(ch, round(card_mm[1] * ppm))
    ox = min(max(0, round(offset_mm[0] * ppm)), card_w - cw)
    oy = min(max(0, round(offset_mm[1] * ppm)), card_h - ch)
    out = paper_t.expand(3, card_h, card_w).clone()
    out[:, oy:oy + ch, ox:ox + cw] = paper_t + (pic - paper_t) * _rounded(ch, cw, window_radius_mm * ppm, x.device)
    if card_radius_mm > 0:
        matte_t = torch.tensor(matte, device=x.device, dtype=torch.float32).view(3, 1, 1)
        out = matte_t + (out - matte_t) * _rounded(card_h, card_w, card_radius_mm * ppm, x.device)
    return out


def date_stamp(x, text, colour, glow):
    """A date back's imprint at the bottom right: seven-segment digits (and '-', ' ', "'", '.') of DATE_HEIGHT of the
    picture's height in `colour`, added as light (screen blend), softened by a 1 px Gaussian; `glow` adds the film's
    halation around them (orange [1.0, 0.45, 0.1] with a glow on film, plain digits on a compact).
    Drawn procedurally, no font."""
    if not text:
        return x
    bad = sorted(set(text) - set(SEGMENTS) - {"'", "."})
    if bad:
        raise ValueError(f"film.date: {''.join(bad)!r} cannot be drawn; use digits, space, '-', \"'\" and '.'")
    _, h, w = x.shape
    dh = max(7.0, DATE_HEIGHT * h)
    cell, stroke = 0.62 * dh, max(1.0, 0.13 * dh)
    widths = [0.3 * dh if c in "'." else cell for c in text]
    tw, th = int(sum(widths) + 2 * stroke), int(dh + 2 * stroke)
    yy = torch.arange(th, device=x.device, dtype=torch.float32).view(-1, 1)
    xx = torch.arange(tw, device=x.device, dtype=torch.float32).view(1, -1)
    m = torch.zeros((th, tw), device=x.device)

    def box(x0, y0, x1, y1):
        return ((xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)).float()

    left = stroke
    for c, cw in zip(text, widths):
        x0, x1, y0, ym, y1 = left, left + cell - 0.25 * dh, stroke, stroke + dh / 2, stroke + dh
        seg = {"a": box(x0, y0, x1, y0 + stroke), "d": box(x0, y1 - stroke, x1, y1),
               "g": box(x0, ym - stroke / 2, x1, ym + stroke / 2), "f": box(x0, y0, x0 + stroke, ym),
               "b": box(x1 - stroke, y0, x1, ym), "e": box(x0, ym, x0 + stroke, y1), "c": box(x1 - stroke, ym, x1, y1)}
        if c == "'":
            m = torch.maximum(m, box(left, y0, left + stroke, y0 + 0.3 * dh))
        elif c == ".":
            m = torch.maximum(m, box(left, y1 - stroke, left + stroke, y1))
        else:
            for s_ in SEGMENTS[c]:
                m = torch.maximum(m, seg[s_])
        left += cw
    m = blur(m[None], 1.0)[0]
    if glow > 0:
        m = (m + glow * 0.5 * blur(m[None], 0.25 * dh)[0]).clamp(0.0, 1.0)
    oy, ox = h - th - int(0.04 * h), w - tw - int(0.04 * w)
    if oy < 0 or ox < 0:
        raise ValueError(f"film.date {text!r} does not fit a {w} x {h} picture; shorten it")
    col = torch.tensor(colour, device=x.device, dtype=torch.float32).view(3, 1, 1)
    out = x.clone()
    region = out[:, oy:oy + th, ox:ox + tw]
    out[:, oy:oy + th, ox:ox + tw] = 1.0 - (1.0 - region) * (1.0 - col * m)
    return out


def dust(x, specks, size_px, generator):
    """`specks` bright dust specks (dark on the negative, so bright on the scan) of about `size_px` px."""
    if specks <= 0:
        return x
    _, h, w = x.shape
    field = torch.zeros((1, h, w), device=x.device)
    pos = torch.rand((int(specks), 2), generator=generator, device=generator.device).to(x.device)
    ys = (pos[:, 0] * (h - 1)).long()
    xs = (pos[:, 1] * (w - 1)).long()
    field[0, ys, xs] = 1.0
    spot = blur(field, max(size_px, 0.5))
    spot = (spot / spot.amax().clamp_min(1e-6)).clamp(0.0, 1.0)
    return x + (1.0 - x) * spot * 0.8


NEXT_FRAME_ZOOM = 1.08   # the stand-in second shot: a little tighter,
NEXT_FRAME_SHIFT = 0.04  # reframed sideways,
NEXT_FRAME_EV = 0.15     # and a touch brighter (a fixed-exposure camera meters nothing; the light changed slightly)


def next_frame(a):
    """`a` (3, H, W) as the next frame of the roll: the crop of 1 / NEXT_FRAME_ZOOM of it, shifted NEXT_FRAME_SHIFT of
    the width to the right, resized back to H x W (bilinear), NEXT_FRAME_EV brighter."""
    _, h, w = a.shape
    ch, cw = max(1, round(h / NEXT_FRAME_ZOOM)), max(1, round(w / NEXT_FRAME_ZOOM))
    top = (h - ch) // 2
    left = min(w - cw, (w - cw) // 2 + round(NEXT_FRAME_SHIFT * w))
    crop = a[:, top:top + ch, left:left + cw]
    out = torch.nn.functional.interpolate(crop[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    return (out * 2.0 ** NEXT_FRAME_EV).clamp(0.0, 1.0)


def diptych(a, b=None, strip=DIPTYCH_STRIP):
    """Two consecutive half-frame pictures as the lab scans them: side by side when they are
    portrait, stacked when landscape, on a black strip of `strip` x the pair's long side; `b` is the batch's next
    picture (cropped / padded to `a`'s size), or None: the stand-in for the next frame, `a` reframed as a second shot
    a moment later (NEXT_FRAME_ZOOM tighter, shifted NEXT_FRAME_SHIFT of the width, NEXT_FRAME_EV brighter), never a
    mirror (a flipped copy read as an upside-down print in the live UI test)."""
    _, h, w = a.shape
    if b is None:
        b = next_frame(a)
    elif b.shape != a.shape:
        bh, bw = b.shape[-2:]
        b = b[:, max(0, (bh - h) // 2):max(0, (bh - h) // 2) + h, max(0, (bw - w) // 2):max(0, (bw - w) // 2) + w]
        b = torch.nn.functional.pad(b, (0, w - b.shape[-1], 0, h - b.shape[-2]))
    if h >= w:
        gap = max(1, round(strip * 2 * w / (1 - strip)))
        out = torch.zeros((3, h, 2 * w + gap), device=a.device, dtype=a.dtype)
        out[:, :, :w], out[:, :, w + gap:] = a, b
    else:
        gap = max(1, round(strip * 2 * h / (1 - strip)))
        out = torch.zeros((3, 2 * h + gap, w), device=a.device, dtype=a.dtype)
        out[:, :h], out[:, h + gap:] = a, b
    return out
