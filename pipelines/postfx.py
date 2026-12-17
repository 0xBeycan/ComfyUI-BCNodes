"""The postfx adapter behind the PostFx nodes: the `postfx` package guard, the catalogs that
fill their dropdowns, the pack's luts/ folder, the look builders, the apply flow, the contact
sheet and the IMAGE / MASK <-> postfx numpy bridge. `postfx` (and cv2, which it brings) is
imported inside the functions that use it.

postfx loads any existing file a theme or condition name points to, lists any folder a sheet
category names and reads any file a look's LUT names. A workflow chooses all of them: ComfyUI
checks a widget's value against its list only when it is typed in (a link, a String primitive
through Any Switch, brings any string), and passes a JSON literal on a POSTFX_LOOK input through
as the look. So each name is checked against its list (listed) and a look's LUT where it is read
(check_lut), before postfx touches a file.

postfx works on float32 numpy frames: each frame is read as float32 (a half-precision one through
libs/image.float_frame) when its turn comes, and each result is clipped into one preallocated
output, in the input's dtype when that is half precision, float32 otherwise.
"""

import copy
import logging
import os
import tempfile
import uuid

import numpy as np
import torch

from ..libs.files import check_in_roots, comfy_path, comfy_roots
from ..libs.image import float_frame, output_dtype
from ..libs.resize import is_placeholder

# Users drop their own .cube files here (listed by PostFx LUT). Kept out of
# git by .gitignore; see luts/README.md.
LUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "luts")
SHEET_CATEGORIES = ("signature", "experimental", "all")  # PostFx Signature Sheet's category list


def postfx_package():
    try:
        import postfx
    except ImportError as exc:
        raise ImportError("the PostFx nodes need the `postfx` package: uv pip install 'postfx>=1.2.0'") from exc
    return postfx


# --- Catalogs (populate dropdowns) ----------------------------------------

def theme_names():
    """'category/stem' labels for every built-in theme, in postfx's list_themes
    order (postfx 1.1.0: grain -> signature -> luts -> experimental)."""
    return [f"{cat}/{stem}" if cat else stem for stem, _desc, cat in postfx_package().list_themes()]


def theme_stem(name):
    """Dropdown label -> theme stem accepted by load_theme. The label of a theme
    without a category is its stem and passes through unchanged."""
    return name.rsplit("/", 1)[-1]


def default_theme(names):
    """portra_400 when present, else the first entry."""
    for name in names:
        if theme_stem(name).endswith("portra_400"):
            return name
    return names[0]


def condition_names():
    """All condition names, ordered by increasing texture intensity."""
    return [name for name, _desc in postfx_package().list_conditions()]


def lut_files():
    """`.cube` file names sitting in luts/, sorted."""
    if not os.path.isdir(LUTS_DIR):
        return []
    return sorted(f for f in os.listdir(LUTS_DIR) if f.lower().endswith(".cube"))


def neutral_look():
    """A full, valid look with every op at its no-op default."""
    return postfx_package().resolve_theme({})


def merge_look(base, overrides):
    """Deep-merge `overrides` (partial op blocks) onto a base look dict."""
    from postfx.theme import _deep_merge
    return _deep_merge(base, overrides)


def _base_look(look):
    """A deep copy of the incoming look, or a neutral look when none is connected."""
    return copy.deepcopy(look) if look is not None else neutral_look()


def listed(value, names, what):
    """`value` when it is one of `names`, the list its widget shows; else a ValueError naming it (`what`: the node and
    the widget, "PostFx Apply: theme") and the list. A linked value is checked too: ComfyUI checks only a typed one,
    and postfx loads the file or lists the folder any other name points to."""
    if value not in names:
        raise ValueError(f"{what} {value!r} is not in its list ({', '.join(names)}). Pick one of them; a value that "
                         "comes over a link must be one of them too.")
    return value


def builtin_theme(theme, node):
    """The built-in theme a `theme` label of theme_names() names, as a look (postfx.load_theme)."""
    return postfx_package().load_theme(theme_stem(listed(theme, theme_names(), f"{node}: theme")))


def check_lut(path, what):
    """The .cube file a look names, `path` (`what`: the node and where the path comes from), as the pack reads it
    (libs/files.comfy_path: a relative path under ComfyUI's base directory), when a LUT is read from there: a .cube
    file of luts/ that lut_files() lists (a link the host put there followed, as the lut dropdown follows it), or a
    file inside luts/, ComfyUI's own folders (libs/files.comfy_roots) or postfx's themes (the LUTs of its own themes,
    luts/punch_overlay), as the file system resolves it (check_in_roots). Else a ValueError naming it as given (a
    relative one under the base directory), before the file is touched; a path that is not a string (a file number
    opens a descriptor) too."""
    if not isinstance(path, str):
        raise ValueError(f"{what} {path!r} is not a path: a look names its .cube file by its path.")
    path = comfy_path(path)
    if os.path.abspath(path) in {os.path.join(LUTS_DIR, name) for name in lut_files()}:
        return path
    from postfx.theme import THEMES_DIR

    roots = [*comfy_roots(), LUTS_DIR, THEMES_DIR]
    return check_in_roots(path, roots, f"{what} {path!r} is outside the folders a LUT is read from ({', '.join(roots)}). "
                                       "Put the .cube file into the pack's luts/ folder (PostFx LUT's lut list shows "
                                       "it) or under ComfyUI's folder, and name it there.")


# --- Tensor <-> numpy bridge ----------------------------------------------

def np_frame(image, i):
    """Frame i of an IMAGE as a float32 contiguous numpy array: a float32 frame's own memory, a half one
    read through float_frame, any other converted."""
    return np.ascontiguousarray(float_frame(image[i].detach().cpu()).numpy(), dtype=np.float32)


def clipped_into(out, i, frame):
    """`frame` (a float32 numpy result) clipped to 0..1 into out[i]: straight into a float32 output,
    through itself (it is the caller's own result) into any other."""
    if out.dtype == torch.float32:
        np.clip(frame, 0.0, 1.0, out=out[i].numpy())
    else:
        out[i] = torch.from_numpy(np.clip(frame, 0.0, 1.0, out=frame))


def mask_frames(mask, count, hw):
    """MASK (B, H, W) or (H, W) -> `count` float32 (H, W) arrays resized to
    `hw` and clamped, made one at a time as they are read (no copy of the
    batch; a half-precision mask converted a frame at a time). A single mask
    broadcasts to every frame; a shorter batch reuses its last mask."""
    import cv2
    m = mask.detach().cpu()
    if m.ndim == 2:
        m = m[None]
    h, w = hw
    for i in range(count):
        mm = float_frame(m[min(i, m.shape[0] - 1)]).numpy().astype(np.float32, copy=False)
        if mm.shape != (h, w):
            mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_LINEAR)
        yield np.clip(mm, 0.0, 1.0)


# --- Looks and flows ------------------------------------------------------

def apply_look(image, theme, condition, strength, seed, batch_seed, look, mask):
    """IMAGE batch -> (IMAGE,) with the look (or the built-in theme) applied per frame,
    blended through the mask when one is set (core's mask semantics: a mask that selects
    nothing applies the look nowhere). The theme and condition are of their lists (listed), and
    the look's LUT, which postfx.process opens, is checked first (check_lut): the look may be an
    API prompt's literal. postfx gets a copy of the look with the file check_lut checked."""
    postfx = postfx_package()
    look_cfg = look if look is not None else builtin_theme(theme, "PostFx Apply")
    lut = look_cfg.get("lut") if isinstance(look_cfg, dict) else None
    if isinstance(lut, dict) and lut.get("file"):
        look_cfg = {**look_cfg, "lut": {**lut, "file": check_lut(lut["file"], "PostFx Apply: the look's LUT")}}
    cond_cfg = postfx.get_condition(listed(condition, condition_names(), "PostFx Apply: condition"))

    count, h, w = image.shape[:3]
    # LoadImage's stand-in for "no mask" (a zero 64x64 mask on an image of another size, for an image without
    # alpha) is no mask: the whole image. Any other all-zero mask (a detection that found nothing) selects nothing.
    if mask is not None and not bool(mask.any()):
        if not is_placeholder(mask, h, w):
            logging.info("[BCNodes] PostFx Apply: the mask selects nothing (all zero, %s), so the look is applied "
                         "nowhere; the image comes back unchanged", "x".join(str(n) for n in mask.shape))
            return (image,)
        mask = None
    masks = mask_frames(mask, count, (h, w)) if mask is not None else None

    dst = None
    for i in range(count):
        src = np_frame(image, i)
        frame_seed = seed + (i if batch_seed == "increment" else 0)
        out = postfx.process(src, look_cfg, cond_cfg, float(strength), int(frame_seed))
        if masks is not None:
            m = next(masks)[..., None]
            out = src * (1.0 - m) + out * m
        if dst is None:
            dst = torch.empty((count,) + out.shape, dtype=output_dtype(image))
        clipped_into(dst, i, out)
    return (dst,)


def custom_look(temp, tint, exposure, contrast, vibrance, saturation,
                grain, grain_size, vignette, halation, clarity, look):
    """-> (look,): the base look with only the controls moved off neutral overridden."""
    base = _base_look(look)

    ov = {}
    if temp != 0.0 or tint != 0.0:
        ov["white_balance"] = {"temp": float(temp), "tint": float(tint)}
    if exposure != 0.0:
        ov["exposure"] = {"stops": float(exposure)}
    if contrast != 0.0:
        ov["tone_curve"] = {"strength": float(contrast)}
    if vibrance != 0.0 or saturation != 1.0:
        ov["vibrance"] = {"vibrance": float(vibrance), "saturation": float(saturation)}
    if grain > 0.0:
        ov["grain"] = {"luma": float(grain), "size": float(grain_size)}
    if vignette > 0.0:
        ov["vignette"] = {"strength": float(vignette)}
    if halation > 0.0:
        ov["halation"] = {"strength": float(halation)}
    if clarity != 0.0:
        ov["clarity"] = {"amount": float(clarity)}

    merged = merge_look(base, ov)
    base_name = base.get("name", "look")
    merged["name"] = base_name if not ov else f"{base_name}+custom"
    return (merged,)


def lut_look(lut, intensity, lut_path, look):
    """-> (look,): the base look with a .cube LUT from lut_path or luts/ attached. lut_path is checked (check_lut)
    before the file is looked for, so a missing file elsewhere is not told, and the look names the file checked (a
    relative lut_path under ComfyUI's base directory); `lut` is one of the lut list."""
    base = _base_look(look)

    path = lut_path.strip()
    if path:
        path = check_lut(path, "PostFx LUT: lut_path")
    elif lut != "none":
        path = os.path.join(LUTS_DIR, listed(lut, ["none", *lut_files()], "PostFx LUT: lut"))

    if path:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"LUT file not found: {path!r}")
        base = merge_look(base, {"lut": {"file": path, "intensity": float(intensity)}})
        base["name"] = f"{base.get('name', 'look')}+lut"
    return (base,)


def signature_sheet(image, category, condition, strength, columns):
    """-> (IMAGE,): the postfx contact sheet of a theme category on the first frame."""
    postfx = postfx_package()
    from postfx.sheet import build_contact_sheet

    listed(category, SHEET_CATEGORIES, "PostFx Signature Sheet: category")
    listed(condition, condition_names(), "PostFx Signature Sheet: condition")
    src = np_frame(image, 0)  # first frame is the sample
    # PNG: the sheet compares grades side by side, and postfx saves by the extension (a .jpg would be a q92 4:2:0 JPEG)
    tmp = os.path.join(tempfile.gettempdir(), f"postfx_sheet_{uuid.uuid4().hex}.png")
    try:
        build_contact_sheet(src, tmp, category=category, condition=condition,
                            strength=float(strength), cols=int(columns))
        rgb, _alpha = postfx.imgio.load_image(tmp)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    sheet = torch.empty((1,) + rgb.shape, dtype=output_dtype(image))
    clipped_into(sheet, 0, np.asarray(rgb, dtype=np.float32))
    return (sheet,)


# the ops a camera preset's look may set: the camera stages own lens, sharpening and encode, and a
# config names no file, so no LUT
CAMERA_LOOK_OPS = ("white_balance", "highlight_rolloff", "lift_gamma_gain", "split_toning", "tone_curve", "vibrance",
                   "halation", "black_point", "clarity", "grain")


def camera_look(srgb, look, seed):
    """Camera Look's colour on one (3, H, W) sRGB frame, on the CPU: `look` holds CAMERA_LOOK_OPS over the postfx theme it
    names in `theme` (none: postfx's defaults)."""
    postfx_package()
    from postfx import pipeline, theme

    ops = {k: v for k, v in look.items() if k != "theme"}
    bad = sorted(set(ops) - set(CAMERA_LOOK_OPS))
    if bad:
        raise ValueError(f"look: {', '.join(bad)} not allowed (the camera stages own lens, sharpening and encode); "
                         f"allowed: theme, {', '.join(CAMERA_LOOK_OPS)}")
    base = builtin_theme(look["theme"], "Camera Look: look") if look["theme"] else theme.DEFAULTS
    cfg = {k: dict((base if k in CAMERA_LOOK_OPS else theme.DEFAULTS)[k]) for k in theme.DEFAULTS}
    for k, v in ops.items():
        unknown = sorted(set(v) - set(theme.DEFAULTS[k]))
        if unknown:
            raise ValueError(f"look.{k}: unknown key(s) {', '.join(unknown)}; valid: {', '.join(theme.DEFAULTS[k])}")
        cfg[k].update(v)
    if all(cfg[k] == theme.DEFAULTS[k] for k in CAMERA_LOOK_OPS):
        return srgb
    frame = np.ascontiguousarray(srgb.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy())
    out = pipeline.process(frame, cfg, None, 1.0, int(seed) % (2 ** 32))
    return torch.from_numpy(out).permute(2, 0, 1).to(srgb.device)
