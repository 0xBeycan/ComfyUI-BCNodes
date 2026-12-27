"""The device presets (presets.json): loading, the user's overrides and the per-light resolution.

A preset is merged over `_base`, so every preset holds every key and any key can be overridden. A list of exactly
three numbers is one value per light, [day, indoor, night], interpolated in scene EV100 between the anchors below
and held outside them. The `video` block holds keys of the preset's own shape, merged over it for a clip."""

import copy
import functools
import json
import os

PRESETS_PATH = os.path.join(os.path.dirname(__file__), "presets.json")
NONE = "none"  # the camera list's "no device" entry
# EV100 of the three anchors [day, indoor, night] [estimate]: a sunny day reads ~15, overcast ~12.5, a lit room
# ~6.5, a lit street at night ~2.5 (libs/camera/scene.EV_BASE)
ANCHORS = (14.0, 6.5, 1.5)
# the EV100 a forced `light` stands for
LIGHTS = {"day": 15.0, "overcast": 12.5, "indoor": 6.5, "night": 1.5}
STYLE_BLOCKS = ("awb", "exposure", "tone", "nr", "sharpen", "noise")


def merge(base, over, path=""):
    """`over` merged into a copy of `base`; a key `base` does not hold is an error naming the valid ones. The top
    level `video` block is checked against the preset's own style blocks."""
    out = copy.deepcopy(base)
    for key, value in over.items():
        where = f"{path}{key}"
        if key not in out:
            raise ValueError(f"Camera Look: unknown preset key {where!r}; valid keys here: {', '.join(sorted(out))}")
        if key == "evidence":  # free text per block, no keys to check
            out[key] = copy.deepcopy(value)
        elif key == "video" and "." not in path.rstrip("."):
            if not isinstance(value, dict):
                raise ValueError(f"Camera Look: {where!r} is a block of keys, got {value!r}")
            merge({k: out[k] for k in STYLE_BLOCKS}, value, where + ".")
            out[key] = merge_video(out[key], value)
        elif isinstance(out[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"Camera Look: {where!r} is a block of keys ({', '.join(sorted(out[key]))}), "
                                 f"got {value!r}")
            out[key] = merge(out[key], value, where + ".")
        else:
            out[key] = copy.deepcopy(value)
    return out


def merge_video(base, over):
    """Two `video` blocks merged, `over` winning, without the key check (merge made it)."""
    out = copy.deepcopy(base)
    for key, value in over.items():
        out[key] = merge_video(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) \
            else copy.deepcopy(value)
    return out


@functools.lru_cache(maxsize=1)
def _load():
    with open(PRESETS_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    base = data["_base"]
    return {name: merge(base, body, name + ".") for name, body in data.items() if not name.startswith("_")}


def names():
    """`none` and the cameras as `category/key`, each category together."""
    presets = _load()
    categories = list(dict.fromkeys(body["category"] for body in presets.values()))
    return [NONE] + [f"{c}/{key}" for c in categories for key, body in presets.items() if body["category"] == c]


def preset(name, overrides=None):
    """The camera `name` (`category/key`, one of names() but `none`) with `overrides` (a dict of the preset's shape)
    merged on top."""
    if name == NONE or name not in names():
        raise ValueError(f"Camera Look: camera {name!r} is not a device of its list; choose one of "
                         f"{', '.join(names()[1:])}")
    key = name.split("/", 1)[1]
    return merge(_load()[key], overrides or {}, key + ".")


def parse_overrides(text):
    """The config widget: empty, or a JSON object shaped like a preset ({"sharpen": {"amount": 0.3}})."""
    text = (text or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Camera Look: config: not valid JSON ({e.msg} at line {e.lineno} column {e.colno}); "
                         'write an object such as {"sharpen": {"amount": 0.3}}') from e
    if not isinstance(value, dict):
        raise ValueError('Camera Look: config: write a JSON object such as {"sharpen": {"amount": 0.3}}')
    return value


def _weights(ev):
    """(day, indoor, night) weights of EV100 `ev`: linear between neighbouring anchors, one anchor alone outside."""
    day, indoor, night = ANCHORS
    if ev >= day:
        return (1.0, 0.0, 0.0)
    if ev >= indoor:
        t = (ev - indoor) / (day - indoor)
        return (t, 1.0 - t, 0.0)
    if ev >= night:
        t = (ev - night) / (indoor - night)
        return (0.0, t, 1.0 - t)
    return (0.0, 0.0, 1.0)


def _at(value, w):
    if isinstance(value, dict):
        return {k: _at(v, w) for k, v in value.items()}
    if isinstance(value, list) and len(value) == 3 and all(isinstance(v, (int, float)) for v in value):
        return sum(a * b for a, b in zip(value, w))
    return value


def at_ev(raw, ev, clip):
    """The preset `raw` at scene EV100 `ev`: every [day, indoor, night] list interpolated, and for a clip (`clip`
    True) its `video` block merged over it first."""
    if clip:
        raw = merge_video({k: v for k, v in raw.items() if k != "video"}, raw["video"])
    return _at(raw, _weights(ev))
