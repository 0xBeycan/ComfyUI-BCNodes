"""The device presets (presets.json, with lensfun.json's lens rows merged in): loading, the user's overrides and the
per-light resolution.

A preset is merged over `_base`, so every preset holds every key and any key can be overridden. A list of exactly
six scalars is one value per light class (LIGHTS order). The exposure, flash and bokeh blocks are indexed by the
scene's ambient class, every other block by the light the photo is taken in."""

import copy
import functools
import json
import os

LIGHTS = ("day_sunny", "overcast", "indoor", "night_lights", "very_dark", "flash")
AMBIENT_BLOCKS = ("exposure", "flash", "bokeh")
PRESETS_PATH = os.path.join(os.path.dirname(__file__), "presets.json")
# lens numbers derived from the Lensfun database: CC BY-SA 3.0, kept in their own attributed file (merged at load)
LENSFUN_PATH = os.path.join(os.path.dirname(__file__), "lensfun.json")


def merge(base, over, path=""):
    """`over` merged into a copy of `base`; a key `base` does not hold is an error naming the valid ones, except
    under `look`, whose postfx keys simulate.apply_look checks, and under `variants`, checked when one is applied."""
    out = copy.deepcopy(base)
    for key, value in over.items():
        where = f"{path}{key}"
        if key not in out and (".look." in f".{path}" or ".variants." in f".{path}"):
            out[key] = copy.deepcopy(value)
            continue
        if key not in out:
            raise ValueError(f"camera preset: unknown key {where!r}; valid keys here: {', '.join(sorted(out))}")
        if isinstance(out[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"camera preset: {where!r} is a block of keys ({', '.join(sorted(out[key]))}), "
                                 f"got {value!r}")
            out[key] = merge(out[key], value, where + ".")
        else:
            out[key] = copy.deepcopy(value)
    return out


@functools.lru_cache(maxsize=1)
def _load():
    with open(PRESETS_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    with open(LENSFUN_PATH, "r", encoding="utf-8") as fh:
        lens = json.load(fh)["presets"]
    base = data["_base"]
    out = {name: merge(base, body, name + ".") for name, body in data.items() if not name.startswith("_")}
    for name, row in lens.items():
        if name not in out:
            raise ValueError(f"lensfun.json: row {name!r} has no preset in presets.json")
        out[name] = merge(out[name], {"optics": row["optics"]}, name + ".")
    return out


def names():
    """The cameras as `category/key`, as PostFx lists its themes, each category together."""
    presets = _load()
    categories = list(dict.fromkeys(body["category"] for body in presets.values()))
    return [f"{c}/{key}" for c in categories for key, body in presets.items() if body["category"] == c]


def preset(name, overrides=None):
    """The camera `name` (`category/key`, one of names()) merged over _base, with `overrides` (a dict of the
    same shape) merged on top. A `film.variant` other than "fresh" (cold, hot, expired: the preset's `variants`) is merged over the preset first,
    so the overrides still win."""
    if name not in names():
        raise ValueError(f"Camera Look: camera {name!r} is not in its list; choose one of {', '.join(names())}")
    presets, name = _load(), name.split("/")[1]
    out = merge(presets[name], overrides or {}, name + ".")
    variant = out["film"]["variant"]
    if variant == "fresh":
        return out
    if variant not in out["variants"]:
        raise ValueError(f"camera preset {name!r}: film.variant {variant!r} is not one of fresh"
                         f"{''.join(', ' + v for v in out['variants'])}")
    base = merge(presets[name], out["variants"][variant], f"{name}.variants.{variant}.")
    return merge(base, overrides or {}, name + ".")


def parse_overrides(text):
    """The config widget: empty, or a JSON object shaped like a preset ({"isp": {"sharp_amt": 0.3}})."""
    text = (text or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Camera Look: config: not valid JSON ({e.msg} at line {e.lineno} column {e.colno}); "
                         'write an object such as {"isp": {"sharp_amt": 0.3}}') from e
    if not isinstance(value, dict):
        raise ValueError('Camera Look: config: write a JSON object such as {"isp": {"sharp_amt": 0.3}}')
    return value


def _per_light(value, index):
    if isinstance(value, dict):
        return {k: _per_light(v, index) for k, v in value.items()}
    if isinstance(value, list) and len(value) == 6 and all(isinstance(v, (int, float, str, bool)) for v in value):
        return value[index]
    return value


def resolve(raw, light, ambient):
    """The preset `raw` with every per-light list picked: the AMBIENT_BLOCKS at the ambient class, the rest at
    `light`."""
    li, ai = LIGHTS.index(light), LIGHTS.index(ambient)
    return {k: _per_light(v, ai if k in AMBIENT_BLOCKS else li) for k, v in raw.items()}
