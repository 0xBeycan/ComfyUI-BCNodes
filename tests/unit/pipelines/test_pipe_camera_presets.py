"""Camera presets (pipelines/camera/presets.json, presets.py): every preset loads with real device numbers and is listed under
its category; every key of _base is read by the camera code (no dead preset data); a six-scalar list is picked per light
(the exposure, flash and bokeh blocks by the ambient class); overrides merge, an unknown key or bad JSON is an error
that says what to write."""

import os
from pathlib import Path

import pytest


@pytest.fixture
def pr(bcnodes):
    return bcnodes["pipelines.camera.presets"]


def test_every_preset_loads_with_device_numbers(pr):
    assert len(pr.names()) == 43 and {n.split("/")[0] for n in pr.names()} == {
        "phone", "retro_phone", "camera", "instant", "film", "other"}
    for name in pr.names():
        p = pr.preset(name)
        assert p["label"] and p["sources"], name
        assert all(v > 0 for v in p["geometry"].values()), name
        assert p["exposure"]["program"] in ("phone", "dslr", "fixed"), name
        if p["sensor"]["model"] == "bayer":
            assert p["sensor"]["fwc"] > 0 and p["sensor"]["iso_base"] > 0 and p["sensor"]["read_noise"], name
        for light in pr.LIGHTS:
            pr.resolve(p, light, "indoor")


def _leaves(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v, f"{prefix}{k}.")
        else:
            yield prefix + k


def test_every_base_key_is_read_by_the_code(pr):
    import json

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    code = "".join(Path(root, path).read_text(encoding="utf-8") for path in (
        "pipelines/camera/simulate.py", "pipelines/camera/presets.py", "pipelines/postfx.py", "libs/camera/scene.py"))
    with open(pr.PRESETS_PATH, encoding="utf-8") as fh:
        base = json.load(fh)["_base"]
    # sources is documentation
    unread = [path for path in _leaves(base) if f'["{path.split(".")[-1]}"]' not in code and path != "sources"]
    assert unread == []


def test_per_light_lists(pr):
    p = pr.preset("phone/iphone14_main")
    night = pr.resolve(p, "night_lights", "night_lights")
    assert night["isp"]["nr_luma"] == 0.60 and night["look"]["tone_curve"]["strength"] == 0.08
    flash = pr.resolve(p, "flash", "indoor")
    assert flash["isp"]["nr_luma"] == 0.30 and flash["flash"]["ambient_ev"] == -2
    assert flash["sensor"]["read_noise"] == p["sensor"]["read_noise"]  # a list of pairs is not per light


def test_overrides(pr):
    assert pr.preset("camera/ff_50mm", {"isp": {"sharp_amt": 0.1}})["isp"]["sharp_amt"] == 0.1
    assert pr.preset("camera/ff_50mm", {"look": {"split_toning": {"strength": 0.2}}})["look"]["split_toning"]["strength"] == 0.2
    with pytest.raises(ValueError, match="unknown key 'ff_50mm.isp.sharpness'"):
        pr.preset("camera/ff_50mm", {"isp": {"sharpness": 1}})
    with pytest.raises(ValueError, match="is a block of keys"):
        pr.preset("camera/ff_50mm", {"isp": 3})
    with pytest.raises(ValueError, match="is not in its list"):
        pr.preset("iphone14_main")
    assert pr.parse_overrides("  ") == {}
    with pytest.raises(ValueError, match="not valid JSON"):
        pr.parse_overrides("{isp: 1}")
    with pytest.raises(ValueError, match="JSON object"):
        pr.parse_overrides("[1, 2]")


def test_film_variants(pr):
    fresh = pr.preset("instant/polaroid_600")
    old = pr.preset("instant/polaroid_600", {"film": {"variant": "expired"}})
    assert old["look"]["vibrance"]["saturation"] == 0.65 and old["film"]["spread"] == 0.15
    assert old["look"]["vibrance"]["skin_protect"] == fresh["look"]["vibrance"]["skin_protect"]  # the rest is kept
    mine = pr.preset("instant/polaroid_600", {"film": {"variant": "expired", "spread": 0.3}})
    assert mine["film"]["spread"] == 0.3  # the user's overrides win over the variant
    cold = pr.preset("instant/polaroid_600", {"film": {"variant": "cold"}})
    assert cold["exposure"]["ev_bias"] == 0.5 and cold["look"]["white_balance"]["temp"] == -0.3
    with pytest.raises(ValueError, match="film.variant 'cold' is not one of fresh, expired"):
        pr.preset("film/disposable_35mm", {"film": {"variant": "cold"}})


@pytest.mark.parametrize("name", ["phone/iphone14_main", "phone/pixel_main", "phone/galaxy_s_main", "camera/ff_50mm", "camera/apsc_35mm",
                                  "camera/ccd_digicam"])
def test_calibrated_sharpening_clears_the_floor_at_2_mp(bcnodes, pr, name):
    """A native-px radius under f / 2 at full frame sat on the 0.5 px floor and left the soft
    render's 4-5 px edges; the calibrated radius reaches 0.7 px or more at 2 MP in every light."""
    isp, ln = bcnodes["libs.camera.isp"], bcnodes["libs.camera.noise"]
    for light in pr.LIGHTS:
        p = pr.resolve(pr.preset(name), light, light)
        f = ln.view_scale(p["geometry"]["sensor_mp"], 1224, 1632)
        sigma, amount = isp.sharpen_params(p["isp"]["sharp_sig"], p["isp"]["sharp_amt"], f)
        assert sigma >= 0.7 and amount == p["isp"]["sharp_amt"], (name, light, sigma)
