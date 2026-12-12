"""Camera scene analysis (libs/camera/scene.py): McCamy's CCT at D65 and illuminant A, the class cascade on
synthetic frames (a flat grey card is not night; a dark sky with bright lamps is night at gain x1 and x4; a lit
centre on a black surround is flash), the darken-first sign, the phone program (t x S = the ISO-seconds until its
caps, then digital gain), night mode, the DSLR aperture-priority line and the flash rules; close decisions blend the class EVs, a day call
without a daylight sky is half indoor, the night lit-area bonus is capped."""

import math

import pytest
import torch


@pytest.fixture
def sc(bcnodes):
    return bcnodes["libs.camera.scene"]


def test_mccamy_at_d65_and_illuminant_a(sc):
    assert abs(sc.mccamy_cct((1.0, 1.0, 1.0)) - 6504) < 3
    # illuminant A's chromaticity (0.44757, 0.40745) as linear sRGB
    xyz = torch.tensor([0.44757 / 0.40745, 1.0, (1 - 0.44757 - 0.40745) / 0.40745])
    rgb = torch.linalg.solve(torch.tensor(sc.SRGB_TO_XYZ), xyz)
    assert abs(sc.mccamy_cct(rgb.tolist()) - 2856) < 3


def _night(gain):
    """Dark navy sky over a dim street with six lamps, sRGB, the linear values times `gain`."""
    lin = torch.full((3, 96, 128), 0.004)
    lin[2, :40] = 0.006
    lin[:, 40:] = torch.tensor([0.012, 0.010, 0.008]).view(3, 1, 1)
    for x in range(10, 128, 20):
        lin[:, 50:53, x:x + 3] = 1.0
    return bcnodes_srgb(lin * gain)


def bcnodes_srgb(lin):
    lin = lin.clamp(0, 1)
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def test_grey_card_is_not_night(sc):
    f = sc.features(torch.full((3, 64, 64), 0.46))
    cls, ambient, _ = sc.classify(f)
    assert ambient in ("overcast", "indoor") and cls == ambient


def _smooth_top(top_rgb, cct_scale):
    """A smooth top half of `top_rgb` (the sky detector's candidate) over a textured, darker ground whose colour
    is the top's scaled down, so the whole frame carries that cast."""
    g = torch.Generator().manual_seed(1)
    lin = torch.empty((3, 96, 128))
    top = torch.tensor(top_rgb).view(3, 1, 1)
    lin[:, :48] = top
    lin[:, 48:] = top * cct_scale * (0.5 + torch.rand((1, 48, 128), generator=g))
    return bcnodes_srgb(lin)


def test_warm_lit_wall_over_a_room_is_indoor(sc):
    """A bright beige wall ("other" sky, as in the real-image test's lamp-lit rooms) under a warm cast."""
    f = sc.features(_smooth_top([0.39, 0.33, 0.27], 0.25))
    assert f["sky_type"] == "other" and f["cct"] < 5500 and sc.classify(f)[1] == "indoor"


def test_pale_daylight_sky_is_outdoor(sc):
    """A pale, cool sky that misses the "blue" share ("other", as the real-image test's beach) is daylight."""
    f = sc.features(_smooth_top([0.50, 0.56, 0.66], 0.25))
    assert f["sky_type"] == "other" and f["cct"] >= 5500 and sc.classify(f)[1] in ("day_sunny", "overcast")


@pytest.mark.parametrize("gain", [1.0, 4.0])
def test_dark_sky_with_lamps_is_night_at_any_gain(sc, gain):
    f = sc.features(_night(gain))
    cls, ambient, margins = sc.classify(f)
    assert ambient == "night_lights" and margins["night"] >= 0
    ev, shift = sc.scene_ev(f, ambient)
    assert 1.0 <= ev <= 8.5


def test_brighter_night_render_gets_a_darken_first_shift(sc):
    f1, f4 = sc.features(_night(1.0)), sc.features(_night(8.0))
    assert sc.scene_ev(f4, "night_lights")[1] < sc.scene_ev(f1, "night_lights")[1]


def test_lit_centre_on_black_is_flash(sc):
    h, w = 96, 128
    ys = torch.arange(h).view(-1, 1) - h / 2
    xs = torch.arange(w).view(1, -1) - w / 2
    r2 = (ys ** 2 + xs ** 2) / (h * h / 4 + w * w / 4)
    lin = (0.6 * torch.exp(-r2 / 0.08)).expand(3, h, w).clone()
    lin[2] *= 1.05
    cls, ambient, margins = sc.classify(sc.features(bcnodes_srgb(lin)))
    assert cls == "flash" and ambient != "flash" and margins["flash"] >= 0


PHONE = dict(f_number=1.5, iso_min=50, iso_max=3200, t1=0.008, t_max=1 / 15, t_min=1e-4, night_mode=True, ev_nm=1.0,
             night_t_frame=0.333, night_iso_cap=1000, night_frames_max=10)


def test_phone_program_keeps_iso_seconds_until_its_caps(sc):
    last = (0, 0)
    for ev in [15, 12, 9, 6, 3, 1]:
        r = sc.phone_program(ev, PHONE)
        x = 100 * 1.5 ** 2 * 2 ** -ev
        assert r["under_ev"] == 0 and math.isclose(r["iso"] * r["shutter"], x, rel_tol=1e-6)
        assert r["iso"] >= last[0] and r["shutter"] >= last[1]
        last = (r["iso"], r["shutter"])
    r = sc.phone_program(-3, PHONE)
    assert math.isclose(r["iso"], 3200) and math.isclose(r["shutter"], 1 / 15)
    assert math.isclose(r["under_ev"], math.log2(100 * 2.25 * 8 / (3200 / 15)), rel_tol=1e-6)


def test_night_mode_merges_frames(sc):
    r = sc.night_mode(-1.0, PHONE)
    assert 2 <= r["frames"] <= 10 and r["shutter"] <= 0.333 and math.isclose(r["iso_eq"], r["iso"] / r["frames"])


def test_dslr_aperture_priority_and_program(sc):
    p = dict(f_number=1.8, f_number_max=16, iso_min=100, iso_max=6400, focal_eq_mm=50, aperture_priority=True)
    assert sc.dslr_program(15, p)["f_number"] == pytest.approx(1.8)
    p["aperture_priority"] = False
    r = sc.dslr_program(12, dict(p, f_number=1.4))
    assert 3.0 < r["f_number"] < 3.7 and 1 / 400 < r["shutter"] < 1 / 250  # Canon's example: f/3.5 at 1/320
    low = sc.dslr_program(2, p)
    assert low["shutter"] == pytest.approx(1 / 50) and 100 < low["iso"] <= 6400  # held at 1/focal by Auto ISO


def test_flash_rules(sc):
    assert sc.flash_fires("always", "day_sunny", False, False)
    assert not sc.flash_fires("never", "very_dark", True, False)
    assert sc.flash_fires("dark_classes", "indoor", False, False) and not sc.flash_fires("dark_classes", "overcast", True, False)
    assert sc.flash_fires("auto", "indoor", True, False) and not sc.flash_fires("auto", "day_sunny", True, False)
    assert not sc.flash_fires("auto_no_night", "night_lights", True, True)
    with pytest.raises(ValueError, match="flash_rule 'sometimes'"):
        sc.flash_fires("sometimes", "indoor", True, False)


def test_studio_backdrop_is_not_a_sky(sc):
    """A smooth light-grey seamless around a textured subject: the top looks like a white sky, but the same smooth
    grey runs down both sides, so it is a backdrop and the frame is indoor; a real sky over textured ground stays."""
    g = torch.Generator().manual_seed(3)
    lin = torch.full((3, 96, 128), 0.45)
    lin[:, 20:96, 40:88] = 0.15 * (0.5 + torch.rand((1, 76, 48), generator=g))
    f = sc.features(bcnodes_srgb(lin))
    assert f["sky_type"] == "backdrop" and f["backdrop"] >= 0.6 and sc.classify(f)[1] == "indoor"
    sky = sc.features(_smooth_top([0.50, 0.56, 0.66], 0.25))
    assert sky["sky_type"] != "backdrop"


def test_skin_speculars_are_a_flash_cue(sc):
    h, w = 96, 128
    skin = torch.tensor([0.55, 0.32, 0.22]).view(3, 1, 1).expand(3, h, w).clone()
    skin[:, 40:42, 60:62] = 1.0  # a specular on the cheek
    f = sc.features(bcnodes_srgb(skin))
    assert f["skin_frac"] > 0.5 and f["skin_spec"] == 1


def test_a_window_lifts_indoor_ev(sc):
    g = torch.Generator().manual_seed(4)
    room = (0.04 * (0.5 + torch.rand((3, 96, 128), generator=g))) * torch.tensor([1.3, 1.0, 0.7]).view(3, 1, 1)
    plain = sc.features(bcnodes_srgb(room))
    room[:, 10:50, 80:120] = torch.tensor([0.7, 0.8, 0.95]).view(3, 1, 1)
    f = sc.features(bcnodes_srgb(room))
    assert plain["window_frac"] == 0.0 and f["window_frac"] > 0.05
    assert sc.scene_ev(f, "indoor")[0] - sc.scene_ev(dict(f, window_frac=0.0), "indoor")[0] == pytest.approx(1.5)


def _feats(**kw):
    f = {"lav": 0.1, "p50": 0.1, "sat": 0.3, "sky_type": "blue", "sky": True, "r_sg": 2.0, "cct": 6000.0,
         "lit_frac": 0.0, "n_blobs": 0.0, "window_frac": 0.0}
    f.update(kw)
    return f


def test_close_decisions_blend_the_two_class_evs(sc):
    """Research 3.4: a margin within 1 mixes the two classes' EVs (no 2.5-8 stop switch); farther out one class."""
    f = _feats()
    day, ovc = sc.scene_ev(f, "day_sunny")[0], sc.scene_ev(f, "overcast")[0]
    far = {"night": -6, "flash": -3}
    assert sc.blended_ev(f, "day_sunny", dict(far, day=2))[0] == pytest.approx(day)
    at0 = sc.blended_ev(f, "day_sunny", dict(far, day=0))[0]
    below = sc.blended_ev(f, "overcast", dict(far, day=-1))[0]
    assert at0 == pytest.approx(ovc + 2 / 3 * (day - ovc)) and below == pytest.approx(ovc + 1 / 3 * (day - ovc))
    # the cascade switching at margin 0 moves the EV by a third of the class gap, not all of it
    assert at0 - below == pytest.approx((day - ovc) / 3)
    lights = sc.scene_ev(f, "night_lights")[0]
    near_night = sc.blended_ev(f, "indoor", {"night": -1, "flash": -3, "day": 0})[0]
    assert near_night == pytest.approx(lights / 3 + 2 / 3 * sc.scene_ev(f, "indoor")[0])


def test_day_without_a_daylight_sky_is_half_indoor(sc):
    """The colour path to outdoor day (no sky): real AWB-neutral rooms take it, so its EV is half indoor."""
    f = _feats(sky=False, sky_type="none", r_sg=1.0)
    m = {"night": -6, "flash": -3, "day": 3}
    assert sc.blended_ev(f, "day_sunny", m)[0] == pytest.approx(
        (sc.scene_ev(f, "day_sunny")[0] + sc.scene_ev(f, "indoor")[0]) / 2)


def test_night_lit_area_bonus_is_capped_at_one_ev(sc):
    """Real night frames read +2.2 EV with a 3 EV lit-area bonus over a 3.5 base (calibration 2026-12-06)."""
    f = _feats(lav=sc.LAV_REF["night_lights"], lit_frac=0.5)
    assert sc.scene_ev(f, "night_lights")[0] == pytest.approx(sc.EV_BASE["night_lights"] + 1.0)
    assert sc.EV_BASE["night_lights"] == 2.5
