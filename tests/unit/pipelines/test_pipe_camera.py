"""pipelines/camera (presets and the look flow), on small CPU batches:

  - the presets: every camera loads, an unknown key (a `video` one too) is an error naming the valid keys, the
    [day, indoor, night] lists interpolate in EV and hold outside the anchors, a clip takes its video block;
  - the shots: in auto, unrelated images are separate stills and a slow pan one clip; video / images force it;
    a clip's held EV is the median, so a flickering frame does not change the processing;
  - unchanged output: camera none with clean 0, or strength 0 and noise 0 with clean 0, return the input itself;
  - a float16 batch comes back float16; the same seed gives the same output; fixed puts the same noise on every
    frame; the JPEG only touches stills.
"""

import pytest
import torch


@pytest.fixture
def pr(bcnodes):
    return bcnodes["pipelines.camera.presets"]


@pytest.fixture
def look(bcnodes):
    return bcnodes["pipelines.camera.look"]


CAMERAS = ("phone/iphone18pro_main", "phone/iphone18pro_front", "phone/pixel11pro_main",
           "phone/galaxys26ultra_main")


def test_every_camera_loads_and_none_comes_first(pr):
    assert pr.names() == ["none", *CAMERAS]
    for name in CAMERAS:
        p = pr.preset(name)
        assert p["device"]["output_mp"] > 0 and p["evidence"]


def test_an_unknown_key_names_the_valid_ones(pr):
    with pytest.raises(ValueError, match="sharpen.amnt.*amount"):
        pr.preset(CAMERAS[0], {"sharpen": {"amnt": 1}})
    with pytest.raises(ValueError, match="video.noise.rh"):
        pr.preset(CAMERAS[0], {"video": {"noise": {"rh": 1}}})
    with pytest.raises(ValueError, match="not valid JSON"):
        pr.parse_overrides("{sharpen")


def test_lists_interpolate_in_ev_and_a_clip_takes_its_video_block(pr):
    raw = pr.preset(CAMERAS[0], {"sharpen": {"amount": [0.6, 0.4, 0.2]}, "video": {"sharpen": {"amount": 0.1}}})
    day, indoor, night = pr.ANCHORS
    assert pr.at_ev(raw, day + 3, False)["sharpen"]["amount"] == pytest.approx(0.6)
    assert pr.at_ev(raw, (day + indoor) / 2, False)["sharpen"]["amount"] == pytest.approx(0.5)
    assert pr.at_ev(raw, night - 3, False)["sharpen"]["amount"] == pytest.approx(0.2)
    assert pr.at_ev(raw, indoor, True)["sharpen"]["amount"] == pytest.approx(0.1)


def _scene(seed, h=48, w=64, level=0.5):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand((1, 3, h // 8, w // 8), generator=g)
    x = torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    return (x[0].permute(1, 2, 0) * level).clamp(0, 1)


def test_auto_reads_unrelated_images_as_stills_and_a_pan_as_one_clip(look):
    images = torch.stack([_scene(s, level=lv) for s, lv in ((1, 0.9), (2, 0.2), (3, 0.6), (4, 0.4))])
    _, cuts = look.measure(images, "cpu", "auto", "auto")
    assert cuts == [True] * 4
    base = _scene(9)
    pan = torch.stack([torch.roll(base, k, dims=1) for k in range(6)])
    readings, cuts = look.measure(pan, "cpu", "auto", "auto")
    assert cuts == [True] + [False] * 5
    assert [s.clip for s in look.shots(readings, cuts)] == [True]
    assert look.measure(images, "cpu", "auto", "video")[1] == [True, False, False, False]
    assert look.measure(pan, "cpu", "auto", "images")[1] == [True] * 6


def test_a_clip_holds_the_median_ev(look):
    readings = [(10.0, 0.0, (1 / 3,) * 3), (10.2, 0.0, (1 / 3,) * 3), (3.0, -1.0, (0.4, 0.3, 0.3))]
    (shot,) = look.shots(readings, [True, False, False])
    assert shot.ev == 10.0 and shot.shift == 0.0 and len(shot.illuminants) == 3


@pytest.mark.parametrize("camera, strength, noise", [("none", 0.7, 1.0), (CAMERAS[0], 0.0, 0.0)])
def test_nothing_to_do_returns_the_input_itself(look, camera, strength, noise):
    images = torch.stack([_scene(1), _scene(2)])
    assert look.camera_look(images, camera, strength, 0.0, noise, 0) is images


@pytest.mark.parametrize("camera", CAMERAS)
def test_every_camera_runs_on_a_still_and_a_clip_in_float16(look, camera):
    base = _scene(5)
    clip = torch.stack([torch.roll(base, k, dims=1) for k in range(3)]).half()
    out = look.camera_look(clip, camera, 0.7, 0.5, 1.0, 3)
    assert out.dtype == torch.float16 and out.shape == clip.shape
    assert bool(torch.isfinite(out.float()).all()) and not torch.equal(out, clip)
    still = look.camera_look(base[None], camera, 1.0, 0.0, 1.0, 3)
    assert still.dtype == torch.float32 and still.shape == base[None].shape


def test_the_same_seed_gives_the_same_output_and_fixed_the_same_noise(look):
    grey = torch.full((3, 32, 32, 3), 0.46)
    a = look.camera_look(grey, CAMERAS[2], 0.0, 0.0, 2.0, 11, "increment", batch="images")
    b = look.camera_look(grey, CAMERAS[2], 0.0, 0.0, 2.0, 11, "increment", batch="images")
    assert torch.equal(a, b) and not torch.equal(a[0], a[1])
    fixed = look.camera_look(grey, CAMERAS[2], 0.0, 0.0, 2.0, 11, "fixed", batch="video")
    assert torch.equal(fixed[0], fixed[1]) and torch.equal(fixed[1], fixed[2])


def test_the_jpeg_touches_only_stills(look, monkeypatch):
    calls = []
    real = look._encode
    monkeypatch.setattr(look, "_encode", lambda y, e: calls.append(e["format"]) or real(y, e))
    base = _scene(6)
    look.camera_look(torch.stack([torch.roll(base, k, dims=1) for k in range(3)]), CAMERAS[2], 0.7, 0.0, 0.0, 0)
    assert calls == []
    look.camera_look(base[None], CAMERAS[2], 0.7, 0.0, 0.0, 0)
    assert calls == ["jpeg"]


def test_a_bad_choice_names_its_list(look):
    with pytest.raises(ValueError, match="batch 'clip' is not one of auto, video, images"):
        look.camera_look(_scene(1)[None], CAMERAS[0], 0.7, 0.5, 1.0, 0, batch="clip")
