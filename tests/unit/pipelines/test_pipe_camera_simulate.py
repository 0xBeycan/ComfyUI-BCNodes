"""Camera Look's flow (pipelines/camera/simulate.py) on tiny synthetic frames: the whole chain keeps the batch and size
(an instant frame enlarges it), is deterministic with its seed and differs with another; strength 0 with no frame
and no file is the input; depth is estimated only for a frame that needs it; the plan's night mode, forced flash and
forced light; a flash exposes a dark night subject; the darken-first shift applies to night only and spares the lamps;
a fixed-exposure camera in the dark warns on the console."""

import logging
import math

import pytest
import torch

CPU = torch.device("cpu")


@pytest.fixture
def sim(bcnodes):
    return bcnodes["pipelines.camera.simulate"]


@pytest.fixture
def image():
    return torch.rand(2, 24, 32, 3, generator=torch.Generator().manual_seed(0))


def NO_LOOK(srgb, look, seed=0):
    return srgb


def ramp(frame):
    """A depth that rises from left (far) to right (near)."""
    return torch.linspace(0, 1, frame.shape[2]).expand(frame.shape[1], -1).contiguous()


def run(sim, image, camera, seed=0, depth=ramp, **kw):
    return sim.simulate(image, camera, seed, CPU, depth, NO_LOOK, **kw)


def _with(sim, raw, plan, config):
    """`plan` with `config` merged into its preset `raw`, resolved as it was."""
    import dataclasses

    light = "flash" if plan.flash else plan.ambient
    return dataclasses.replace(plan, params=sim.pr.resolve(sim.pr.merge(raw, config), light, plan.ambient))


def test_chain_shape_and_seed(sim, image):
    a, b, c = (run(sim, image, "phone/iphone14_main", seed) for seed in (7, 7, 8))
    assert a.shape == image.shape and a.dtype == torch.float32 and torch.equal(a, b) and not torch.equal(a, c)
    half = run(sim, image.half(), "phone/iphone14_main", 7)
    assert half.dtype == torch.float16 and torch.allclose(half.float(), a, atol=0.05)


def test_frames_of_a_batch_get_their_own_noise(sim):
    out = run(sim, torch.full((2, 24, 32, 3), 0.3), "camera/ccd_digicam")
    assert not torch.equal(out[0], out[1])


def test_the_print_frame_enlarges_and_turns(sim, image):
    land = run(sim, image, "instant/instax_mini")
    port = run(sim, image.transpose(1, 2), "instant/instax_mini")
    assert land.shape[0] == 2 and land.shape[1] > 24 and land.shape[2] > 32
    assert land.shape[2] > land.shape[1] and port.shape[1] > port.shape[2]


def test_strength_zero_without_frame_and_file_is_the_input(sim, image):
    out = run(sim, image, "camera/ff_50mm", strength=0.0, overrides='{"encode": {"format": "none"}}')
    assert torch.allclose(out, image, atol=1e-6)


def test_depth_is_estimated_only_when_it_is_used(sim, image):
    calls = []

    def depth(frame):
        calls.append(tuple(frame.shape))
        return ramp(frame)

    run(sim, image, "phone/iphone14_main", depth=depth, flash="off")
    run(sim, image, "camera/ff_85mm", depth=depth, flash="off", depth_of_field=0.0)
    assert calls == []
    sharp = run(sim, image, "camera/ff_85mm", depth=depth, flash="off", depth_of_field=0.0)
    blurred = run(sim, image, "camera/ff_85mm", depth=depth, flash="off", depth_of_field=4.0)
    assert calls == [(1, 24, 32, 3)] * 2 and not torch.equal(sharp, blurred)
    run(sim, image, "phone/iphone14_main", depth=depth, flash="on")
    assert len(calls) == 4


def test_a_value_outside_a_list_is_refused(sim, image):
    for kw, says in (({"flash": "maybe"}, "flash 'maybe'"), ({"light": "dusk"}, "light 'dusk'"),
                     ({"view": "half"}, "view 'half'"), ({"overrides": "{"}, "config: not valid JSON")):
        with pytest.raises(ValueError, match=f"Camera Look: {says}"):
            run(sim, image, "phone/iphone14_main", **kw)


def test_a_fixed_exposure_in_the_dark_warns(sim, caplog):
    night = torch.full((1, 24, 32, 3), 0.02)
    with caplog.at_level(logging.WARNING):
        run(sim, night, "film/holga_120n", flash="off", light="very_dark")
        assert "Camera Look: frame 0 comes out nearly black" in caplog.text and "Set flash to on" in caplog.text
        caplog.clear()
        run(sim, night, "film/holga_120n", flash="on", light="very_dark")
        assert caplog.text == ""


def test_device_size_and_diptych(sim, image):
    size = '{"encode": {"resize_long_px": 16%s}}'
    assert run(sim, image, "retro_phone/cameraphone_vga", overrides=size % "").shape == (2, 12, 16, 3)
    assert run(sim, image, "retro_phone/cameraphone_vga", overrides=size % ', "upscale_back": true').shape == image.shape
    assert run(sim, image, "retro_phone/cameraphone_vga").shape == image.shape  # never enlarged
    pair, one = run(sim, image, "film/half_frame_h35"), run(sim, image[:1], "film/half_frame_h35")
    assert pair.shape[0] == 2 and pair.shape[1] > image.shape[1] and one.shape[1:] == pair.shape[1:]


def test_flash_exposure(sim):
    raw = sim.pr.preset("film/disposable_35mm")
    plan = sim.plan_frame(_scene(sim, "indoor", 0.08), raw)
    assert plan.flash and sim.flash_exposure_ev(plan) == pytest.approx(2 * math.log2(3.0 / 2.0) * 0.1)
    far = _with(sim, raw, plan, {"flash": {"mode": "ttl", "subject_m": 3.5}})  # an auto flash beyond its range
    assert sim.flash_exposure_ev(far) == pytest.approx(2 * math.log2(3.0 / 3.5))
    with pytest.raises(ValueError, match="flash.mode 'slave'"):
        sim.flash_exposure_ev(_with(sim, raw, plan, {"flash": {"mode": "slave"}}))


def test_an_accessory_flash_fires_only_in_the_dark(sim):
    raw = sim.pr.preset("instant/polaroid_sx70")
    assert sim.plan_frame(_scene(sim, "very_dark", 0.008), raw).flash
    assert not sim.plan_frame(_scene(sim, "night_lights", 0.03), raw).flash


def test_one_parameter_fisheye(sim):
    assert sim.lo.fit_kappa(156, 21.63 / 15) == pytest.approx(0.30, abs=0.005)  # GoPro Wide
    with pytest.raises(ValueError, match="cannot be reached"):
        sim.lo.fit_kappa(100, 21.63 / 15)  # narrower than the rectilinear field itself
    flat = torch.rand(3, 41, 61, generator=torch.Generator().manual_seed(1))
    rect = sim.lo.distort(flat, 0, 0, "rectilinear", 1.5, 1.0)
    part = sim.lo.distort(flat, 0, 0, "rectilinear", 1.5, 0.3)
    full = sim.lo.distort(flat, 0, 0, "equidistant", 1.5)
    tiny = sim.lo.distort(flat, 0, 0, "rectilinear", 1.5, 1e-4)  # kappa -> 0 is equidistant
    assert rect is flat and torch.allclose(tiny, full, atol=1e-4)
    assert 0 < float((part - flat).abs().mean()) < float((full - flat).abs().mean())
    assert torch.allclose(part[:, 0, 0], flat[:, 0, 0], atol=1e-4)  # the corners stay
    with pytest.raises(ValueError, match="two fisheyes"):
        sim.lo.distort(flat, 0, 0, "equidistant", 1.5, 0.3)


def _scene(sim, ambient, lav):
    f = {"lav": lav, "p50": 0.1, "sat": 0.3, "sky_type": "none", "sky": False, "lit_frac": 0.0, "n_blobs": 3.0,
         "illuminant": (1 / 3, 1 / 3, 1 / 3), "window_frac": 0.0}
    ev, shift = sim.ls.scene_ev(f, ambient)
    return sim.SceneInfo(ambient, ambient, ev, shift, f)


def test_plans(sim):
    raw = sim.pr.preset("phone/iphone14_main")
    dark = sim.plan_frame(_scene(sim, "very_dark", 0.02), raw)
    assert dark.frames >= 2 and not dark.flash
    assert dark.exposure_ev < 0  # rendered brighter than a real very dark scene: darkened first
    lit = sim.plan_frame(_scene(sim, "very_dark", 0.02), raw, flash="on")
    assert lit.flash and lit.frames == 1 and lit.params["isp"]["nr_luma"] == 0.30
    day = sim.plan_frame(_scene(sim, "night_lights", 0.5), raw, light="day_sunny")
    assert day.ambient == "day_sunny" and day.exposure_ev == 0 and day.iso == pytest.approx(32)
    film = sim.plan_frame(_scene(sim, "day_sunny", 0.18), sim.pr.preset("film/disposable_35mm"))
    assert not film.flash and film.exposure_ev == pytest.approx((15 - 11.8) * 0.1)
    ff = sim.plan_frame(_scene(sim, "indoor", 0.08), sim.pr.preset("camera/ff_50mm"))
    assert ff.f_number == pytest.approx(1.8) and ff.iso > 100
    with pytest.raises(ValueError, match="light 'dusk'"):
        sim.plan_frame(_scene(sim, "indoor", 0.08), sim.pr.preset("camera/ff_50mm"), light="dusk")


def test_fill_flash_keeps_a_fixed_cameras_overexposure(sim):
    # Instax Mini in sun: the flash always fires, the ambient is still ~+2.7 EV over its EV100 12.3 ceiling
    scene = _scene(sim, "day_sunny", sim.ls.LAV_REF["day_sunny"])
    mini = sim.plan_frame(scene, sim.pr.preset("instant/instax_mini"))
    exp = mini.params["exposure"]
    assert mini.flash and mini.exposure_ev == pytest.approx(exp["ev_bias"] + (scene.ev100 - exp["ev_hi"]) * 0.8)


def test_flash_lights_a_dark_night_subject(sim):
    # a night render: subject at 0.01 linear in front of a dark garden; an instant camera's flash exposes the subject
    # (mid grey at its key) and leaves the background darker, rather than keeping the render's dark subject
    lin = torch.full((3, 48, 64), 0.004)
    lin[:, 12:40, 16:48] = 0.01
    depth = torch.full((48, 64), 0.2)
    depth[12:40, 16:48] = 0.9
    for name in ("instant/polaroid_600", "instant/instax_mini", "film/disposable_35mm"):
        plan = sim.plan_frame(_scene(sim, "night_lights", 0.01), sim.pr.preset(name))
        out = sim.light_stage(lin, plan, depth, sim._generator(CPU, 0, 0, 0))
        subject, background = float(out[:, 20:32, 24:40].mean()), float(out[:, 2:6, 2:6].mean())
        key = sim.FLASH_KEY * 2.0 ** (plan.exposure_ev + plan.params["flash"]["flash_ev"] + sim.flash_exposure_ev(plan))
        assert plan.flash and subject == pytest.approx(key, rel=0.1), name
        assert background < subject / 2, name


def test_darken_first_spares_point_lights(sim):
    raw = sim.pr.preset("phone/iphone14_main")
    plan = sim.plan_frame(_scene(sim, "night_lights", 0.2), raw)
    assert plan.exposure_ev < -1
    lin = torch.full((3, 60, 80), 0.2)
    lin[:, 10:12, 10:12] = torch.tensor([1.0, 0.95, 0.8]).view(3, 1, 1)
    out = sim.light_stage(lin, plan, None, sim._generator(CPU, 0, 0, 0))
    assert out[0, 40, 40] == pytest.approx(0.2 * 2 ** plan.exposure_ev, rel=1e-4)
    assert out[2, 10, 10] >= 0.8 and out[0, 10, 10] >= 1.0  # still at (or one stop over) the clip: a white core


def test_binning_counts_photosites(sim):
    raw = sim.pr.preset("phone/iphone14_main")
    plan = sim.plan_frame(_scene(sim, "indoor", 0.08), raw)
    s = plan.params["sensor"]
    quad = _with(sim, raw, plan, {"geometry": {"sensor_mp": 48}, "sensor": {
        "binning": 2, "fwc": s["fwc"] / 4, "read_noise": [[i, e / 2] for i, e in s["read_noise"]]}})
    assert sim.view_scale(quad, "full frame", 24, 32) == pytest.approx(sim.view_scale(plan, "full frame", 24, 32))
    lin = torch.full((3, 24, 32), 0.1)
    a = sim.sensor_stage(lin, plan, 3.0, sim._generator(CPU, 0, 0, 2))
    b = sim.sensor_stage(lin, quad, 3.0, sim._generator(CPU, 0, 0, 2))
    assert torch.allclose(a, b, atol=1e-5)


def test_noise_ratio_follows_the_capture(sim):
    raw = sim.pr.preset("camera/ccd_digicam")  # no night mode: a single frame climbs ISO and digital gain
    typical = sim.plan_frame(_scene(sim, "night_lights", sim.ls.LAV_REF["night_lights"]), raw, flash="off")
    darker = sim.plan_frame(_scene(sim, "night_lights", sim.ls.LAV_REF["night_lights"] / 16), raw,
                            flash="off")
    assert typical.noise_ratio == pytest.approx(1.0) and darker.noise_ratio > 1.4
    lit = sim.plan_frame(_scene(sim, "night_lights", 0.01), raw, flash="on")
    film = sim.plan_frame(_scene(sim, "indoor", 0.01), sim.pr.preset("film/disposable_35mm"))
    assert lit.noise_ratio == 1.0 and film.noise_ratio == 1.0
    assert sim.noise_ratio({"iso": 6400, "under_ev": 3}, {"iso": 100, "under_ev": 0}, 1) == 2.0
    assert sim.noise_ratio({"iso": 800, "under_ev": 0, "frames": 8}, {"iso": 800, "under_ev": 0, "frames": 2}, 1) == 0.5
    import dataclasses

    phone = sim.plan_frame(_scene(sim, "very_dark", 0.008), sim.pr.preset("phone/iphone14_main"))
    lin = torch.full((3, 24, 32), 0.02)
    a = sim.isp_stage(lin, phone, 2.0, sim._generator(CPU, 0, 0, 3), NO_LOOK)
    b = sim.isp_stage(lin, dataclasses.replace(phone, noise_ratio=2.0), 2.0, sim._generator(CPU, 0, 0, 3), NO_LOOK)
    assert float(b.std()) > 1.5 * float(a.std())  # more residue and blotch on the noisier capture


def test_lensfun_rows_live_in_their_own_file(sim):
    import json

    with open(sim.pr.LENSFUN_PATH) as fh:
        rows = json.load(fh)
    assert "CC BY-SA 3.0" in rows["_license"]
    with open(sim.pr.PRESETS_PATH) as fh:
        bodies = json.load(fh)
    cameras = {n.split("/")[1]: sim.pr.preset(n) for n in sim.pr.names()}
    for name, row in rows["presets"].items():
        for key, value in row["optics"].items():
            assert cameras[name]["optics"][key] == value and key not in bodies[name].get("optics", {}), (name, key)
