"""The Krea stage samplers' flows (pipelines/krea2_stages.py), as the original (Auryg/Krea-2-Two-Stage-Sampler) runs:

- dimensions: megapixels x 1024^2 at the ratio, sides rounded to the multiple; a Random mode picks with
  random.Random(seed) among its ratios;
- sigma_pair / sigma_triplet: stage 1 to round(steps x percent), stage 2 from its step nearest that sigma among those
  whose previous sigma is above it, its first sigma replaced by the handoff sigma; stage 3 stage 1's schedule from
  stage3_handoff_percent; the original's errors;
- two_stage / three_stage: the runs, their sigmas, noise (fresh_high_res: stage 1's last sigma 0, a resize, new noise;
  carry_leftover: no new noise), the stage 2 negative zeroed at cfg 1, the 0% / 100% / equal-handoff branches; a
  resize asked for at 100% (stage 1 alone, which never resizes) a warning naming both sizes;
- with Krea 2 Shift on the models: each stage planned at its own run's mu, each run handed the grid its wrapper shifts
  back to the plan, so stage 2 starts at the sigma stage 1 stopped at;
- target_size follows the latent's aspect for a 0 side; upscale's methods;
- the images (Images): stage 1's image the decode of its denoised estimate at the (first) handoff, at stage 1's size
  (fresh_high_res: stage 1's latent run to 0, no extra run; carry_leftover: one euler run of stage 1's model, cfg and
  conditioning from the handoff sigma to 0 without noise, only when that image is wanted; 100%: the output, decoded
  once for both images; a stage 1 that does not run: an empty image); the final image the decode of the output;
  an image not wanted a 0-frame IMAGE of its size; no images without Images.

comfy.samplers (KSampler: a linear schedule), comfy.model_sampling, comfy.patcher_extension, comfy.utils and
comfy.latent_formats are stubs; libs.sampling.ksampler records the runs.
"""

import math
import random
import sys
import types

import pytest
import torch

OUTER = "outer_sample"
KEY = "bcnodes_krea2_shift"


class Model:
    """A ModelPatcher stand-in: its load_device, model_options, latent_format and wrappers."""

    def __init__(self, name, shift=None, wan=True):
        self.name = name
        self.load_device = "cpu"
        self.model_options = {}
        self.latent_format = Wan21() if wan else types.SimpleNamespace(spacial_downscale_ratio=8)
        self.wrappers = {KEY: [shift]} if shift is not None else {}

    def get_model_object(self, name):
        return {"latent_format": self.latent_format}[name]

    def get_wrappers(self, wrapper_type, key):
        assert wrapper_type == OUTER
        return self.wrappers.get(key, [])


class Wan21:
    spacial_downscale_ratio = 8


class KSampler:
    """core's KSampler at denoise 1 on a model at mu 0: a linear schedule from 1 to 0."""

    def __init__(self, model, steps, device, sampler=None, scheduler=None, denoise=None, model_options=None):
        assert denoise == 1.0 and model_options is model.model_options and device == "cpu"
        self.sigmas = torch.linspace(1, 0, steps + 1)


def time_snr_shift(alpha, t):
    if alpha == 1.0:
        return t
    return alpha * t / (1 + (alpha - 1) * t)


@pytest.fixture
def ks(bcnodes, comfy_stubs, monkeypatch):
    stubs = {
        "comfy.samplers": {"KSampler": KSampler},
        "comfy.model_sampling": {"time_snr_shift": time_snr_shift},
        "comfy.patcher_extension": {"WrappersMP": types.SimpleNamespace(OUTER_SAMPLE=OUTER)},
        "comfy.latent_formats": {"Wan21": Wan21},
    }
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr(sys.modules["comfy"], name.split(".")[1], module, raising=False)
    monkeypatch.setattr(sys.modules["comfy.utils"], "common_upscale", upscale_stub, raising=False)
    return bcnodes["pipelines.krea2_stages"]


def upscale_stub(samples, width, height, method, crop):
    assert crop == "disabled"
    return torch.full((*samples.shape[:-2], height, width), float(len(method)))


@pytest.fixture
def runs(bcnodes, monkeypatch):
    """Each ksampler call: (model, steps, cfg, sampler, scheduler, positive, negative, latent shape, sigmas, disable
    noise); the returned latent marks the run."""
    seen = []

    def ksampler(model, seed, steps, cfg, sampler, scheduler, positive, negative, latent, denoise=1.0, sigmas=None,
                 disable_noise=False):
        assert sigmas is not None and seed == 11 and denoise == 1.0 and steps == len(sigmas) - 1  # every stage gives its schedule
        seen.append(types.SimpleNamespace(model=model.name, cfg=cfg, sampler=sampler, scheduler=scheduler,
                                          positive=positive, negative=negative, shape=tuple(latent["samples"].shape),
                                          sigmas=sigmas, disable_noise=disable_noise, latent=latent))
        return {**latent, "samples": latent["samples"] + len(seen)}

    monkeypatch.setattr(bcnodes["libs.sampling"], "ksampler", ksampler)
    return seen


def stages(ks, shift_1=None, shift_2=None, steps=(52, 12), cfg=(4.0, 1.0)):
    return (ks.Stage(Model("m1", shift_1), steps[0], cfg[0], "euler", "simple"),
            ks.Stage(Model("m2", shift_2), steps[1], cfg[1], "euler", "beta"))


def latent(h=128, w=128):
    return {"samples": torch.zeros(1, 16, h, w)}


NEG = [[torch.ones(1, 3, 4), {"pooled_output": torch.ones(2), "other": 5}]]


def test_dimensions(ks):
    assert ks.dimensions("1:1", 1.0, 16) == (1024, 1024)
    assert ks.dimensions("16:9", 2.0, 16) == (1936, 1088)
    assert ks.dimensions("2.35:1", 0.1, 128) == (512, 256)  # sides at least `multiple`... and rounded to it
    assert ks.dimensions("4:5", 1.0, 1) == (916, 1145)
    assert ks.RANDOM_ASPECT_RATIOS["Random Vertical"] == ("4:5", "2:3", "3:4", "9:16")
    assert ks.RANDOM_ASPECT_RATIOS["Random Horizontal"] == ("5:4", "3:2", "4:3", "16:9", "2.35:1", "21:9")
    for seed in (0, 7, 12345):
        pick = ks.RANDOM_ASPECT_RATIOS["Random"][random.Random(seed).randrange(11)]
        assert ks.dimensions("Random", 1.5, 16, seed) == ks.dimensions(pick, 1.5, 16)
    assert ks.ASPECT_RATIOS[:5] == ("Random", "Random Vertical", "Random Horizontal", "Random Constrained", "1:1")


def test_sigma_pair(ks):
    full_1, full_2 = torch.linspace(1, 0, 53), torch.linspace(1, 0, 13)
    first, second, end, start, boundary = ks.sigma_pair(full_1, full_2, 52, 16.67)
    assert (end, start) == (9, 2) and boundary == pytest.approx(1 - 9 / 52)  # round(8.67) = 9; 0.8333 nearest 0.8269
    assert torch.equal(first, full_1[:10]) and float(second[0]) == pytest.approx(1 - 9 / 52)
    assert torch.equal(second[1:], full_2[3:])


def test_handoff_errors(ks):
    with pytest.raises(ValueError, match="stage 1 must produce at least one non-terminal handoff sigma"):
        ks.sigma_pair(torch.tensor([1.0, 0.0]), torch.linspace(1, 0, 13), 1, 50)
    with pytest.raises(ValueError, match="The handoff sigma is outside the stage 2 schedule"):
        ks.sigma_pair(torch.linspace(1, 0, 53), torch.linspace(0.5, 0, 13), 52, 10)
    with pytest.raises(ValueError, match="stage 2 does not have enough non-terminal sigmas"):
        ks.nearest_index(torch.tensor([1.0, 0.0]), 0.5, 1, "stage 2")


def test_sigma_triplet(ks):
    full_1, full_2 = torch.linspace(1, 0, 53), torch.linspace(1, 0, 13)
    first, second, third, end_1, start_2, end_2, start_3, b1, b2 = ks.sigma_triplet(full_1, full_2, 52, 16.67, 83.33)
    assert (end_1, start_2, end_2, start_3) == (9, 2, 10, 43)
    assert b1 == pytest.approx(1 - 9 / 52) and b2 == pytest.approx(1 - 43 / 52)
    assert torch.equal(first, full_1[:10]) and len(second) == 9 and float(second[0]) == pytest.approx(b1)
    assert torch.equal(second[1:-1], full_2[3:10]) and float(second[-1]) == pytest.approx(b2)
    assert float(third[0]) == pytest.approx(b2) and torch.equal(third[1:], full_1[44:])
    first, second, *_ = ks.sigma_triplet(full_1, full_2, 52, 0.0, 83.33)
    assert first is None and torch.equal(second[:-1], full_2[:10])
    with pytest.raises(ValueError, match="stage3_handoff_percent must produce a later denoising sigma"):
        ks.sigma_triplet(full_1, full_2, 52, 16.67, 17.0)  # both round to step 9


def test_target_size(ks):
    model = Model("m")
    assert ks.target_size(latent(128, 96), model, 1536, 0) == (192, 256)
    assert ks.target_size(latent(128, 96), model, 0, 2048) == (192, 256)
    assert ks.target_size(latent(), model, 10, 10) == (8, 8)  # at least 64 px
    assert ks.resized_shape(latent(), model, 0, 0) == (1, 16, 128, 128)


def test_two_stage_carry_leftover(ks, runs):
    s1, s2 = stages(ks)
    out, stage1_image, final_image = ks.two_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 0, 0, "bislerp")
    assert stage1_image is None and final_image is None
    one, two = runs
    assert (one.model, one.cfg, one.negative, one.disable_noise) == ("m1", 4.0, NEG, False)
    assert torch.allclose(one.sigmas, torch.linspace(1, 0, 53)[:10])
    assert (two.model, two.cfg, two.sampler, two.scheduler, two.disable_noise) == ("m2", 1.0, "euler", "beta", True)
    assert not two.negative[0][0].any()  # zeroed at cfg 1
    assert float(two.sigmas[0]) == pytest.approx(float(one.sigmas[-1])) and two.shape == (1, 16, 128, 128)
    assert torch.equal(out["samples"], torch.full((1, 16, 128, 128), 3.0))


def test_two_stage_fresh_high_res(ks, runs):
    s1, s2 = stages(ks, cfg=(4.0, 2.0))
    ks.two_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 2048, 0, "bicubic", positive_2="pos 2", negative_2="neg 2")
    one, two = runs
    assert float(one.sigmas[-1]) == 0.0 and float(one.sigmas[-2]) == pytest.approx(1 - 8 / 52)
    assert two.shape == (1, 16, 256, 256) and two.disable_noise is False
    assert float(two.sigmas[0]) == pytest.approx(1 - 9 / 52)  # new noise at the handoff sigma
    assert (two.positive, two.negative) == ("pos 2", "neg 2") and two.latent["samples"][0, 0, 0, 0] == len("bicubic")


@pytest.mark.parametrize("percent, who", [(0.0, "m2"), (100.0, "m1")])
def test_two_stage_one_stage_only(ks, runs, percent, who):
    s1, s2 = stages(ks)
    ks.two_stage(s1, s2, "pos", NEG, latent(), 11, percent, 1024, 1024, "bislerp")
    (only,) = runs
    steps = 12 if who == "m2" else 52
    assert only.model == who and only.disable_noise is False and torch.allclose(only.sigmas, torch.linspace(1, 0, steps + 1))
    assert only.shape == ((1, 16, 128, 128))  # 1024 x 1024 is the latent's own size: no resize


def test_two_stage_stage_1_alone_warns_of_a_resize_it_does_not_make(ks, runs, caplog):
    """100% runs stage 1 alone at the latent's size: final_width / final_height asking for another size is not
    applied, and the console says so; a size equal to the latent's is no resize and says nothing. Three-Stage with
    both handoffs at 100 takes the same branch."""
    s1, s2 = stages(ks)
    with caplog.at_level("INFO"):
        ks.two_stage(s1, s2, "pos", NEG, latent(), 11, 100.0, 2048, 0, "bislerp")
    assert runs[0].shape == (1, 16, 128, 128)
    warned = [r for r in caplog.records if r.levelname == "WARNING"]
    assert [r.getMessage() for r in warned] == [
        "[BCNodes] Krea Two-Stage Sampler: handoff_percent 100 runs stage 1 alone, which does not resize: the output stays "
        "1024 x 1024 px, final_width / final_height ask for 2048 x 2048 px. Lower handoff_percent to resize."]
    caplog.clear()
    with caplog.at_level("INFO"):
        ks.two_stage(s1, s2, "pos", NEG, latent(), 11, 100.0, 1024, 1024, "bislerp")
        ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 100.0, 100.0, 0, 0, "bislerp")
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    caplog.clear()
    with caplog.at_level("INFO"):
        ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 100.0, 100.0, 0, 512, "bislerp")
    [warned] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warned.startswith("[BCNodes] Krea Three-Stage Sampler: handoff_percent 100 runs stage 1 alone")
    assert all(r.getMessage().startswith("[BCNodes] Krea Three-Stage Sampler:") for r in caplog.records)


class Shift:
    """Krea 2 Shift's wrapper as the pipeline reads it: its mode and manual mu."""

    def __init__(self, mode, manual=1.15):
        self.mode, self.manual = mode, manual


def ran_at(ks, bcnodes, call, stage_cfg):
    """The sigmas a run's Krea 2 Shift turns the handed grid into: time_snr_shift(e^mu) at the run's own mu."""
    mu, _ = bcnodes["models.krea2.shift"].run_mu("auto", 1.15, stage_cfg, *call.shape[-2:])
    return time_snr_shift(math.exp(mu), call.sigmas)


def test_two_stage_under_krea2_shift_hands_off_at_the_sigma(ks, runs, bcnodes):
    """Raw at cfg 4 (mu from the latent) then Turbo at cfg 1 (mu 1.15): each run's sigmas, after its own shift, are the
    plan, and stage 2 starts where stage 1 stopped."""
    shift = bcnodes["models.krea2.shift"]
    s1, s2 = stages(ks, Shift("auto"), Shift("auto"))
    ks.two_stage(s1, s2, "pos", NEG, latent(96, 160), 11, 16.67, 0, 0, "bislerp")
    one, two = runs
    raw = shift.raw_mu(96, 160)
    plan_1 = time_snr_shift(math.exp(raw), torch.linspace(1, 0, 53))
    plan_2 = time_snr_shift(math.exp(1.15), torch.linspace(1, 0, 13))
    first, second, *_ = ks.sigma_pair(plan_1, plan_2, 52, 16.67)
    assert torch.allclose(ran_at(ks, bcnodes, one, 4.0), first, atol=1e-6)
    assert torch.allclose(ran_at(ks, bcnodes, two, 1.0), second, atol=1e-6)
    assert float(ran_at(ks, bcnodes, two, 1.0)[0]) == pytest.approx(float(ran_at(ks, bcnodes, one, 4.0)[-1]), abs=1e-6)
    assert not torch.allclose(one.sigmas, first)  # the run gets the grid, not the plan


def test_three_stage_under_krea2_shift_stage_3_runs_stage_1s_plan(ks, runs, bcnodes):
    """Stage 3 runs stage 1's model on the resized latent: a raw mu of its own, the plan still stage 1's schedule."""
    shift = bcnodes["models.krea2.shift"]
    s1, s2 = stages(ks, Shift("raw"), Shift("turbo"))
    ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 83.33, 2048, 2048, "bislerp")
    one, two, three = runs
    plan_1 = time_snr_shift(math.exp(shift.raw_mu(128, 128)), torch.linspace(1, 0, 53))
    assert three.shape == (1, 16, 256, 256) and three.disable_noise is True
    got = time_snr_shift(math.exp(shift.raw_mu(256, 256)), three.sigmas)
    assert torch.allclose(got[1:], plan_1[44:], atol=1e-6)
    assert float(got[0]) == pytest.approx(float(time_snr_shift(math.exp(1.15), two.sigmas)[-1]), abs=1e-6)


def test_three_stage(ks, runs):
    s1, s2 = stages(ks)
    ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 83.33, 0, 0, "bislerp")
    one, two, three = runs
    assert [r.model for r in runs] == ["m1", "m2", "m1"] and [r.disable_noise for r in runs] == [False, True, True]
    assert three.cfg == 4.0 and three.negative is NEG and not two.negative[0][0].any()
    assert float(two.sigmas[0]) == pytest.approx(float(one.sigmas[-1]))
    assert float(three.sigmas[0]) == pytest.approx(float(two.sigmas[-1])) == pytest.approx(1 - 43 / 52)


def test_three_stage_stage_1_skipped_adds_noise(ks, runs):
    s1, s2 = stages(ks)
    ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 0.0, 83.33, 0, 0, "bislerp")
    two, three = runs
    assert (two.model, two.disable_noise, three.model, three.disable_noise) == ("m2", False, "m1", True)
    assert float(two.sigmas[0]) == 1.0


def test_three_stage_equal_handoffs_skip_stage_2(ks, runs):
    s1, s2 = stages(ks)
    ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 50.0, 50.0, 2048, 2048, "area")
    one, three = runs
    assert (one.model, three.model) == ("m1", "m1") and float(one.sigmas[-1]) == 0.0
    assert three.shape == (1, 16, 256, 256) and three.disable_noise is False and float(three.sigmas[0]) == 0.5
    runs.clear()
    ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 0.0, 0.0, 0, 0, "area")
    (only,) = runs
    assert only.model == "m1" and torch.allclose(only.sigmas, torch.linspace(1, 0, 53))


def test_three_stage_errors_and_the_two_stage_fallback(ks, runs):
    s1, s2 = stages(ks)
    with pytest.raises(ValueError, match="stage3_handoff_percent must be greater than or equal to handoff_percent"):
        ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 50.0, 40.0, 0, 0, "area")
    ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 100.0, 0, 0, "area")
    assert [r.model for r in runs] == ["m1", "m2"]


def test_sesqui_upscale(ks, bcnodes, monkeypatch):
    seen = []
    monkeypatch.setattr(bcnodes["models.sesqui_lsr.inference"], "upscale",
                        lambda samples, h, w: seen.append((tuple(samples.shape), h, w)) or torch.zeros(1, 16, h, w))
    out, resized = ks.upscale(latent(), Model("m"), 1536, 1024, "sesquilsr_wan21")
    assert resized and seen == [((1, 16, 128, 128), 128, 192)] and out["samples"].shape == (1, 16, 128, 192)
    with pytest.raises(ValueError, match="sesquilsr_wan21 requires a Wan 2.1 VAE latent format, such as Krea 2"):
        ks.upscale(latent(), Model("m", wan=False), 1536, 1024, "sesquilsr_wan21")
    same = latent()
    assert ks.upscale(same, Model("m"), 1024, 1024, "bislerp") == (same, False)


class VAE:
    """A VAE stand-in: 8 px a latent cell, 3 channels; each decode recorded, its image the latent's first channel."""

    output_channels = 3

    def __init__(self):
        self.decoded = []

    def decode(self, samples):
        self.decoded.append(samples)
        return samples[:, :1].repeat_interleave(8, -2).repeat_interleave(8, -1).movedim(1, -1).expand(-1, -1, -1, 3)

    def spacial_compression_decode(self):
        return 8

    def vae_output_dtype(self):
        return torch.float32


def images(ks, stage1=True, final=True):
    return ks.Images(VAE(), stage1, final)


def decoded_from(image, run_index):
    """The stand-in decode of the latent run `run_index` (1-based) returned from a zero latent."""
    return bool((image == run_index).all())


def test_two_stage_carry_stage1_image_is_the_x0_at_the_handoff(ks, runs):
    s1, s2 = stages(ks)
    wanted = images(ks)
    out, stage1_image, final_image = ks.two_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 0, 0, "bislerp",
                                                  images=wanted)
    one, x0, two = runs
    assert (x0.model, x0.cfg, x0.sampler, x0.positive, x0.negative) == ("m1", 4.0, "euler", "pos", NEG)
    assert x0.disable_noise is True
    assert torch.allclose(x0.sigmas, torch.stack((one.sigmas[-1], torch.tensor(0.0))))
    assert torch.equal(x0.latent["samples"], torch.full((1, 16, 128, 128), 1.0))  # stage 1's output
    assert torch.equal(two.latent["samples"], x0.latent["samples"])  # stage 2 continues stage 1's, not the x0
    assert stage1_image.shape == (1, 1024, 1024, 3) and decoded_from(stage1_image, 1 + 2)  # run 1, then the x0 run
    assert decoded_from(final_image, 1 + 3) and torch.equal(out["samples"], torch.full((1, 16, 128, 128), 4.0))  # run 3
    assert len(wanted.vae.decoded) == 2


def test_two_stage_carry_unwanted_stage1_image_runs_no_x0(ks, runs):
    s1, s2 = stages(ks)
    wanted = images(ks, stage1=False)
    _, stage1_image, final_image = ks.two_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 0, 0, "bislerp", images=wanted)
    assert [r.model for r in runs] == ["m1", "m2"] and len(wanted.vae.decoded) == 1
    assert stage1_image.shape == (0, 1024, 1024, 3) and final_image.shape == (1, 1024, 1024, 3)
    wanted = images(ks, stage1=False, final=False)
    _, stage1_image, final_image = ks.two_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 0, 0, "bislerp", images=wanted)
    assert wanted.vae.decoded == [] and stage1_image.shape == final_image.shape == (0, 1024, 1024, 3)


def test_two_stage_fresh_stage1_image_is_stage_1s_latent_before_the_resize(ks, runs):
    s1, s2 = stages(ks)
    wanted = images(ks)
    _, stage1_image, final_image = ks.two_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 2048, 0, "bicubic",
                                                images=wanted)
    assert [r.model for r in runs] == ["m1", "m2"]  # no extra run: stage 1 ran to 0
    assert stage1_image.shape == (1, 1024, 1024, 3) and decoded_from(stage1_image, 1)
    assert final_image.shape == (1, 2048, 2048, 3)


def test_two_stage_one_stage_images(ks, runs, caplog):
    s1, s2 = stages(ks)
    wanted = images(ks)
    out, stage1_image, final_image = ks.two_stage(s1, s2, "pos", NEG, latent(), 11, 100.0, 0, 0, "bislerp",
                                                  images=wanted)
    assert len(runs) == 1 and len(wanted.vae.decoded) == 1
    assert stage1_image is final_image and decoded_from(final_image, 1)
    runs.clear()
    wanted = images(ks)
    with caplog.at_level("INFO"):
        _, stage1_image, final_image = ks.two_stage(s1, s2, "pos", NEG, latent(), 11, 0.0, 2048, 0, "bislerp",
                                                    images=wanted)
    assert [r.model for r in runs] == ["m2"] and len(wanted.vae.decoded) == 1
    assert stage1_image.shape == (0, 1024, 1024, 3) and final_image.shape == (1, 2048, 2048, 3)
    assert "stage1_image: stage 1 does not run (handoff_percent 0), an empty image" in caplog.text


def test_three_stage_stage1_image_at_the_first_handoff(ks, runs):
    s1, s2 = stages(ks)
    wanted = images(ks)
    out, stage1_image, final_image = ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 83.33, 0, 0, "bislerp",
                                                    images=wanted)
    one, x0, two, three = runs
    assert [r.model for r in runs] == ["m1", "m1", "m2", "m1"] and x0.disable_noise is True
    assert torch.allclose(x0.sigmas, torch.stack((one.sigmas[-1], torch.tensor(0.0))))
    assert torch.equal(two.latent["samples"], x0.latent["samples"])
    # stage 1 (run 1), its x0 (run 2), stage 2 (run 3) from stage 1's latent, stage 3 (run 4)
    assert decoded_from(stage1_image, 1 + 2) and decoded_from(final_image, 1 + 3 + 4)
    runs.clear()
    _, stage1_image, _ = ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 83.33, 2048, 2048, "bislerp",
                                        images=images(ks))
    assert [r.model for r in runs] == ["m1", "m2", "m1"] and stage1_image.shape == (1, 1024, 1024, 3)
    assert decoded_from(stage1_image, 1)


@pytest.mark.parametrize("percents, size, models, shape", [
    ((50.0, 50.0), 0, ["m1", "m1", "m1"], (1, 1024, 1024, 3)),  # stage 2 skipped, carry: the x0 run
    ((50.0, 50.0), 2048, ["m1", "m1"], (1, 1024, 1024, 3)),  # stage 2 skipped, fresh: no extra run
    ((0.0, 0.0), 0, ["m1"], (0, 1024, 1024, 3)),  # stage 1 does not run before stage 3
    ((0.0, 83.33), 0, ["m2", "m1"], (0, 1024, 1024, 3)),  # stage 1 skipped
    ((16.67, 100.0), 0, ["m1", "m1", "m2"], (1, 1024, 1024, 3)),  # the two-stage fallback, carry: the x0 run
])
def test_three_stage_stage1_image_branches(ks, runs, percents, size, models, shape):
    s1, s2 = stages(ks)
    _, stage1_image, final_image = ks.three_stage(s1, s2, "pos", NEG, latent(), 11, *percents, size, size, "area",
                                                  images=images(ks))
    assert [r.model for r in runs] == models and stage1_image.shape == shape and final_image.shape[0] == 1


def test_no_images_without_images(ks, runs):
    s1, s2 = stages(ks)
    out = ks.three_stage(s1, s2, "pos", NEG, latent(), 11, 16.67, 83.33, 0, 0, "bislerp")
    assert out[1:] == (None, None) and len(runs) == 3
