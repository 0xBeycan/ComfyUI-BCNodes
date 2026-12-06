"""Dual Sampler's flow (pipelines/dual_sampler.py):

- the upscaled size: each side times scale_by, rounded to the nearest multiple of 16 px (2 cells of 8 px; one cell
  of a 16 or 32 px VAE);
- DyPE first: model_2 patched (the mode, the config, and no start sigma: DyPE reads the second pass's first model
  call's) before the first pass, so a model DyPE does not take stops the run before any sampling; no schedule is
  computed before the run; at denoise 0 no DyPE; auto is enable when scale_by is over dype_auto_scale, disable at or
  below it;
- the first pass: model_1 at denoise 1.0 with the seed, on the latent given;
- the second pass: model_2's DyPE clone, the seed itself or the next one (the last seed's next is 0);
- blend_factor 0: core's Upscale Latent By (common_upscale, no crop) alone, no decode or encode before the second
  pass, the decodes after it, only those wanted (an unwanted image a 0-frame tensor of the decode's shape);
- blend_factor 1: the pixel way alone (decode -> resize at the upscaled size in px -> encode), no latent upscale;
  the first image is that decode, never decoded twice, even when unwanted;
- between: core's Latent Blend, pixel * b + latent * (1 - b); the latent's other fields kept;
- a 5-D latent (Qwen-Image's: a frame axis before height and width) goes through both ways and the blend as it is,
  its pixel way encoding each image of a batch on its own (core's Wan 2.1 VAE takes a batch for one video's frames);
- a VAE whose latent does not match the model's, batch included: an error naming both;
- start_mode denoise (the default): the second pass at second.denoise on core's own schedule, nothing added;
- start_mode sigma and auto: DyPE on even at denoise_2 0; the second pass on one clone of model_2 (DyPE's, or one of
  its own with dype disable; the input model untouched) carrying StartAt as its OUTER_SAMPLE wrapper, on the
  scheduler's FINE_STEPS schedule without its sigmas at full noise; StartAt at the start sigma, auto steps from the
  first pass's steps (or steps_2), the penultimate-discarding samplers marked;
- auto: the round-trip error measured on the first latent in the model's latent space at the upscale's factors,
  through the node's own upscale (process_latent_out -> upscale -> process_latent_in), and auto_sigma of it with
  strength, auto_min and auto_max;
- an unknown start_mode, auto_min above auto_max and a model that is no flow model stop before the first pass.

The sampler, core's latent upscale and schedule, DyPE's patch, the resize and the VAE are stand-ins recording calls.
"""

import math
import sys
import types

import pytest
import torch

LAST_SEED = 0xFFFFFFFFFFFFFFFF
CONFIG = {"model": "Z-Image", "values": {"method": "ntk"}}


class VAE:
    def __init__(self, channels=16):
        self.channels = channels
        self.decoded, self.encoded = [], []

    def decode(self, samples):
        self.decoded.append(samples.clone())
        return torch.full((samples.shape[0], samples.shape[-2] * 8, samples.shape[-1] * 8, 3), 0.5)

    def encode(self, pixels):
        self.encoded.append(tuple(pixels.shape))
        return torch.full((pixels.shape[0], self.channels, pixels.shape[1] // 8, pixels.shape[2] // 8), 20.0)

    def spacial_compression_encode(self):
        return 8

    def spacial_compression_decode(self):
        return 8

    output_channels = 3

    def vae_output_dtype(self):
        return torch.float32


@pytest.fixture
def flow(bcnodes, monkeypatch, comfy_stubs):
    seen = {"passes": [], "upscales": [], "patches": [], "resizes": [], "order": []}

    def ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0, sigmas=None):
        seen["order"].append("pass")
        seen["passes"].append(dict(model=model, seed=seed, steps=steps, cfg=cfg, sampler=sampler_name, scheduler=scheduler,
                                   latent=latent, denoise=denoise, sigmas=sigmas))
        return {**latent, "samples": latent["samples"] + 1}

    def common_upscale(samples, width, height, method, crop):
        seen["upscales"].append((width, height, method, crop))
        return torch.full((*samples.shape[:-2], height, width), 10.0)

    def patch(model, mode, start_sigma, config):
        seen["order"].append("dype")
        seen["patches"].append((model, mode, start_sigma, config))
        if model == "unsupported" and mode != "disable":
            raise ValueError("DyPE supports Z-Image, Qwen-Image models; this one is Other.")
        if isinstance(model, Model):
            return model if mode == "disable" else model.clone("dype")
        return ("dype", model)

    def resize_image(image, mask, width, height, method, keep, *args, **kwargs):
        seen["resizes"].append((tuple(image.shape), width, height, method, keep))
        return torch.full((image.shape[0], height, width, 3), 0.25), width, height, None

    monkeypatch.setattr(bcnodes["libs.sampling"], "ksampler", ksampler)
    monkeypatch.setattr(sys.modules["comfy.utils"], "common_upscale", common_upscale, raising=False)
    monkeypatch.setattr(bcnodes["models.common.dype"], "patch", patch)
    monkeypatch.setattr(bcnodes["libs.resize"], "resize_image", resize_image)

    model_sampling = types.ModuleType("comfy.model_sampling")
    model_sampling.CONST = CONST
    monkeypatch.setitem(sys.modules, "comfy.model_sampling", model_sampling)
    extension = types.ModuleType("comfy.patcher_extension")
    extension.WrappersMP = types.SimpleNamespace(OUTER_SAMPLE="outer_sample")
    monkeypatch.setitem(sys.modules, "comfy.patcher_extension", extension)

    def calculate_sigmas(sampling, scheduler, steps):  # a line from full noise to 0
        seen["schedules"].append((sampling, scheduler, steps))
        return torch.linspace(1, 0, steps + 1)

    monkeypatch.setattr(sys.modules["comfy.samplers"], "calculate_sigmas", calculate_sigmas, raising=False)
    monkeypatch.setattr(sys.modules["comfy.samplers"].KSampler, "DISCARD_PENULTIMATE_SIGMA_SAMPLERS", {"uni_pc"},
                        raising=False)
    seen["schedules"] = []
    return bcnodes["pipelines.dual_sampler"], seen


class CONST:
    pass


class FlowSampling(CONST):
    sigmas = torch.linspace(0.001, 1, 1000)  # the top two: 0.999 and 1, full noise from their midpoint 0.9995


class Inner:
    """BaseModel's latent format: process_latent_in doubles, process_latent_out halves."""

    def process_latent_in(self, latent):
        return latent * 2

    def process_latent_out(self, latent):
        return latent / 2


class Model:
    """A ModelPatcher: its model_sampling, clone (a child with the parent's wrappers), add_wrapper_with_key."""

    def __init__(self, name, sampling=None, wrappers=()):
        self.name = name
        self.sampling = FlowSampling() if sampling is None else sampling
        self.wrappers: list[tuple[str, str, object]] = list(wrappers)  # (wrapper type, key, wrapper)
        self.model = Inner()

    def get_model_object(self, key):
        assert key == "model_sampling"
        return self.sampling

    def clone(self, tag="clone"):
        return Model(f"{self.name}:{tag}", self.sampling, self.wrappers)

    def add_wrapper_with_key(self, kind, key, wrapper):
        self.wrappers.append((kind, key, wrapper))


def settings(module, **kw):
    values = dict(seed=5, first=module.Pass(9, 1.0, "dpmpp_sde", "beta", 1.0), second=module.Pass(8, 1.5, "euler", "simple", 0.45),
                  upscale_method="bislerp", scale_by=2.0, blend_factor=0.0, pixel_upscale_method="lanczos",
                  second_seed="increment", dype="auto", dype_auto_scale=1.25, dype_config=CONFIG)
    values.update(kw)
    return module.Settings(**values)


def latent():
    return {"samples": torch.zeros(1, 16, 128, 192), "batch_index": [0]}


def test_the_upscaled_size(flow):
    module, _ = flow
    assert module.upscaled_size(128, 192, 2.0, 8) == (256, 384)
    assert module.upscaled_size(128, 192, 1.25, 8) == (160, 240)
    assert module.upscaled_size(100, 75, 1.3, 8) == (130, 98)  # 97.5 cells: 48.75 multiples of 2 -> 49
    assert module.upscaled_size(3, 3, 0.1, 8) == (2, 2)        # at least one multiple
    assert module.upscaled_size(64, 96, 1.5, 16) == (96, 144)   # 16 px cells: one cell
    assert module.upscaled_size(33, 47, 1.3, 32) == (43, 61)    # 32 px cells: one cell, not 0
    assert module.upscaled_size(1, 1, 0.1, 32) == (1, 1)


def test_blend_zero_is_the_core_chain(flow):
    module, seen = flow
    vae = VAE()
    first, second, out = module.run("m1", "m2", "pos", "neg", latent(), vae, settings(module))
    one, two = seen["passes"]
    assert (one["model"], one["seed"], one["steps"], one["cfg"], one["sampler"], one["scheduler"], one["denoise"]) == (
        "m1", 5, 9, 1.0, "dpmpp_sde", "beta", 1.0)
    assert seen["upscales"] == [(384, 256, "bislerp", "disabled")] and not seen["resizes"] and not vae.encoded
    assert seen["patches"] == [("m2", "enable", None, CONFIG)]  # auto: scale_by 2.0 over dype_auto_scale 1.25
    assert seen["order"] == ["dype", "pass", "pass"]  # DyPE before any sampling
    assert (two["model"], two["seed"], two["steps"], two["cfg"], two["sampler"], two["scheduler"], two["denoise"]) == (
        ("dype", "m2"), 6, 8, 1.5, "euler", "simple", 0.45)
    assert torch.equal(two["latent"]["samples"], torch.full((1, 16, 256, 384), 10.0)) and two["latent"]["batch_index"] == [0]
    assert len(vae.decoded) == 2 and torch.equal(vae.decoded[0], torch.ones(1, 16, 128, 192))  # both after the second pass
    assert first.shape == (1, 1024, 1536, 3) and second.shape == (1, 2048, 3072, 3)
    assert torch.equal(out["samples"], torch.full((1, 16, 256, 384), 11.0))


def test_unwanted_images_are_not_decoded(flow):
    module, _ = flow
    vae = VAE()
    first, second, _ = module.run("m1", "m2", "p", "n", latent(), vae, settings(module), want_first=False, want_second=False)
    assert not vae.decoded
    assert first.shape == (0, 1024, 1536, 3) and second.shape == (0, 2048, 3072, 3) and first.dtype == torch.float32


def test_blend_one_is_the_pixel_way_alone(flow):
    module, seen = flow
    vae = VAE()
    first, _, _ = module.run("m1", "m2", "p", "n", latent(), vae, settings(module, blend_factor=1.0, pixel_upscale_method="bicubic"),
                             want_first=False)
    assert not seen["upscales"] and len(vae.decoded) == 2  # the first latent once (the pixel way), the second once
    assert seen["resizes"] == [((1, 1024, 1536, 3), 3072, 2048, "bicubic", "stretch")] and vae.encoded == [(1, 2048, 3072, 3)]
    assert torch.equal(seen["passes"][1]["latent"]["samples"], torch.full((1, 16, 256, 384), 20.0))
    assert first.shape == (1, 1024, 1536, 3)  # decoded for the pixel way; dropped by the node when unwanted


def test_blend_between_is_cores_latent_blend(flow):
    module, seen = flow
    vae = VAE()
    module.run("m1", "m2", "p", "n", latent(), vae, settings(module, blend_factor=0.3))
    assert seen["upscales"] == [(384, 256, "bislerp", "disabled")] and len(vae.encoded) == 1
    assert torch.equal(seen["passes"][1]["latent"]["samples"], torch.full((1, 16, 256, 384), 20.0) * 0.3 + torch.full((1, 16, 256, 384), 10.0) * (1 - 0.3))
    assert len(vae.decoded) == 2  # the first image is the pixel way's decode


def test_seeds_and_no_dype_at_denoise_zero(flow):
    module, seen = flow
    module.run("m1", "m2", "p", "n", latent(), VAE(), settings(module, second_seed="fixed"))
    assert seen["passes"][1]["seed"] == 5
    seen["passes"].clear()
    module.run("m1", "m2", "p", "n", latent(), VAE(), settings(module, seed=LAST_SEED))
    assert seen["passes"][1]["seed"] == 0
    seen["passes"].clear()
    seen["patches"].clear()
    module.run("m1", "m2", "p", "n", latent(), VAE(), settings(module, second=module.Pass(8, 1.0, "euler", "simple", 0.0)))
    assert not seen["patches"] and seen["passes"][1]["model"] == "m2"


def test_auto_follows_scale_by_over_dype_auto_scale(flow):
    module, seen = flow
    cases = [(1.25, 1.25, "disable"), (1.26, 1.25, "enable"), (1.5, 1.25, "enable"), (2.0, 2.0, "disable"),
             (1.5, 2.0, "disable"), (1.1, 1.0, "enable"), (1.25, 0.0, "enable")]
    for scale_by, threshold, mode in cases:
        seen["patches"].clear()
        module.run("m1", "m2", "p", "n", latent(), VAE(), settings(module, scale_by=scale_by, dype_auto_scale=threshold))
        assert seen["patches"] == [("m2", mode, None, CONFIG)], (scale_by, threshold)
    for given in ("enable", "disable"):  # the other modes take no notice of it
        seen["patches"].clear()
        module.run("m1", "m2", "p", "n", latent(), VAE(), settings(module, scale_by=1.0, dype=given))
        assert seen["patches"] == [("m2", given, None, CONFIG)]


def test_a_vae_of_another_latent_is_an_error(flow):
    module, _ = flow
    with pytest.raises(ValueError, match=r"latent of \(1, 4, 256, 384\).*the model's latent is \(1, 16, 256, 384\)"):
        module.run("m1", "m2", "p", "n", latent(), VAE(channels=4), settings(module, blend_factor=0.5))


def test_a_model_dype_does_not_take_stops_before_the_first_pass(flow):
    module, seen = flow
    with pytest.raises(ValueError, match="DyPE supports Z-Image, Qwen-Image models"):
        module.run("m1", "unsupported", "p", "n", latent(), VAE(), settings(module))
    assert seen["order"] == ["dype"] and not seen["passes"]
    seen["order"].clear()
    module.run("m1", "unsupported", "p", "n", latent(), VAE(), settings(module, dype="disable", dype_config=None))
    assert seen["order"] == ["dype", "pass", "pass"] and seen["passes"][1]["model"] == ("dype", "unsupported")


class VAE5D(VAE):
    """Qwen-Image's VAE (core's Wan 2.1 VAE): a latent with a frame axis, (B, C, 1, h, w); decodes to (B, 1, H, W, 3)."""

    def decode(self, samples):
        self.decoded.append(samples.clone())
        return torch.full((samples.shape[0], samples.shape[2], samples.shape[-2] * 8, samples.shape[-1] * 8, 3), 0.5)

    def encode(self, pixels):
        self.encoded.append(tuple(pixels.shape))
        return torch.full((pixels.shape[0], self.channels, 1, pixels.shape[1] // 8, pixels.shape[2] // 8), 20.0)


def test_a_5d_latent_goes_through_both_ways(flow):
    module, seen = flow
    lat = {"samples": torch.zeros(1, 16, 1, 128, 192)}
    for blend, want in ((0.0, torch.full((1, 16, 1, 256, 384), 10.0)), (1.0, torch.full((1, 16, 1, 256, 384), 20.0)),
                        (0.25, torch.full((1, 16, 1, 256, 384), 20.0) * 0.25 + torch.full((1, 16, 1, 256, 384), 10.0) * 0.75)):
        seen["passes"].clear()
        vae = VAE5D()
        first, second, out = module.run("m1", "m2", "p", "n", lat, vae, settings(module, blend_factor=blend))
        assert torch.equal(seen["passes"][1]["latent"]["samples"], want), blend
        assert first.shape == (1, 1024, 1536, 3) and second.shape == (1, 2048, 3072, 3) and out["samples"].ndim == 5
    with pytest.raises(ValueError, match=r"latent of \(1, 4, 1, 256, 384\).*the model's latent is \(1, 16, 1, 256, 384\)"):
        module.run("m1", "m2", "p", "n", lat, VAE5D(channels=4), settings(module, blend_factor=0.5))


class VideoVAE(VAE5D):
    """Core's VAE Encode with the Wan 2.1 VAE: an image batch is one video, its frames floored to 4n + 1 latent frames;
    each latent the mean of the pixels it encodes."""

    def encode(self, pixels):
        self.encoded.append(tuple(pixels.shape))
        frames = 1 + (pixels.shape[0] - 1) // 4
        return torch.full((1, self.channels, frames, pixels.shape[1] // 8, pixels.shape[2] // 8), float(pixels.mean()))


def test_a_5d_batch_is_encoded_image_by_image(flow, monkeypatch, bcnodes):
    module, seen = flow

    def resize_image(image, mask, width, height, *args, **kwargs):  # image i -> pixels of value i
        return torch.arange(image.shape[0], dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, height, width, 3), width, height, None

    monkeypatch.setattr(bcnodes["libs.resize"], "resize_image", resize_image)
    vae = VideoVAE()
    lat = {"samples": torch.zeros(3, 16, 1, 128, 192)}
    module.run("m1", "m2", "p", "n", lat, vae, settings(module, blend_factor=1.0))
    assert vae.encoded == [(1, 2048, 3072, 3)] * 3  # one image at a time, never the batch as a video
    got = seen["passes"][1]["latent"]["samples"]
    assert got.shape == (3, 16, 1, 256, 384) and [float(got[i].mean()) for i in range(3)] == [0.0, 1.0, 2.0]


def test_a_vae_dropping_the_batch_is_an_error(flow):
    module, _ = flow

    class OneLatent(VAE):
        def encode(self, pixels):
            return super().encode(pixels[:1])

    with pytest.raises(ValueError, match=r"latent of \(1, 16, 256, 384\).*the model's latent is \(2, 16, 256, 384\)"):
        module.run("m1", "m2", "p", "n", {"samples": torch.zeros(2, 16, 128, 192)}, OneLatent(), settings(module, blend_factor=0.5))


def start_at(module, second):
    """The second pass's StartAt (the clone's one OUTER_SAMPLE wrapper) and the schedule it cuts on the sampler's
    schedule: (wrapper, cut)."""
    (kind, key, wrapper), = second["model"].wrappers
    assert (kind, key) == ("outer_sample", module.START_KEY)
    cut = []
    wrapper(lambda *a, **k: cut.append(a[3]), "noise", "latent", "sampler", second["sigmas"], None, None, False, 6)
    return wrapper, cut[0]


def test_denoise_mode_is_cores_denoise(flow):
    module, seen = flow
    m2 = Model("m2")
    module.run("m1", m2, "p", "n", latent(), VAE(), settings(module, start_mode="denoise"))
    two = seen["passes"][1]
    assert (two["denoise"], two["sigmas"], two["steps"]) == (0.45, None, 8) and not seen["schedules"]
    assert two["model"].name == "m2:dype" and not two["model"].wrappers and not m2.wrappers
    assert module.Settings(5, *[None] * 10).start_mode == "denoise"  # an older call: denoise


def test_sigma_mode_cuts_a_fine_schedule_at_start_sigma(flow):
    module, seen = flow
    m2 = Model("m2")
    module.run("m1", m2, "p", "n", latent(), VAE(), settings(module, start_mode="sigma", start_sigma=0.4,
                                                                second=module.Pass(8, 1.5, "euler", "beta", 0.0)))
    assert seen["order"] == ["dype", "pass", "pass"]  # DyPE on at denoise_2 0: the second pass runs
    assert seen["schedules"] == [(m2.sampling, "beta", module.FINE_STEPS)]
    two = seen["passes"][1]
    assert two["model"].name == "m2:dype" and not m2.wrappers and two["denoise"] == 1.0
    assert torch.equal(two["sigmas"], torch.linspace(1, 0, 257)[1:])  # sigma 1 (full noise) left out
    wrapper, cut = start_at(module, two)
    assert (wrapper.start, wrapper.steps, wrapper.steps_ref, wrapper.total_steps, wrapper.discard_penultimate) == (
        0.4, None, 9, 256, False)
    # auto steps: the line from 1 has 40 % of its 256 steps below 0.4; 9 x 0.4 -> 4
    assert torch.allclose(cut, torch.linspace(0.4, 0, 5), atol=1e-6)


def test_sigma_mode_with_steps_2_and_dype_off(flow):
    module, seen = flow
    m2 = Model("m2")
    module.run("m1", m2, "p", "n", latent(), VAE(), settings(module, start_mode="sigma", start_sigma=0.3, dype="disable",
                                                                auto_steps=False,
                                                                second=module.Pass(6, 1.0, "uni_pc", "simple", 0.45)))
    two = seen["passes"][1]
    assert two["model"].name == "m2:clone" and not m2.wrappers  # one clone of model_2's own
    wrapper, cut = start_at(module, two)
    assert (wrapper.steps, wrapper.discard_penultimate) == (6, True)
    seven = torch.linspace(0.3, 0, 8)  # one more step, the penultimate sigma dropped
    assert torch.allclose(cut, torch.cat([seven[:-2], seven[-1:]]), atol=1e-6)


def test_auto_mode_measures_the_upscales_round_trip(flow, bcnodes, monkeypatch):
    module, seen = flow
    lib = bcnodes["libs.start_sigma"]
    measured = []

    def density(latent, scale, upscale_fn):
        measured.append((latent.clone(), scale, upscale_fn(torch.ones(1, 16, 64, 96), 128, 192)))
        return 0.25

    monkeypatch.setattr(lib, "roundtrip_error_density", density)
    first_latent = latent()
    module.run("m1", Model("m2"), "p", "n", first_latent, VAE(), settings(module, start_mode="auto", strength=1.0))
    (got, scale, back), = measured
    assert torch.equal(got, (first_latent["samples"] + 1) * 2) and scale == (2.0, 2.0)  # the first pass's, model space
    assert seen["upscales"][-1] == (192, 128, "bislerp", "disabled") and torch.equal(back, torch.full((1, 16, 128, 192), 20.0))
    wrapper, cut = start_at(module, seen["passes"][1])
    assert math.isclose(wrapper.start, 1 / 3) and "0.2500" in wrapper.note  # r = sqrt(0.25): 0.5 / 1.5
    seen["passes"].clear()
    module.run("m1", Model("m2"), "p", "n", latent(), VAE(), settings(module, start_mode="auto", strength=10.0, auto_max=0.7))
    assert start_at(module, seen["passes"][1])[0].start == 0.7  # clamped to auto_max


def test_auto_mode_round_trip_through_the_pixel_way(flow, bcnodes, monkeypatch):
    module, seen = flow
    lib = bcnodes["libs.start_sigma"]
    monkeypatch.setattr(lib, "roundtrip_error_density", lambda latent, scale, fn: float(fn(latent[..., :64, :96], 128, 192).mean()))
    vae = VAE()
    module.run("m1", Model("m2"), "p", "n", latent(), vae, settings(module, start_mode="auto", blend_factor=1.0, auto_max=1.0))
    # the round trip decodes the small latent and encodes at the first latent's size: 20 in, 40 in model space
    assert vae.encoded[-1] == (1, 1024, 1536, 3) and tuple(vae.decoded[-2].shape) == (1, 16, 64, 96)
    assert math.isclose(start_at(module, seen["passes"][1])[0].start, auto_sigma(40.0))


def auto_sigma(lam):
    return math.sqrt(lam) / (1 + math.sqrt(lam))


@pytest.mark.parametrize("kw, error", [(dict(start_mode="steps"), "unknown start_mode 'steps'"),
                                       (dict(start_mode="auto", auto_min=0.8, auto_max=0.5), "auto_min .0.8. is above"),
                                       (dict(start_mode="sigma", model_2=Model("eps", sampling=object())), "no flow model")])
def test_bad_settings_stop_before_the_first_pass(flow, kw, error):
    module, seen = flow
    model_2 = kw.pop("model_2", Model("m2"))
    with pytest.raises(ValueError, match=error):
        module.run("m1", model_2, "p", "n", latent(), VAE(), settings(module, **kw))
    assert not seen["order"]
