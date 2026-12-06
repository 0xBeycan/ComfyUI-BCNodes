"""One sampler run as core's common_ksampler makes it (libs/sampling.py): the empty-latent fix gets the latent's
downscale ratios, the noise its seed and batch_index, the sampler the latent's noise_mask, the denoise, the seed,
the preview callback and the progress-bar flag, and a schedule of the caller's (none by default); disable_noise gives
core's all-zero CPU noise in the latent's dtype and asks no seeded noise; the returned LATENT
keeps the input's other fields, drops the downscale ratios and holds the samples. zero_out is core's
ConditioningZeroOut. encode_each: each image VAE-encoded on its own, the latents joined in order. comfy.sample and
latent_preview are stand-ins recording their calls."""

import sys
import types

import pytest
import torch


@pytest.fixture
def calls(monkeypatch, comfy_stubs):
    seen = {}
    sample = types.ModuleType("comfy.sample")

    def fix(model, latent, spacial=None, temporal=None):
        seen["fix"] = (model, spacial, temporal)
        return latent + 1

    def noise(latent, seed, batch_inds=None):
        seen["noise"] = (seed, batch_inds)
        return torch.zeros_like(latent)

    def run(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent, **kw):
        seen["sample"] = dict(kw, steps=steps, cfg=cfg, sampler_name=sampler_name, scheduler=scheduler, latent=latent,
                              noise=noise)
        return latent * 2

    sample.fix_empty_latent_channels, sample.prepare_noise, sample.sample = fix, noise, run
    monkeypatch.setitem(sys.modules, "comfy.sample", sample)
    monkeypatch.setattr(sys.modules["comfy"], "sample", sample, raising=False)
    monkeypatch.setattr(sys.modules["comfy.utils"], "PROGRESS_BAR_ENABLED", False, raising=False)
    preview = types.ModuleType("latent_preview")
    preview.prepare_callback = lambda model, steps: ("callback", steps)
    monkeypatch.setitem(sys.modules, "latent_preview", preview)
    return seen


def test_ksampler_is_cores_common_ksampler(bcnodes, calls):
    mask = torch.ones(1, 1, 4, 4)
    latent = {"samples": torch.zeros(1, 16, 4, 4), "batch_index": [3], "noise_mask": mask,
              "downscale_ratio_spacial": 8, "downscale_ratio_temporal": 4, "other": "kept"}
    out = bcnodes["libs.sampling"].ksampler("model", 7, 9, 1.0, "dpmpp_sde", "beta", "pos", "neg", latent, 0.45)
    assert calls["fix"] == ("model", 8, 4) and calls["noise"] == (7, [3])
    s = calls["sample"]
    assert (s["steps"], s["cfg"], s["sampler_name"], s["scheduler"], s["denoise"], s["seed"]) == (9, 1.0, "dpmpp_sde", "beta", 0.45, 7)
    assert s["noise_mask"] is mask and s["callback"] == ("callback", 9) and s["disable_pbar"] is True
    assert set(out) == {"samples", "batch_index", "noise_mask", "other"} and torch.equal(out["samples"], torch.full((1, 16, 4, 4), 2.0))
    assert "downscale_ratio_spacial" in latent  # the input is not changed


def test_a_plain_latent(bcnodes, calls):
    out = bcnodes["libs.sampling"].ksampler("model", 0, 1, 1.0, "euler", "simple", "p", "n", {"samples": torch.zeros(1, 4, 2, 2)})
    assert calls["fix"] == ("model", None, None) and calls["noise"] == (0, None)
    assert calls["sample"]["noise_mask"] is None and calls["sample"]["denoise"] == 1.0 and set(out) == {"samples"}
    assert calls["sample"]["sigmas"] is None


def test_a_schedule_of_the_callers(bcnodes, calls):
    sigmas = torch.linspace(0.9, 0, 11)
    bcnodes["libs.sampling"].ksampler("model", 0, 4, 1.0, "euler", "simple", "p", "n", {"samples": torch.zeros(1, 4, 2, 2)},
                                      sigmas=sigmas)
    assert calls["sample"]["sigmas"] is sigmas


def test_disable_noise_is_cores_zero_noise(bcnodes, calls):
    latent = {"samples": torch.zeros(1, 16, 4, 4, dtype=torch.float16)}
    bcnodes["libs.sampling"].ksampler("model", 5, 3, 1.0, "euler", "simple", "p", "n", latent, sigmas=torch.tensor([0.5, 0.0]),
                                      disable_noise=True)
    noise = calls["sample"]["noise"]
    assert "noise" not in calls and noise.dtype == torch.float16 and noise.device.type == "cpu"
    assert noise.shape == (1, 16, 4, 4) and not noise.any()


def test_zero_out_is_cores(bcnodes):
    cond, pooled = torch.ones(1, 3, 4), torch.ones(2)
    meta = {"pooled_output": pooled, "conditioning_lyrics": torch.ones(3), "other": 5}
    negative = [[cond, meta]]
    out = bcnodes["libs.sampling"].zero_out(negative)
    assert not out[0][0].any() and not out[0][1]["pooled_output"].any() and not out[0][1]["conditioning_lyrics"].any()
    assert out[0][1]["other"] == 5 and out[0][0].shape == (1, 3, 4)
    # the input is not changed: the same entry, dict and tensors, still ones
    assert negative[0][0] is cond and negative[0][1] is meta and meta["pooled_output"] is pooled
    assert pooled.all() and cond.all()


def test_zero_out_zeroes_cores_four_keys(bcnodes):
    reference = [torch.ones(1, 4, 2, 2)]
    meta = {"direct_context": torch.ones(2, 3), "conditioning_scale": torch.ones(1), "reference_latents": reference,
            "attention_mask": torch.ones(1, 3)}
    out = bcnodes["libs.sampling"].zero_out([[torch.ones(1, 3, 4), meta]])[0][1]
    assert not out["direct_context"].any() and not out["conditioning_scale"].any()
    assert out["reference_latents"] is reference and out["attention_mask"].all()  # core leaves the rest



def test_encode_each_encodes_each_image_on_its_own(bcnodes):
    """A video VAE (Krea 2's) reads a batch as the frames of one video: each image goes to the VAE alone, and the
    latents are joined in the batch's order."""
    seen = []

    class VAE:
        def encode(self, pixels):
            seen.append(pixels)
            return torch.full((1, 16, 1, 2, 2), float(len(seen)))

    pixels = torch.rand(3, 16, 16, 3)
    out = bcnodes["libs.sampling"].encode_each(VAE(), pixels)
    assert len(seen) == 3 and all(torch.equal(seen[i], pixels[i:i + 1]) for i in range(3))
    assert out.shape == (3, 16, 1, 2, 2) and out[:, 0, 0, 0, 0].tolist() == [1.0, 2.0, 3.0]
