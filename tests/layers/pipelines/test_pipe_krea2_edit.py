"""pipelines/krea2_edit.py, Text Encode Krea 2 Ostris Edit's flow, with core's text encoder, VAE, area resize and
node_helpers replaced by stand-ins:

  - fit_size: the ai-toolkit krea2 sizes, downscaled to 384 x 384 pixels (text encoder) or 1 megapixel with sides a
    multiple of 16 (reference latents), never upscaled beyond the snap, Python's round as the original;
  - fitted: one area resize per frame and size, a copy at the image's own size, float32 out; a float16 image is read
    frame by frame and gives the float32 image's result;
  - encode: one "Picture N" placeholder per linked image, numbered in order, before the prompt, Krea 2's template;
    the images at the text encoder's size; with a VAE the reference latents (RGB only) appended to any the
    conditioning has and the reference method index_timestep_zero; without a VAE neither.
"""

import sys
import types

import pytest
import torch
import torch.nn.functional as F

TEMPLATE = "<krea2 template>{}"
PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


def conditioning_set_values(conditioning, values={}, append=False):
    """core's node_helpers.conditioning_set_values."""
    c = []
    for t in conditioning:
        n = [t[0], t[1].copy()]
        for k in values:
            val = values[k]
            if append:
                old_val = n[1].get(k, None)
                if old_val is not None:
                    val = old_val + val
            n[1][k] = val
        c.append(n)
    return c


@pytest.fixture
def pipe(bcnodes, monkeypatch):
    calls = []

    def common_upscale(samples, width, height, method, crop):
        calls.append((tuple(samples.shape), width, height, method, crop, samples.dtype))
        return F.interpolate(samples, size=(height, width), mode="area")

    helpers = types.ModuleType("node_helpers")
    helpers.conditioning_set_values = conditioning_set_values
    krea2 = types.ModuleType("comfy.text_encoders.krea2")
    krea2.KREA2_TEMPLATE = TEMPLATE
    monkeypatch.setitem(sys.modules, "node_helpers", helpers)
    monkeypatch.setitem(sys.modules, "comfy.text_encoders", types.ModuleType("comfy.text_encoders"))
    monkeypatch.setitem(sys.modules, "comfy.text_encoders.krea2", krea2)
    monkeypatch.setattr(sys.modules["comfy.utils"], "common_upscale", common_upscale, raising=False)
    module = bcnodes["pipelines.krea2_edit"]
    module.upscales = calls
    return module


@pytest.mark.parametrize("h, w, max_pixels, snap, want", [
    (1024, 1024, 384 * 384, 1, (384, 384)),
    (2000, 1000, 384 * 384, 1, (543, 272)),
    (300, 200, 384 * 384, 1, (300, 200)),
    (2048, 1536, 1024 * 1024, 16, (1184, 880)),
    (1000, 1000, 1024 * 1024, 16, (992, 992)),
    (8, 30, 1024 * 1024, 16, (16, 32)),
])
def test_fit_size(pipe, h, w, max_pixels, snap, want):
    assert pipe.fit_size(h, w, max_pixels, snap) == want


def test_fitted_resizes_each_frame(pipe):
    image = torch.rand(2, 40, 30, 4)
    small, same = pipe.fitted(image, [(20, 15), (40, 30)])
    assert small.dtype == same.dtype == torch.float32 and small.shape == (2, 20, 15, 4) and torch.equal(same, image)
    assert pipe.upscales == [((1, 4, 40, 30), 15, 20, "area", "disabled", torch.float32)] * 2
    want = F.interpolate(image.movedim(-1, 1), size=(20, 15), mode="area").movedim(1, -1)
    assert torch.allclose(small, want, atol=1e-6)


def test_fitted_reads_a_half_image_frame_by_frame(pipe):
    source = (torch.rand(3, 16, 12, 3) * 255).round() / 255
    want = pipe.fitted(source, [(8, 6), (16, 12)])
    pipe.upscales.clear()
    got = pipe.fitted(source.half(), [(8, 6), (16, 12)])
    assert all(g.dtype == torch.float32 and torch.equal(g, w) for g, w in zip(got, want))
    assert [c[0] for c in pipe.upscales] == [(1, 3, 16, 12)] * 3 and {c[5] for c in pipe.upscales} == {torch.float32}


class Clip:
    def __init__(self):
        self.tokenized = []

    def tokenize(self, text, images=None, llama_template=None):
        self.tokenized.append((text, images, llama_template))
        return "tokens"

    def encode_from_tokens_scheduled(self, tokens):
        assert tokens == "tokens"
        return [[torch.zeros(1, 4, 8), {"reference_latents": ["earlier"]}]]


class VAE:
    def __init__(self):
        self.encoded = []

    def encode(self, pixels):
        self.encoded.append(pixels)
        return torch.full((1, 16, 1, pixels.shape[1] // 8, pixels.shape[2] // 8), float(len(self.encoded)))


def test_encode_with_images_and_vae(pipe):
    clip, vae = Clip(), VAE()
    a, c = torch.rand(1, 1024, 1024, 4), torch.rand(1, 600, 800, 3)
    (cond,) = pipe.encode(clip, "make it red", vae, (a, None, c))
    text, images, template = clip.tokenized[0]
    assert text == f"Picture 1: {PLACEHOLDER}Picture 2: {PLACEHOLDER}make it red" and template == TEMPLATE
    assert [tuple(i.shape) for i in images] == [(1, 384, 384, 4), (1, 333, 443, 3)]
    assert [tuple(p.shape) for p in vae.encoded] == [(1, 1024, 1024, 3), (1, 608, 800, 3)]
    assert torch.equal(vae.encoded[0], a[..., :3])
    refs = cond[1]["reference_latents"]
    assert refs[0] == "earlier" and [float(r.max()) for r in refs[1:]] == [1.0, 2.0]
    assert cond[1]["reference_latents_method"] == "index_timestep_zero"


def test_encode_without_vae_or_images(pipe):
    clip = Clip()
    (cond,) = pipe.encode(clip, "a cat", None, (None, torch.rand(1, 64, 64, 3), None))
    assert clip.tokenized[0][0] == f"Picture 1: {PLACEHOLDER}a cat" and len(clip.tokenized[0][1]) == 1
    assert cond[1] == {"reference_latents": ["earlier"]}
    (cond,) = pipe.encode(clip, "a cat", VAE(), (None, None, None))
    assert clip.tokenized[1] == ("a cat", [], TEMPLATE) and cond[1] == {"reference_latents": ["earlier"]}
