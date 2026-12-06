"""pipelines/krea2_edit.py, Text Encode Krea 2 Ostris Edit's flow, with core's text encoder, VAE, area resize and
node_helpers replaced by stand-ins:

  - fit_size: the ai-toolkit krea2 sizes, downscaled to 384 x 384 pixels (text encoder) or 1 megapixel with sides a
    multiple of 16 (reference latents), never upscaled beyond the snap, Python's round as the original;
  - encode: one "Picture N" placeholder per linked image, numbered in order, before the prompt, Krea 2's template;
    the images at the text encoder's size; with a VAE the reference latents (RGB only) appended to any the
    conditioning has and the reference method index_timestep_zero; without a VAE neither; an image marked in
    keep_size a reference latent at its own size (sides snapped to 16), the others at 1 megapixel; an input holding a
    batch of images an error naming its picture, before any encode.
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


def test_keep_size_keeps_a_reference_at_its_own_size(pipe):
    clip, vae = Clip(), VAE()
    big, odd, other = torch.rand(1, 2048, 1536, 3), torch.rand(1, 1000, 1000, 3), torch.rand(1, 2048, 1536, 3)
    pipe.encode(clip, "a pose", vae, (big, None, odd, other), keep_size=(True, False, True))
    assert [tuple(p.shape) for p in vae.encoded] == [(1, 2048, 1536, 3), (1, 992, 992, 3), (1, 1184, 880, 3)]
    assert torch.equal(vae.encoded[0], big)
    assert [tuple(i.shape) for i in clip.tokenized[0][1]] == [(1, 443, 333, 3), (1, 384, 384, 3), (1, 443, 333, 3)]


def test_encode_without_vae_or_images(pipe):
    clip = Clip()
    (cond,) = pipe.encode(clip, "a cat", None, (None, torch.rand(1, 64, 64, 3), None))
    assert clip.tokenized[0][0] == f"Picture 1: {PLACEHOLDER}a cat" and len(clip.tokenized[0][1]) == 1
    assert cond[1] == {"reference_latents": ["earlier"]}
    (cond,) = pipe.encode(clip, "a cat", VAE(), (None, None, None))
    assert clip.tokenized[1] == ("a cat", [], TEMPLATE) and cond[1] == {"reference_latents": ["earlier"]}


def test_a_batch_in_one_input_is_an_error(pipe):
    """Krea 2's VAE reads a batch as the frames of one video and core's text encoder takes a batch's first image: a
    reference takes one image, and a batch stops the encode before anything is encoded."""
    clip, vae = Clip(), VAE()
    with pytest.raises(ValueError, match=r"^Krea 2 edit encode: Picture 2 holds 2 images; a reference takes one image"):
        pipe.encode(clip, "x", vae, (torch.rand(1, 64, 64, 3), None, torch.rand(2, 64, 64, 3)))
    assert vae.encoded == [] and clip.tokenized == []
    with pytest.raises(ValueError, match=r"^Krea 2 edit encode: Picture 1 holds 3 images"):
        pipe.encode(clip, "x", None, (torch.rand(3, 64, 64, 3),))
    # the caller's names: its node and input, not the Picture number (which counts the linked slots only)
    with pytest.raises(ValueError, match=r"^Node X: image3 holds 2 images; a reference takes one image"):
        pipe.encode(clip, "x", vae, (torch.rand(1, 64, 64, 3), None, torch.rand(2, 64, 64, 3)),
                    names=("Node X: image1", "Node X: image2", "Node X: image3"))
