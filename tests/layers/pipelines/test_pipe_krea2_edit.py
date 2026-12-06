"""pipelines/krea2_edit.py, Text Encode Krea 2 Ostris Edit's flow, with core's text encoder, VAE, area resize and
node_helpers replaced by stand-ins:

  - fit_size: the ai-toolkit krea2 sizes, downscaled to 384 x 384 pixels (text encoder) or 1 megapixel with sides a
    multiple of 16 (reference latents), never upscaled beyond the snap, Python's round as the original;
  - encode: one "Picture N" placeholder per linked image, numbered in order, before the prompt, Krea 2's template;
    the images at the text encoder's size; with a VAE the reference latents (RGB only) appended to any the
    conditioning has and the reference method index_timestep_zero; without a VAE neither; an image marked in
    keep_size a reference latent at its own size (sides snapped to 16), the others at 1 megapixel; a batch encoded
    frame by frame (frame i: image i of every batch, one image serving every frame; the text encodes and each image's
    VAE encode on their own) and joined into a batch; batches of two sizes an error naming the inputs, before any
    encode.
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


class FrameClip(Clip):
    """Each encode its own cond, pooled output and mask, filled with its call number (1, 2, ...)."""

    def tokenize(self, text, images=None, llama_template=None):
        self.tokenized.append((text, images, llama_template))
        return len(self.tokenized)

    def encode_from_tokens_scheduled(self, tokens):
        n = float(tokens)
        return [[torch.full((1, 4, 8), n), {"pooled_output": torch.full((1, 8), n), "attention_mask": torch.ones(1, 4),
                                            "reference_latents": ["earlier"]}]]


def test_a_batch_is_encoded_frame_by_frame(pipe):
    """A batch is one conditioning per frame, joined into a batch: frame i is the prompt with image i of every batch
    (an input with one image in every frame), text-encoded on its own, and image i's reference latents, each image
    VAE-encoded on its own (Krea 2's VAE would read a batch as the frames of one video); sampled latent i takes
    frame i."""
    clip, vae = FrameClip(), VAE()
    a, b = torch.rand(3, 64, 64, 3), torch.rand(1, 32, 32, 3)
    (cond,) = pipe.encode(clip, "x", vae, (a, None, b))
    assert [text for text, _, _ in clip.tokenized] == [f"Picture 1: {PLACEHOLDER}Picture 2: {PLACEHOLDER}x"] * 3
    for f, (_, images, _) in enumerate(clip.tokenized):
        assert torch.equal(images[0], a[f:f + 1]) and torch.equal(images[1], b)
    assert torch.equal(cond[0], torch.arange(1.0, 4.0).view(3, 1, 1).expand(3, 4, 8))
    assert torch.equal(cond[1]["pooled_output"], torch.arange(1.0, 4.0).view(3, 1).expand(3, 8))
    assert cond[1]["attention_mask"].shape == (3, 4)
    assert [tuple(p.shape) for p in vae.encoded] == [(1, 64, 64, 3)] * 3 + [(1, 32, 32, 3)]
    assert all(torch.equal(vae.encoded[f], a[f:f + 1]) for f in range(3))
    refs = cond[1]["reference_latents"]
    assert refs[0] == "earlier" and refs[1].shape == (3, 16, 1, 8, 8) and refs[2].shape == (1, 16, 1, 4, 4)
    assert [float(r) for r in refs[1][:, 0, 0, 0, 0]] == [1.0, 2.0, 3.0] and float(refs[2].max()) == 4.0
    assert cond[1]["reference_latents_method"] == "index_timestep_zero"
    # without a VAE: the text encodes only
    clip = FrameClip()
    (cond,) = pipe.encode(clip, "x", None, (torch.rand(2, 64, 64, 3),))
    assert len(clip.tokenized) == 2 and cond[0].shape == (2, 4, 8) and cond[1]["reference_latents"] == ["earlier"]


def test_batches_of_two_sizes_are_an_error(pipe):
    """Frame i takes image i of every batch: batches of two sizes stop the encode before anything is encoded, naming
    the inputs (the caller's names, else the Picture number, which counts the linked slots only)."""
    clip, vae = Clip(), VAE()
    with pytest.raises(ValueError, match=r"^Krea 2 edit encode: Picture 1 holds 3 images and Krea 2 edit encode: "
                                         r"Picture 2 holds 2: frame i takes image i of every batch, so link batches of "
                                         r"one size \(an input with one image serves every frame\)\.$"):
        pipe.encode(clip, "x", vae, (torch.rand(3, 64, 64, 3), None, torch.rand(2, 64, 64, 3)))
    assert vae.encoded == [] and clip.tokenized == []
    with pytest.raises(ValueError, match=r"^Node X: image1 holds 3 images and Node X: image3 holds 2: frame i"):
        pipe.encode(clip, "x", vae, (torch.rand(3, 64, 64, 3), torch.rand(1, 64, 64, 3), torch.rand(2, 64, 64, 3)),
                    names=("Node X: image1", "Node X: image2", "Node X: image3"))
