"""pipelines/krea2_identity_edit.py, Krea 2 Edit's flows, against the original (tests/_krea2edit_original.py) where it
has the same step, with core's model, model patcher, VAE, area resize and text encoder replaced by stand-ins:

  - encode_reference: the original's _fit_encode_image pixels (crop and size of fit, near-matched fit, crop (legacy),
    odd latent sides, a batch, an alpha channel) handed to the VAE, each image on its own (a video VAE reads a batch
    as one video), the encode through process_latent_in, the crop's box; a float16 copy of 8-bit data gives its
    float32 source's pixels;
  - Sources: the latents as they are; on the pixel path each image encoded once per latent size, the pre-encoded size
    used without a new encode, a warning once when the run samples another size; their sizes without encoding, the
    encode's;
  - patch: a Krea 2 model only; a reference needed (source_latent, or vae + source_image); every input it would not
    use an error naming it (pixel path half linked, latents beside it, its inputs without it, fit_mode fit on latents,
    a mask without a boost, the first reference's dials with one reference); the latents through process_latent_in in
    order (a, b), not native; a batch of source images one reference latent per image; the pixel path native in fit mode only, encoded at target_latent's size before
    sampling; a clone with one Edit and one Prepare wrapper under its key, on the same settings (a second patch
    replaces the first), the input model unchanged;
  - grounding_image: the original's _prep (area resize of the longer side to grounding_px, RGB; 0 or a smaller image
    kept);
  - grounded_encode: without an image the original's plain encode, and image_b, a system prompt or another
    grounding_px an error; an image holding a batch an error; with images the text core's tokenizer builds
    (its template and system-prompt rule, restated from comfy/text_encoders/qwen3vl.py) is the original's template
    formatted, for the default and a custom system prompt; a system prompt with braces, where the original's
    formatting fails, is text.
"""

import logging
import sys
import types

import pytest
import torch
import torch.nn.functional as F

KREA2_TEMPLATE = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
                  "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
                  "<|im_start|>assistant\n")  # comfy/text_encoders/krea2.py


class Krea2:
    """comfy.model_base.Krea2 as the patch reads it."""

    def process_latent_in(self, latent):
        return latent * 2.0


class Patcher:
    """core's ModelPatcher as the patch uses it: model, clone, the DIFFUSION_MODEL wrappers by key."""

    def __init__(self, model, wrappers=None):
        self.model = model
        self.wrappers = wrappers or {}

    def clone(self):
        return Patcher(self.model, {k: list(v) for k, v in self.wrappers.items()})

    def add_wrapper_with_key(self, kind, key, wrapper):
        self.wrappers.setdefault((kind, key), []).append(wrapper)

    def remove_wrappers_with_key(self, kind, key):
        self.wrappers.pop((kind, key), None)


class Vae:
    """A VAE whose encode returns the pixels it was handed (B, H, W, 3)."""

    def __init__(self):
        self.encoded = []

    def encode(self, pixels):
        self.encoded.append(pixels.clone())
        return pixels.clone()


@pytest.fixture
def pipe(bcnodes, krea2edit_original, monkeypatch):
    model_base = types.ModuleType("comfy.model_base")
    model_base.Krea2 = Krea2
    krea2 = types.ModuleType("comfy.text_encoders.krea2")
    krea2.KREA2_TEMPLATE = KREA2_TEMPLATE
    monkeypatch.setitem(sys.modules, "comfy.model_base", model_base)
    monkeypatch.setitem(sys.modules, "comfy.text_encoders", types.ModuleType("comfy.text_encoders"))
    monkeypatch.setitem(sys.modules, "comfy.text_encoders.krea2", krea2)
    monkeypatch.setattr(sys.modules["comfy.utils"], "common_upscale",
                        lambda s, w, h, method, crop: F.interpolate(s, size=(h, w), mode="area"), raising=False)
    return bcnodes["pipelines.krea2_identity_edit"]


@pytest.fixture
def orig(krea2edit_original):
    return krea2edit_original


@pytest.mark.parametrize("shape, latent_hw, mode", [
    ((1, 100, 150, 3), (12, 16), "fit"),          # another aspect: fitted inside on the 16 px grid
    ((1, 97, 130, 4), (12, 16), "fit"),           # near-matched (within 8 %): fills the target; alpha dropped
    ((1, 160, 90, 3), (12, 16), "fit"),           # portrait into landscape
    ((2, 100, 150, 3), (11, 15), "fit"),          # odd latent sides, a batch
    ((1, 100, 150, 3), (12, 16), "crop (legacy)"),
    ((1, 160, 90, 3), (11, 15), "crop (legacy)"),
])
def test_the_pixel_path_encodes_the_originals_pixels(pipe, orig, shape, latent_hw, mode, bcnodes):
    image = torch.rand(*shape, generator=torch.Generator().manual_seed(4))
    want = orig._fit_encode_image(image, Vae(), *latent_hw, {}, ("a",), mode)
    vae = Vae()
    ref = pipe.encode_reference(image, vae, *latent_hw, mode, lambda t: t * 2.0)
    assert len(vae.encoded) == shape[0] and all(p.shape[0] == 1 for p in vae.encoded)  # each image on its own
    encoded = torch.cat(vae.encoded)
    assert encoded.shape == want.shape and torch.allclose(encoded, want, atol=1e-6)
    assert torch.allclose(ref.latent, want * 2.0, atol=1e-6)
    ie = bcnodes["models.krea2.identity_edit"]
    crop, _ = ie.pixel_plan(shape[1], shape[2], *latent_hw, mode)
    assert ref.box == ie.box_of(crop, shape[1], shape[2])


class VideoVae:
    """A video VAE (Krea 2's, Wan 2.1's) as it reads a batch: one video, the images its frames (1, 3, B, H, W)."""

    def __init__(self):
        self.batches = []

    def encode(self, pixels):
        self.batches.append(pixels.shape[0])
        return pixels.movedim(-1, 0)[None]


def test_each_image_of_a_batch_is_its_own_latent(pipe):
    """A video VAE would read a batch as the frames of one video: each image is encoded on its own, so the reference
    holds one latent per image, which Edit pairs with the latent of the batch at its index."""
    image, vae = torch.rand(3, 96, 128, 3, generator=torch.Generator().manual_seed(8)), VideoVae()
    ref = pipe.encode_reference(image, vae, 12, 16, "fit", lambda t: t * 2.0)
    assert vae.batches == [1, 1, 1] and ref.latent.shape == (3, 3, 1, 96, 128)
    for i in range(3):
        alone = pipe.encode_reference(image[i:i + 1], VideoVae(), 12, 16, "fit", lambda t: t * 2.0)
        assert torch.equal(ref.latent[i:i + 1], alone.latent)


def test_a_half_image_of_8_bit_data_encodes_as_its_float32_source(pipe):
    source = (torch.rand(1, 100, 150, 3, generator=torch.Generator().manual_seed(5)) * 255).round() / 255
    want = pipe.encode_reference(source, Vae(), 12, 16, "fit", lambda t: t).latent
    assert torch.equal(pipe.encode_reference(source.half(), Vae(), 12, 16, "fit", lambda t: t).latent, want)


def test_sources_encode_each_size_once_and_warn_once_off_the_pre_encoded_size(pipe, caplog):
    latents = [object()]
    assert pipe.Sources(None, latents, None, [], "fit")(12, 16) is latents
    vae = Vae()
    sources = pipe.Sources(lambda t: t, [], vae, [torch.rand(1, 64, 64, 3), torch.rand(1, 32, 48, 3)], "fit")
    sources.primed = (8, 8)
    sources.encoded(8, 8)
    assert len(vae.encoded) == 2
    with caplog.at_level(logging.WARNING):
        first = sources(8, 8)
        assert len(vae.encoded) == 2 and not caplog.records
        assert len(sources(12, 16)) == 2 and len(vae.encoded) == 4
        sources(12, 16)
        sources(10, 10)
    assert sources(8, 8) is first and len(vae.encoded) == 6
    assert [r.message for r in caplog.records] == [
        "[BCNodes] Krea 2 Edit Model Patch: target_latent is 64x64 px, the sampler runs at 128x96 px: the source "
        "images are encoded inside the run. Link the latent the sampler samples."]


@pytest.mark.parametrize("mode", ["fit", "crop (legacy)"])
def test_sources_sizes_are_the_encodes_without_encoding(pipe, mode):
    latents = [types.SimpleNamespace(latent=torch.zeros(1, 16, 4, 6)),
               types.SimpleNamespace(latent=torch.zeros(1, 16, 1, 5, 7))]
    assert pipe.Sources(None, latents, None, [], mode).sizes(12, 16) == [(4, 6), (5, 7)]
    vae = Vae()
    sources = pipe.Sources(lambda t: t, [], vae, [torch.rand(1, 100, 150, 3), torch.rand(1, 160, 90, 3)], mode)
    for hw in ((12, 16), (11, 15)):
        sizes = sources.sizes(*hw)
        sources.encoded(*hw)
        assert sizes == [(p.shape[1] // 8, p.shape[2] // 8) for p in vae.encoded[-2:]]


def patch_args(**kw):
    args = dict(source_latent=None, source_latent_b=None, ref_boost=1.0, ref_boost_a=1.0, ref_boost_mask=None,
                vae=None, source_image=None, source_image_b=None, fit_mode="fit", target_latent=None,
                ref_position="aligned (trained)", ref_position_a="aligned (trained)")
    args.update(kw)
    return args


def edit_of(patched, bcnodes):
    ie = bcnodes["models.krea2.identity_edit"]
    wrappers = patched.wrappers[("diffusion_model", ie.WRAPPER_KEY)]
    prepares = patched.wrappers[("prepare_sampling", ie.WRAPPER_KEY)]
    assert len(wrappers) == 1 and isinstance(wrappers[0], ie.Edit)
    assert len(prepares) == 1 and isinstance(prepares[0], ie.Prepare) and prepares[0].settings is wrappers[0].settings
    return wrappers[0].settings


def test_patch_needs_krea_2_and_a_reference(pipe):
    with pytest.raises(ValueError, match="the model is object, not Krea 2"):
        pipe.patch(Patcher(object()), **patch_args(source_latent={"samples": torch.zeros(1, 16, 4, 4)}))
    with pytest.raises(ValueError, match="no reference. Link source_latent"):
        pipe.patch(Patcher(Krea2()), **patch_args(fit_mode="crop (legacy)"))


LATENT, IMAGE, VAE, MASK = {"samples": torch.zeros(1, 16, 4, 4)}, torch.zeros(1, 32, 32, 3), Vae(), torch.ones(1, 8, 8)
PIXEL = dict(vae=VAE, source_image=IMAGE, target_latent=LATENT)
CROP = dict(source_latent=LATENT, fit_mode="crop (legacy)")


@pytest.mark.parametrize("inputs, message", [
    (dict(source_image=IMAGE, source_latent=LATENT), "source_image is linked without vae; the pixel path needs both"),
    (dict(vae=VAE, source_latent=LATENT), "vae is linked without source_image; the pixel path needs both"),
    (dict(vae=VAE, source_image_b=IMAGE), "vae is linked without source_image"),
    ({**PIXEL, "source_latent": LATENT}, "source_latent is not used on the pixel path .* Unlink it, or unlink vae"),
    ({**PIXEL, "source_latent": LATENT, "source_latent_b": LATENT},
     "source_latent and source_latent_b are not used on the pixel path .* Unlink them"),
    ({**CROP, "source_image_b": IMAGE}, "source_image_b is linked without vae and source_image"),
    (dict(source_latent_b=LATENT, fit_mode="crop (legacy)"), "source_latent_b is linked without source_latent"),
    ({**CROP, "target_latent": LATENT}, "target_latent is for the pixel path"),
    (dict(source_latent=LATENT), "fit_mode fit needs the pixel path .* Set fit_mode to crop \\(legacy\\)"),
    ({**CROP, "ref_boost_mask": MASK}, "ref_boost_mask limits ref_boost .* ref_boost is 1.0 \\(off\\)"),
    ({**PIXEL, "ref_boost": 2.0, "ref_boost_a": 1.5},
     "ref_boost_a is for the first of two references, and there is one. Link a second reference \\(source_image_b\\)"),
    ({**CROP, "ref_position_a": "beside (right of target)", "ref_boost_a": 0.5},
     "ref_boost_a and ref_position_a are for .* \\(source_latent_b\\), or set ref_boost_a back to 1.0 and "
     "ref_position_a to aligned \\(trained\\)"),
])
def test_an_input_the_patch_would_not_use_is_an_error(pipe, inputs, message):
    with pytest.raises(ValueError, match="Krea 2 Edit Model Patch: " + message):
        pipe.patch(Patcher(Krea2()), **patch_args(**inputs))


def test_latent_references_take_the_crop_path(pipe, bcnodes):
    a, b = torch.randn(1, 16, 4, 4), torch.randn(1, 16, 1, 6, 6)
    mask = torch.ones(1, 8, 8)
    model = Patcher(Krea2())
    patched = pipe.patch(model, **patch_args(source_latent={"samples": a}, source_latent_b={"samples": b},
                                             ref_boost=1.5, ref_boost_a=0.5, ref_boost_mask=mask,
                                             fit_mode="crop (legacy)", ref_position="beside (right of target)"))
    assert patched is not model and model.wrappers == {}
    s = edit_of(patched, bcnodes)
    refs = s.sources(12, 16)
    assert [torch.equal(r.latent, t * 2.0) for r, t in zip(refs, (a, b))] == [True, True]
    assert not s.native and (s.position, s.position_a) == ("beside (right of target)", "aligned (trained)")
    assert (s.boost, s.boost_a) == (1.5, 0.5) and s.mask is mask
    again = pipe.patch(patched, **patch_args(source_latent={"samples": a}, fit_mode="crop (legacy)"))
    assert len(edit_of(again, bcnodes).sources(12, 16)) == 1


@pytest.mark.parametrize("mode, native", [("fit", True), ("crop (legacy)", False)])
def test_the_pixel_path_encodes_before_sampling_with_a_target_latent(pipe, bcnodes, mode, native):
    vae = Vae()
    images = (torch.rand(1, 96, 128, 3), torch.rand(1, 64, 64, 3))
    patched = pipe.patch(Patcher(Krea2()), **patch_args(
        vae=vae, source_image=images[0], source_image_b=images[1], fit_mode=mode,
        target_latent={"samples": torch.zeros(1, 16, 1, 12, 16)}))
    assert len(vae.encoded) == 2  # before any model call
    s = edit_of(patched, bcnodes)
    refs = s.sources(12, 16)
    assert s.native is native and len(vae.encoded) == 2 and len(refs) == 2
    assert torch.equal(refs[0].latent, vae.encoded[0] * 2.0)


def test_a_batch_of_source_images_is_one_reference_latent_per_image(pipe, bcnodes):
    vae = Vae()
    patched = pipe.patch(Patcher(Krea2()), **patch_args(
        vae=vae, source_image=torch.rand(2, 96, 128, 3), source_image_b=torch.rand(3, 64, 64, 3),
        target_latent={"samples": torch.zeros(2, 16, 1, 12, 16)}))
    refs = edit_of(patched, bcnodes).sources(12, 16)
    assert [r.latent.shape[0] for r in refs] == [2, 3] and [p.shape[0] for p in vae.encoded] == [1] * 5


def test_grounding_image_is_the_originals_prep(pipe, orig):
    prep = orig.Krea2EditGroundedEncode()._prep
    big = torch.rand(1, 1000, 501, 4, generator=torch.Generator().manual_seed(6))
    for px in (768, 300):
        assert torch.allclose(pipe.grounding_image(big, px), prep(big, px), atol=1e-6)
    small = torch.rand(1, 60, 40, 4)
    for image, px in ((small, 768), (big, 0)):
        assert torch.equal(pipe.grounding_image(image, px), prep(image, px))


class Clip:
    """core's CLIP as the encode uses it: tokenize builds the text as core's Qwen3-VL tokenizer does."""

    def __init__(self):
        self.calls = []

    def tokenize(self, text, llama_template=None, images=(), system_prompt="", **kwargs):
        template = KREA2_TEMPLATE if llama_template is None else llama_template
        llama_text = template.format(text)
        if system_prompt:
            llama_text = ("<|im_start|>system\n" + system_prompt + "<|im_end|>\n"
                          + llama_text[llama_text.index("<|im_start|>user"):])
        self.calls.append((llama_text, list(images), kwargs))
        return llama_text

    def encode_from_tokens_scheduled(self, tokens):
        return ("cond", tokens)


@pytest.mark.parametrize("system_prompt", ["", "  Focus on the face.  "])
@pytest.mark.parametrize("two", [False, True])
def test_the_grounded_prompt_is_the_originals(pipe, orig, system_prompt, two):
    image, image_b = torch.rand(1, 40, 60, 3), torch.rand(1, 30, 30, 3)
    clip = Clip()
    out = pipe.grounded_encode(clip, "make it {night}", image, image_b if two else None, 768, system_prompt)
    template = orig.Krea2EditGroundedEncode._template(2 if two else 1, system_prompt)
    assert out == ("cond", template.format("make it {night}"))
    assert len(clip.calls[0][1]) == (2 if two else 1) and clip.calls[0][2] == {}


def test_without_an_image_the_prompt_is_encoded_plain(pipe):
    clip = Clip()
    assert pipe.grounded_encode(clip, "a cat", None, None, 768, "  \n") == ("cond", KREA2_TEMPLATE.format("a cat"))
    assert clip.calls[0][1] == []


def test_an_input_the_encode_would_not_use_is_an_error(pipe):
    with pytest.raises(ValueError, match="image_b is linked without image: link the first image"):
        pipe.grounded_encode(Clip(), "x", None, torch.rand(1, 8, 8, 3), 768, "")
    with pytest.raises(ValueError, match="system_prompt is set without image; .* clear system_prompt"):
        pipe.grounded_encode(Clip(), "x", None, None, 768, "Focus on the face.")
    with pytest.raises(ValueError, match="^Krea 2 Edit Grounded Encode: grounding_px is 1024 without image; .* set it "
                                         "back to 768.$"):
        pipe.grounded_encode(Clip(), "x", None, None, 1024, "")
    with pytest.raises(ValueError, match="link image, or clear system_prompt; grounding_px is 0 without image"):
        pipe.grounded_encode(Clip(), "x", None, None, 0, "s")


def test_an_image_holding_a_batch_is_an_error(pipe):
    """Core's text encoder takes the first image of a batch only: a batch in image or image_b is an error naming it."""
    with pytest.raises(ValueError, match=r"^Krea 2 Edit Grounded Encode: image_b holds 2 images; the text encoder takes "
                                         r"one image per input"):
        pipe.grounded_encode(Clip(), "x", torch.rand(1, 8, 8, 3), torch.rand(2, 8, 8, 3), 768, "")


def test_a_system_prompt_with_braces_is_text(pipe, orig):
    with pytest.raises((KeyError, IndexError)):
        orig.Krea2EditGroundedEncode._template(1, "describe {the face}").format("x")
    out = pipe.grounded_encode(Clip(), "x", torch.rand(1, 8, 8, 3), None, 768, "describe {the face}")
    assert out[1].startswith("<|im_start|>system\ndescribe {the face}<|im_end|>\n<|im_start|>user\n")
