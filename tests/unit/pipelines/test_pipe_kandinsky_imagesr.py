"""The Kandinsky Image Upscale flow with stand-ins for the transformer and core's VAE (no weights; core's
load_models_gpu replaced by a recorder), against the official pipeline written out (kandinskylab/kandinsky-image-sr,
src/kandinsky_image_sr/pipeline.py __call__ and _infer_tiles, tile_batch_size 1) on the same stand-ins:

  - x1 / x2 / x4, several tiles and a padded image: the output equals the official loop (pad, tiles, bicubic,
    clamp, encode x 0.3611, one call at the creativity's baked row, lq - t v, decode of / 0.3611, windows added into
    a map of the padded output, divided by the map clamped at 1e-6, cropped); at x1 with no velocity the image
    comes back;
  - overlap 0, where the official windows leave black seams between the abutting tiles: with no velocity a
    constant image comes back at every scale, and at x1 the image itself;
  - the transformer gets each tile in bfloat16 as (1, channels, 1, rows, columns) with the baked row of the
    timestep; the tiles of an image go through each step together (every encode, ComfyUI's load of the transformer,
    every call, every decode), each image of a batch on its own;
  - half precision: a float16 or bfloat16 image comes back in its dtype, the float32 run of its float_frame values
    rounded to it;
  - refused before any model is loaded: an image that is not RGB, a device without CUDA; an image holding NaN is
    refused naming it;
  - attention "sage": Patch Sage Attention's override with its defaults (mode auto, qk_quant auto, nan_guard on, the
    Triton cache: TRITON_CACHE_DIR when set, else user/BCNodes/triton_cache), handed to the transformer in
    transformer_options, each call through its
    apply_model, its run started before the first image and ended after the last, an error included.
"""

import math
import sys
import types

import pytest
import torch
import torch.nn.functional as F

BAKED = (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207,
         0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38)
LATENT = 2  # the stand-in transformer's baked latent size: output tiles of 2 x 8 = 16 px
TILE = 16
RATE = 0.75  # the stand-in velocity: RATE x its input


class VAE:
    """Core's VAE as the flow uses it: encode (1, T, T, 3) -> (1, 192, T / 8, T / 8), the pixels packed by
    pixel_unshuffle; decode the exact inverse, channels-last."""
    latent_channels = 3 * 8 * 8

    def __init__(self, calls):
        self.calls = calls

    def encode(self, pixels):
        self.calls.append("encode")
        return F.pixel_unshuffle(pixels.movedim(-1, 1), 8)

    def decode(self, latent):
        self.calls.append("decode")
        return F.pixel_shuffle(latent.float(), 8).movedim(1, -1)


class Net:
    """The transformer: RATE x its input, as the velocity, in its dtype."""
    baked_timesteps = BAKED
    baked_latent_size = LATENT

    def __init__(self, calls, fail=False):
        self.calls, self.seen, self.fail = calls, [], fail

    def __call__(self, x, index, transformer_options=None):
        if self.fail:
            raise RuntimeError("the transformer failed")
        self.calls.append("dit")
        self.seen.append((x.dtype, tuple(x.shape), index, transformer_options))
        return (x.float() * RATE).to(x.dtype)


class Stand:
    """The stand-ins in the flow's modules; calls: the order of encode / load / dit / decode."""

    def __init__(self, bcnodes, monkeypatch, fail=False):
        import comfy.model_management as mm

        self.pipe = bcnodes["pipelines.kandinsky_imagesr"]
        loader = bcnodes["models.kandinsky_imagesr.loader"]
        self.calls = []
        self.net, self.vae = Net(self.calls, fail), VAE(self.calls)
        self.patcher = types.SimpleNamespace(model=self.net, load_device=torch.device("cpu"))
        self.files = []
        monkeypatch.setattr(bcnodes["models.kandinsky_imagesr.weights"], "path",
                            lambda key, name: self.files.append((key, name)) or f"/{key}/{name}")
        monkeypatch.setattr(loader, "dit", lambda path: self.patcher)
        monkeypatch.setattr(loader, "vae", lambda path: self.vae)
        monkeypatch.setattr(self.pipe, "_check_device", lambda device: None)
        monkeypatch.setattr(mm, "load_models_gpu", lambda models, **kw: self.calls.append("load"))
        monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", lambda: None)
        monkeypatch.setattr(mm, "intermediate_device", lambda: torch.device("cpu"))

    def run(self, image, factor=4, creativity=4, overlap=0.25, attention="comfyui"):
        return self.pipe.upscale(image, "model.safetensors", "vae.safetensors", factor, creativity, overlap, attention)


@pytest.fixture
def stand(bcnodes, monkeypatch):
    return Stand(bcnodes, monkeypatch)


def official_window(height, width, *, top, bottom, left, right):
    wy = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(height) / height)
    wx = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(width) / width)
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2:] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2:] = 1.0
    return wy[:, None] * wx[None, :]


def official_positions(length, tile, stride):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def official(image, factor, t, index, overlap):
    """pipeline.py __call__ on one (H, W, 3) image in 0..1, float32, with the stand-ins as transformer and VAE."""
    net, vae = Net([]), VAE([])
    tensor = image.permute(2, 0, 1).unsqueeze(0).float().clamp(0.0, 1.0)
    lq_tile = TILE // factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    _, _, height, width = tensor.shape
    padded = F.pad(tensor, (0, max(0, lq_tile - width), 0, max(0, lq_tile - height)), mode="replicate")
    tops = official_positions(padded.shape[-2], lq_tile, stride)
    lefts = official_positions(padded.shape[-1], lq_tile, stride)
    accumulator = torch.zeros(1, 3, padded.shape[-2] * factor, padded.shape[-1] * factor)
    weights = torch.zeros(1, 1, padded.shape[-2] * factor, padded.shape[-1] * factor)
    for row in range(len(tops)):
        for col in range(len(lefts)):
            tile = padded[:, :, tops[row]:tops[row] + lq_tile, lefts[col]:lefts[col] + lq_tile]
            if factor != 1:
                tile = F.interpolate(tile, size=(TILE, TILE), mode="bicubic", align_corners=False)
            tile = tile.clamp(0.0, 1.0)
            lq = vae.encode(tile.movedim(1, -1)).float() * 0.3611  # _encode
            prediction = net(lq.unsqueeze(2).to(torch.bfloat16), index).squeeze(2).float()
            decoded = vae.decode(((lq - t * prediction) / 0.3611)).movedim(-1, 1)  # _decode, the stand-in's
            window = official_window(TILE, TILE, top=row == 0, bottom=row == len(tops) - 1, left=col == 0,
                                     right=col == len(lefts) - 1)[None, None]
            top_hr, left_hr = tops[row] * factor, lefts[col] * factor
            accumulator[:, :, top_hr:top_hr + TILE, left_hr:left_hr + TILE] += decoded * window
            weights[:, :, top_hr:top_hr + TILE, left_hr:left_hr + TILE] += window
    out = (accumulator / weights.clamp_min(1e-6))[:, :, :height * factor, :width * factor]
    return out[0].permute(1, 2, 0)


def images(*shape, seed=0):
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("factor, height, width", [(1, 40, 56), (1, 10, 12), (2, 21, 30), (4, 10, 13), (4, 3, 5)])
def test_equals_the_official_loop(stand, factor, height, width):
    image = images(1, height, width, 3, seed=factor)
    out = stand.run(image, factor=factor, creativity=3)
    t = {1: 0.035, 2: 0.134, 4: 0.2255}[factor]  # creativity 3
    index = BAKED.index(t)
    assert out.shape == (1, height * factor, width * factor, 3) and out.dtype == torch.float32
    assert torch.allclose(out[0], official(image[0], factor, t, index, 0.25), atol=2e-6)
    assert stand.files == [("diffusion_models", "model.safetensors"), ("vae", "vae.safetensors")]


def test_x1_without_velocity_gives_the_image_back(stand, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "RATE", 0.0)
    image = images(1, 40, 56, 3, seed=3)
    assert torch.allclose(stand.run(image, factor=1)[0], image[0], atol=1e-6)


@pytest.mark.parametrize("factor, height, width", [(1, 32, 48), (1, 40, 40), (2, 20, 33), (4, 30, 9)])
def test_overlap_0_leaves_no_seam(stand, monkeypatch, factor, height, width):
    monkeypatch.setattr(sys.modules[__name__], "RATE", 0.0)
    constant = torch.full((1, height, width, 3), 0.5)
    out = stand.run(constant, factor=factor, overlap=0.0)
    assert out.shape == (1, height * factor, width * factor, 3)
    assert torch.allclose(out, torch.full_like(out, 0.5), rtol=0, atol=1e-6)
    if factor == 1:
        image = images(1, height, width, 3, seed=9)
        assert torch.allclose(stand.run(image, factor=1, overlap=0.0), image, rtol=0, atol=1e-6)


def test_the_transformer_gets_each_tile_at_the_baked_row(stand):
    stand.run(images(1, 10, 13, 3), factor=4, creativity=4)  # 3 x 4 tiles
    assert len(stand.net.seen) == 12
    assert all(seen == (torch.bfloat16, (1, VAE.latent_channels, 1, LATENT, LATENT), BAKED.index(0.244), {})
               for seen in stand.net.seen)


def test_each_step_runs_over_the_tiles_of_an_image(stand):
    image = images(2, 10, 13, 3, seed=5)
    out = stand.run(image, factor=4)
    image_calls = ["encode"] * 12 + ["load"] + ["dit"] * 12 + ["decode"] * 12
    assert stand.calls == image_calls * 2
    for i in range(2):
        assert torch.allclose(out[i], official(image[i], 4, 0.244, BAKED.index(0.244), 0.25), atol=2e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_comes_back_in_its_dtype(stand, bcnodes, dtype):
    float_frame = bcnodes["libs.image"].float_frame
    levels = torch.randint(0, 256, (2, 10, 13, 3), generator=torch.Generator().manual_seed(4)).float() / 255
    for half in (levels.to(dtype), images(2, 10, 13, 3, seed=6).to(dtype)):
        out = stand.run(half, factor=2)
        full = stand.run(torch.stack([float_frame(frame) for frame in half]), factor=2)
        assert out.dtype == dtype and full.dtype == torch.float32
        assert torch.equal(out, full.to(dtype))


def test_an_image_that_is_not_rgb_is_refused_before_any_load(bcnodes, stand, monkeypatch):
    monkeypatch.setattr(bcnodes["models.kandinsky_imagesr.loader"], "dit", lambda path: pytest.fail("loaded"))
    with pytest.raises(ValueError, match="takes RGB images; this one has 4 channels: drop the alpha channel first"):
        stand.run(images(1, 8, 8, 4))


def test_a_device_without_cuda_is_refused_before_any_load(bcnodes, monkeypatch):
    import comfy.model_management as mm

    pipe = bcnodes["pipelines.kandinsky_imagesr"]
    loader = bcnodes["models.kandinsky_imagesr.loader"]
    monkeypatch.setattr(loader, "dit", lambda path: pytest.fail("loaded"))
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"))
    with pytest.raises(RuntimeError, match=r"needs a CUDA GPU with bfloat16 .*; ComfyUI runs on cpu: run it on such a GPU"):
        pipe.upscale(images(1, 8, 8, 3), "m", "v", 4, 4, 0.25, "comfyui")


def test_nan_is_refused_naming_the_image(stand):
    image = images(2, 10, 13, 3)
    image[1, 3, 4, 0] = float("nan")
    with pytest.raises(ValueError, match="image 1 of the batch holds NaN or infinity"):
        stand.run(image)


class Override:
    """Patch Sage Attention's SageOverride as the flow uses it."""

    def __init__(self, calls):
        self.calls = calls

    def apply_model(self, executor, *args, **kwargs):
        self.calls.append("apply_model")
        return executor(*args, **kwargs)

    def start_run(self):
        self.calls.append("start_run")

    def end_run(self):
        self.calls.append("end_run")


def test_sage_override_wraps_every_call(stand, monkeypatch):
    override = Override(stand.calls)
    monkeypatch.setattr(stand.pipe, "_sage", lambda device: override)
    out = stand.run(images(1, 10, 13, 3), factor=4, attention="sage")
    assert stand.calls[0] == "start_run" and stand.calls[-1] == "end_run"
    assert stand.calls.count("apply_model") == stand.calls.count("dit") == 12
    assert all(seen[3] == {"optimized_attention_override": override} for seen in stand.net.seen)
    assert torch.allclose(out[0], official(images(1, 10, 13, 3)[0], 4, 0.244, BAKED.index(0.244), 0.25), atol=2e-6)


def test_sage_run_ends_after_an_error(bcnodes, monkeypatch):
    stand = Stand(bcnodes, monkeypatch, fail=True)
    override = Override(stand.calls)
    monkeypatch.setattr(stand.pipe, "_sage", lambda device: override)
    with pytest.raises(RuntimeError, match="the transformer failed"):
        stand.run(images(1, 10, 13, 3), attention="sage")
    assert stand.calls[0] == "start_run" and stand.calls[-1] == "end_run"


@pytest.mark.parametrize("env", [None, "/workspace/triton"])
def test_sage_is_patch_sage_attentions_defaults(bcnodes, monkeypatch, env):
    if env is None:
        monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    else:
        monkeypatch.setenv("TRITON_CACHE_DIR", env)
    sage = bcnodes["libs.sage_attention"]
    asked = []
    monkeypatch.setattr(sage, "checked", lambda *args: asked.append(args) or types.SimpleNamespace(kwargs={}))
    override = bcnodes["pipelines.kandinsky_imagesr"]._sage(torch.device("cuda"))
    triton_cache = env or bcnodes["libs.download"].user_file("triton_cache")  # triton_cache on, as the node's default
    assert asked == [("auto", "auto", torch.device("cuda"), triton_cache)]
    assert isinstance(override, sage.SageOverride) and override.previous is None and override.nan_guard
    assert not override.stats.verbose
