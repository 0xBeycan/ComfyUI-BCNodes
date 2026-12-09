"""pipelines/krea2_control.py, Krea 2 Control Image Encode's flow, with the VAE a stand-in (core's VAE runs it in
tests/unit/nodes/test_node_krea2_control_runtime.py):

  - prepare: grayscale is the BT.601 luma repeated to RGB, rgb the first three channels (a one-channel image
    repeated); values clipped to 0..1; per_image_minmax (x - min) / (max - min + 1e-6) over the frame; invert 1 - x
    after it; the input frame never changed;
  - encode: one VAE call per image of the batch with that image alone, at the latent's pixel size (the VAE's
    compression x the latent's last two sides, 4-D or 5-D), resized by libs/resize (cover, centre crop, bicubic);
    the latents in batch order; a half image read frame by frame.
"""

import pytest
import torch


@pytest.fixture
def pipe(bcnodes):
    return bcnodes["pipelines.krea2_control"]


def test_grayscale_minmax_invert(pipe):
    frame = torch.rand(4, 5, 4)
    keep = frame.clone()
    gray = (frame[..., :3] * torch.tensor([0.299, 0.587, 0.114])).sum(-1, keepdim=True).clamp(0, 1)
    want = 1 - (gray - gray.min()) / (gray.max() - gray.min() + 1e-6)
    out = pipe.prepare(frame, "grayscale", "per_image_minmax", True)
    assert out.shape == (4, 5, 3) and torch.allclose(out, want.expand(4, 5, 3), atol=1e-7)
    assert torch.equal(frame, keep)


def test_rgb_none_clips(pipe):
    frame = torch.tensor([[[-0.5, 0.25, 1.5, 0.9]]])
    assert pipe.prepare(frame, "rgb", "none", False).tolist() == [[[0.0, 0.25, 1.0]]]
    assert pipe.prepare(frame[..., :1].abs(), "rgb", "none", True).tolist() == [[[0.5, 0.5, 0.5]]]
    assert torch.equal(frame, torch.tensor([[[-0.5, 0.25, 1.5, 0.9]]]))


def test_minmax_of_a_flat_frame_is_zero(pipe):
    assert (pipe.prepare(torch.full((2, 2, 3), 0.4), "grayscale", "per_image_minmax", False) == 0).all()


class VAE:
    def __init__(self):
        self.got = []

    def spacial_compression_encode(self):
        return 8

    def encode(self, pixels):
        self.got.append(pixels.clone())
        return torch.full((1, 16, 1, pixels.shape[1] // 8, pixels.shape[2] // 8), float(len(self.got)))


@pytest.mark.parametrize("latent", [torch.zeros(1, 16, 1, 3, 4), torch.zeros(2, 16, 3, 4)])
def test_encode_each_image_alone(pipe, latent):
    vae = VAE()
    image = torch.rand(3, 24, 32, 3)
    out = pipe.encode(vae, image, {"samples": latent}, "rgb", "none", False)["samples"]
    assert [tuple(p.shape) for p in vae.got] == [(1, 24, 32, 3)] * 3
    assert all(torch.equal(p[0], image[i]) for i, p in enumerate(vae.got))
    assert out.shape == (3, 16, 1, 3, 4) and [float(out[i].max()) for i in range(3)] == [1.0, 2.0, 3.0]


def test_encode_resizes_to_the_latent(pipe, bcnodes, monkeypatch):
    resize = bcnodes["libs.resize"]
    calls = []
    original = resize.resize_image

    def spy(image, mask, width, height, *args, **kwargs):
        calls.append((tuple(image.shape), width, height, args, kwargs))
        return original(image, mask, width, height, *args, **kwargs)

    monkeypatch.setattr(resize, "resize_image", spy)
    vae = VAE()
    image = (torch.rand(2, 50, 90, 3) * 255).round().div(255).half()
    out = pipe.encode(vae, image, {"samples": torch.zeros(1, 16, 1, 4, 5)}, "grayscale", "per_image_minmax", False)
    assert [c[:3] for c in calls] == [((1, 50, 90, 3), 40, 32)] * 2
    assert calls[0][3] == ("bicubic", "crop", "0, 0, 0", "center", 1, torch.device("cpu"))
    assert calls[0][4] == {"want_mask": False}
    assert [tuple(p.shape) for p in vae.got] == [(1, 32, 40, 3)] * 2 and all(p.dtype == torch.float32 for p in vae.got)
    assert out["samples"].shape == (2, 16, 1, 4, 5)
