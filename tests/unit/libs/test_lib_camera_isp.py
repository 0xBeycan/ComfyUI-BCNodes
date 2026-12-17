"""Camera ISP (libs/camera/isp.py): the YCbCr pair round-trips; every op at strength 0 returns its input; luma NR
smooths a flat noisy patch and keeps a step edge; chroma NR lowers chroma noise and keeps luma; the local tone map
lifts shadows only; the black clip maps its percentile to 0 below 7 % white; sharpening overshoots an edge; the
sharpen radius rule holds sigma at 0.5 px and scales the amount."""

import pytest
import torch


@pytest.fixture
def li(bcnodes):
    return bcnodes["libs.camera.isp"]


@pytest.fixture
def img():
    return torch.rand(3, 40, 48, generator=torch.Generator().manual_seed(0))


def test_ycc_round_trip(li, img):
    assert torch.allclose(li.from_ycc(li.to_ycc(img)), img, atol=1e-5)


def test_strength_zero_is_identity(li, img):
    g = torch.Generator().manual_seed(0)
    for out in (li.chroma_nr(img, 0, 4), li.luma_nr(img, 0, 2), li.local_tone_map(img, 0, 0, 5), li.black_clip(img, 0),
                li.sharpen(img, 0, 1, 0), li.residual_noise(img, 0, 0, 2, g), li.blotch(img, 0, 6, g), li.hue_boost(img, 0)):
        assert out is img


def test_luma_nr_smooths_flat_keeps_edge(li):
    g = torch.Generator().manual_seed(1)
    x = torch.full((3, 40, 40), 0.4)
    x[:, :, 20:] = 0.8
    noisy = x + 0.01 * torch.randn(1, 40, 40, generator=g)
    out = li.luma_nr(noisy, 0.8, 3)
    assert out[1, 5:35, 3:15].std() < 0.5 * noisy[1, 5:35, 3:15].std()
    assert out[1, 20, 25] - out[1, 20, 14] > 0.35


def test_chroma_nr(li):
    g = torch.Generator().manual_seed(2)
    x = 0.4 + 0.05 * torch.randn(3, 64, 64, generator=g)
    out = li.chroma_nr(x, 1.0, 6)
    assert li.to_ycc(out)[1:].std() < 0.4 * li.to_ycc(x)[1:].std()
    assert torch.allclose(li.to_ycc(out)[0], li.to_ycc(x)[0], atol=1e-5)


def test_local_tone_map_lifts_shadows_only(li):
    x = torch.full((3, 32, 32), 0.18)
    x[:, :, :16] = 0.005
    out = li.local_tone_map(x, 1.0, 0.0, 2)
    assert out[1, 16, 2] > 1.8 * x[1, 16, 2] and out[1, 16, 30] == pytest.approx(0.18, rel=0.02)


def test_local_tone_map_has_no_halo_at_a_hard_edge(li):
    """A dark half next to a bright half: the lift right at the edge is the lift far from it (a Gaussian base
    bleeds the bright side's base into the dark pixels next to it and lifts them less)."""
    x = torch.full((3, 64, 256), 0.6)
    x[:, :, :128] = 0.004
    out = li.local_tone_map(x, 2.0, 1.0, 24)
    gain = out[1, 32] / x[1, 32]
    assert gain[126] > 0.9 * gain[20] and gain[130] < 1.1 * gain[230]


def test_black_clip_and_sharpen(li):
    x = torch.linspace(0.02, 1.0, 400).view(1, 20, 20).expand(3, 20, 20).contiguous()
    out = li.black_clip(x, 1.0)
    assert float(out.min()) == 0.0 and torch.equal(out[x >= 0.07], x[x >= 0.07])
    edge = torch.full((3, 16, 32), 0.3)
    edge[:, :, 16:] = 0.7
    s = li.sharpen(edge, 1.0, 1.0, 0.0)
    assert s[1, 8, 16] > 0.7 and s[1, 8, 15] < 0.3


def test_sharpen_params(li):
    assert li.sharpen_params(2.0, 0.6, 2.0) == (1.0, 0.6)
    assert li.sharpen_params(1.0, 0.6, 4.0) == pytest.approx((0.5, 0.3))
