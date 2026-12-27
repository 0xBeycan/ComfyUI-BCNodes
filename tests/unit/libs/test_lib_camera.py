"""libs/camera, on small CPU frames:

  - the contrast curve holds black and white and the pivot, slope at most 1 at black (crushed blacks stay black);
  - clean flattens low-contrast fine texture and keeps a step edge's height;
  - chroma NR lowers chroma variance and leaves luma;
  - the noise: its sigma at mid grey is luma_dn at view scale 1 and falls by the box-average factor at f = 4; the
    clip's AR(1) fields keep sigma 1 and a lag-1 correlation of rho; the same seed draws the same fields;
  - the cut signature: a small shift of one picture is no cut, an unrelated picture is.
"""

import math

import pytest
import torch


@pytest.fixture
def cam(bcnodes):
    return {name: bcnodes[f"libs.camera.{name}"] for name in ("isp", "noise", "scene", "common")}


def test_the_contrast_curve_holds_black_white_and_the_pivot(cam):
    x = torch.tensor([0.0, 0.001, 0.45, 1.0])
    y = cam["isp"].contrast_curve(x, 0.3)
    assert y[0] == 0 and abs(float(y[2]) - 0.45) < 1e-6 and abs(float(y[3]) - 1.0) < 1e-6
    assert float(y[1]) <= 0.001 + 1e-7  # slope <= 1 at black: never lifted
    ramp = torch.linspace(0, 1, 1001)
    assert bool((cam["isp"].contrast_curve(ramp, 0.3).diff() >= 0).all())  # monotone
    assert torch.equal(cam["isp"].contrast_curve(ramp, 0.0), ramp)


def _texture_and_edge():
    g = torch.Generator().manual_seed(1)
    x = torch.full((3, 64, 64), 0.3)
    x[:, :, 32:] = 0.7
    return x + 0.01 * torch.randn((1, 64, 64), generator=g), x


def test_clean_flattens_fine_texture_and_keeps_an_edge(cam):
    noisy, base = _texture_and_edge()
    out = cam["isp"].clean(noisy, 1.0)
    assert float((out - base)[:, :, 4:28].std()) < 0.6 * float((noisy - base)[:, :, 4:28].std())
    step = float(out[:, :, 36:60].mean() - out[:, :, 4:28].mean())
    assert abs(step - 0.4) < 0.01
    assert torch.equal(cam["isp"].clean(noisy, 0.0), noisy)


def test_chroma_nr_lowers_chroma_variance_and_keeps_luma(cam):
    isp = cam["isp"]
    g = torch.Generator().manual_seed(2)
    x = (0.5 + 0.05 * torch.randn((3, 64, 64), generator=g)).clamp(0, 1)
    out = isp.chroma_nr(x, 1.0, 8.0)
    assert float(isp.to_ycc(out)[1:].std()) < 0.5 * float(isp.to_ycc(x)[1:].std())
    assert torch.allclose(isp.to_ycc(out)[0], isp.to_ycc(x)[0], atol=1e-5)


def test_photo_noise_sigma_at_mid_grey_follows_the_view_scale(cam):
    ln = cam["noise"]
    grey = torch.full((3, 256, 256), ln.MID_GREY)
    for f in (1.0, 4.0):
        fields = ln.draw(256, 256, 0.8, 12, f, torch.Generator().manual_seed(3), "cpu")
        out = ln.apply(grey, fields, 4.0, 0.0, 0.0, 0.8, f, 1.0)
        sigma = float(cam["common"].luma(out).std()) * 255
        expected = 4.0 * ln.seen(0.8, f)[1]
        assert abs(sigma - expected) < 0.1 * expected, (f, sigma, expected)
    assert ln.seen(0.8, 1.0)[1] == 1.0


def test_video_noise_keeps_its_sigma_and_drifts_with_rho(cam):
    ln = cam["noise"]
    video, previous, lags = ln.VideoNoise(0.85), None, []
    for t in range(30):
        n = video.step(ln.draw(64, 64, 0.8, 12, 1.0, torch.Generator().manual_seed(t), "cpu"))[0].clone()
        assert abs(float(n.std()) - 1.0) < 0.1
        if previous is not None:
            lags.append(float(torch.corrcoef(torch.stack([n.flatten(), previous.flatten()]))[0, 1]))
        previous = n
    assert abs(sum(lags) / len(lags) - 0.85) < 0.05


def test_the_same_seed_draws_the_same_fields(cam):
    ln = cam["noise"]
    a = ln.draw(40, 30, 1.0, 12, 2.0, torch.Generator().manual_seed(7), "cpu")
    b = ln.draw(40, 30, 1.0, 12, 2.0, torch.Generator().manual_seed(7), "cpu")
    assert a.shape == (ln.FIELDS, 40, 30) and torch.equal(a, b)


def test_a_small_shift_is_no_cut_and_another_picture_is(cam):
    sc = cam["scene"]
    g = torch.Generator().manual_seed(4)
    scene = cam["common"].blur(torch.rand((3, 128, 160), generator=g), 6.0)
    moved = torch.roll(scene, 2, dims=-1)
    other = cam["common"].blur(torch.rand((3, 128, 160), generator=torch.Generator().manual_seed(5)), 6.0) * 0.4
    assert not sc.is_cut(sc.cut_signature(scene), sc.cut_signature(moved))
    assert sc.is_cut(sc.cut_signature(scene), sc.cut_signature(other))


def test_measure_reads_a_dark_frame_darker_than_a_bright_one(cam):
    g = torch.Generator().manual_seed(6)
    bright = (0.6 + 0.1 * torch.rand((3, 96, 128), generator=g)).clamp(0, 1)
    dark = bright * 0.05
    assert cam["scene"].measure(dark)[0] < cam["scene"].measure(bright)[0]
    assert math.isclose(sum(cam["scene"].measure(bright)[2]), 1.0, abs_tol=1e-5)
