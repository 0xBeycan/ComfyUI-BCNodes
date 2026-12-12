"""Camera film (libs/camera/film.py): the instant frame's card is card_mm x px per mm with the window's picture at
its offset; the picture is centre-cropped to the window's aspect; the rim darkens the window's edge; dust at 0
returns its input; rounded window corners show the paper, rounded card corners the matte; the date imprint is small,
orange and bottom right, and an undrawable character is an error."""

import pytest
import torch


@pytest.fixture
def fl(bcnodes):
    return bcnodes["libs.camera.film"]


def test_instant_frame_geometry(fl):
    img = torch.rand(3, 77, 120, generator=torch.Generator().manual_seed(0))
    g = torch.Generator().manual_seed(0)
    out = fl.instant_frame(img, (78.9, 76.8), (88.5, 107.5), (4.8, 5.4), (0.9, 0.9, 0.9), 0.0, 0.0, 0, g)
    cw = round(77 * 78.9 / 76.8)
    ppm = cw / 78.9
    assert out.shape == (3, round(107.5 * ppm), round(88.5 * ppm))
    ox, oy = round(4.8 * ppm), round(5.4 * ppm)
    left = (120 - cw) // 2
    assert torch.equal(out[:, oy:oy + 77, ox:ox + cw], img[:, :, left:left + cw])
    assert torch.allclose(out[:, -1, :], torch.full((3, out.shape[2]), 0.9))


def test_rim_and_dust(fl):
    img = torch.full((3, 50, 50), 0.6)
    g = torch.Generator().manual_seed(0)
    out = fl.instant_frame(img, (50, 50), (60, 70), (5, 5), (1.0, 1.0, 1.0), 0.5, 0.0, 0, g)
    assert out[0, 5, 30] < 0.4 and out[0, 30, 30] == pytest.approx(0.6, abs=1e-3)
    assert fl.dust(img, 0, 1.0, g) is img
    assert float(fl.dust(img, 5, 1.0, g).max()) > 0.6


def test_spread_failure_band_is_at_the_top(fl):
    img = torch.full((3, 100, 100), 0.2)
    out = fl.instant_frame(img, (50, 50), (50, 50), (0, 0), (1.0, 1.0, 1.0), 0.0, 1.0, 0, torch.Generator().manual_seed(1))
    assert float(out[:, 0].mean()) > 0.9 and torch.allclose(out[:, -1], torch.full((3, 100), 0.2))


def test_rounded_corners_show_paper_and_matte(fl):
    g = torch.Generator().manual_seed(0)
    out = fl.instant_frame(torch.zeros(3, 120, 120), (50, 50), (60, 80), (5, 5), (0.9, 0.9, 0.9), 0, 0, 0, g,
                           window_radius_mm=3.0, card_radius_mm=4.0, matte=(0.0, 1.0, 0.0))
    ppm = 120 / 50
    assert torch.allclose(out[:, 0, 0], torch.tensor([0.0, 1.0, 0.0]))  # outside the card's round corner: matte
    wy, wx = round(5 * ppm), round(5 * ppm)
    assert torch.allclose(out[:, wy, wx], torch.tensor([0.9, 0.9, 0.9]), atol=1e-3)  # the window's corner: paper
    assert float(out[:, wy + 60, wx + 60].max()) == 0.0  # the picture inside
    square = fl.instant_frame(torch.zeros(3, 120, 120), (50, 50), (60, 80), (5, 5), (0.9, 0.9, 0.9), 0, 0, 0, g)
    assert float(square[:, wy, wx].max()) == 0.0 and torch.allclose(square[:, 0, 0], torch.tensor([0.9, 0.9, 0.9]))


def test_date_stamp(fl):
    x = torch.full((3, 400, 600), 0.2)
    out = fl.date_stamp(x, "'98 7 14", (1.0, 0.45, 0.1), 1.0)
    diff = (out - x).abs().sum(0)
    ys, xs = torch.nonzero(diff > 0.05, as_tuple=True)
    assert ys.min() > 300 and xs.min() > 400  # bottom right
    assert int(ys.max() - ys.min()) < 0.04 * 400 + 4  # ~1.6 % of the height plus the glow
    lit = out[:, ys, xs]
    assert bool((lit[0] >= lit[1]).all() and (lit[1] >= lit[2]).all())  # orange, added as light
    assert fl.date_stamp(x, "", (1, 1, 1), 0) is x
    plain = fl.date_stamp(x, "8", (1.0, 0.45, 0.1), 0.0)
    assert int(((plain - x).abs().sum(0) > 0.05).sum()) < int((diff > 0.05).sum())
    with pytest.raises(ValueError, match="cannot be drawn"):
        fl.date_stamp(x, "12/05", (1, 1, 1), 0)


def test_diptych(fl):
    a, b = torch.ones(3, 40, 30), torch.full((3, 40, 30), 0.5)
    out = fl.diptych(a, b)
    gap = out.shape[2] - 60
    assert out.shape[1] == 40 and gap == round(0.025 * 60 / 0.975) and float(out[:, :, 30:30 + gap].max()) == 0.0
    assert torch.equal(out[:, :, :30], a) and torch.equal(out[:, :, 30 + gap:], b)
    assert fl.diptych(a.transpose(1, 2), b.transpose(1, 2)).shape == (3, 60 + gap, 40)  # landscape halves stack
    ramp = torch.linspace(0, 1, 30).view(1, 1, -1).expand(3, 40, 30)
    alone = fl.diptych(ramp)  # a batch of one: the next-frame stand-in, same orientation, not a mirror
    second = alone[:, :, 30 + gap:]
    assert torch.equal(second, fl.next_frame(ramp)) and float(second[0, 20, -1] - second[0, 20, 0]) > 0.5
    land = torch.linspace(0, 1, 40).view(1, -1, 1).expand(3, 40, 30).transpose(1, 2).contiguous()
    lower = fl.diptych(land)[:, 30 + gap:]  # stacked landscape halves: the lower one keeps its top at the top
    assert float(lower[0, 0].mean()) < float(lower[0, -1].mean()) + 1.0 and float(lower[0, :, -1].mean()) > float(lower[0, :, 0].mean())
