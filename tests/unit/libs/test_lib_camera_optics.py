"""Camera optics (libs/camera/optics.py): each op at strength 0 returns its input; vignetting falls monotonically
to 2^corner_ev at the corner; distortion k > 0 is barrel (a point near the corner moves toward the centre) and CA
moves red out and blue in; the flash keeps a centred subject at its rendered level with the ambient off and darkens
a far background by rho^-falloff (a 4 m wall behind a 1.5 m subject -2.8 EV), with a key it exposes a dark subject to
the key, and its flattening keeps a dark surface dark; the flash's hard shadow falls
f_px B (1/d_s - 1/d_b) px beside a near subject on the side away from the flash; the CCD smear lands in the clipped column only."""

import math

import pytest
import torch


@pytest.fixture
def op(bcnodes):
    return bcnodes["libs.camera.optics"]


@pytest.fixture
def lin():
    return torch.rand(3, 40, 60, generator=torch.Generator().manual_seed(0)) * 0.8


def test_strength_zero_is_identity(op, lin):
    g = torch.Generator().manual_seed(0)
    for out in (op.soft_lens(lin, 0, 0), op.point_bloom(lin, 2, 0), op.ghost(lin, 2, 0), op.ccd_smear(lin, 0, 3e4),
                op.purple_fringe(lin, 1.5, 0), op.distort(lin, 0, 0), op.vignette(lin, 0),
                op.light_leak(lin, 0, "auto", 0.25, g), op.motion_blur(lin, 0, 0)):
        assert out is lin


def test_vignette_monotone_to_the_corner(op):
    v = op.vignette(torch.ones(3, 41, 61), -2.0)[0]
    assert v[20, 30] == pytest.approx(1.0, abs=1e-3) and v[0, 0] == pytest.approx(0.25, rel=1e-3)
    diag = torch.stack([v[20 - i * 20 // 30, 30 - i] for i in range(31)])
    assert bool((diag[1:] <= diag[:-1] + 1e-6).all())


def test_barrel_moves_a_corner_point_inward_and_ca_splits_channels(op):
    img = torch.zeros(3, 81, 121)
    img[:, 10, 15] = 1.0
    out = op.distort(img, 0.05, 0.0)
    ys, xs = torch.nonzero(out[1] > 0.1, as_tuple=True)
    assert xs.float().mean() < 15 or ys.float().mean() < 10  # sampled from farther out, so the point lands nearer the centre
    ca = op.distort(img, 0.0, 0.01)
    centroid = lambda ch: float((ca[ch] * torch.arange(121).view(1, -1)).sum() / ca[ch].sum())
    assert centroid(0) < centroid(1) < centroid(2)  # red magnified outward (left of centre), blue shrunk inward


def test_flash_keeps_the_subject_and_darkens_the_background(op):
    lin = torch.full((3, 40, 60), 0.3)
    depth = torch.full((40, 60), 0.1)
    depth[10:30, 15:45] = 0.9
    out = op.flash_relight(lin, depth, -100.0, 0.0, 2.0, 0.0, 0.0, 0.8)
    assert out[:, 20, 30].mean() == pytest.approx(0.3, rel=0.02)
    assert out[:, 2, 2].mean() == pytest.approx(0.3 * min(0.9 / 0.1, 8.0) ** -2, rel=0.05)  # far plane at infinity
    # a wall at 4 m behind a 1.5 m subject (depth 0) gets (1.5 / 4)^2 of the subject's flash: -2.8 EV (track D 2.1)
    depth[depth < 0.5] = 0.0
    wall = op.flash_relight(lin, depth, -100.0, 0.0, 2.0, 0.0, 0.0, 0.8, subject_m=1.5, far_m=4.0)
    assert math.log2(float(wall[:, 2, 2].mean() / wall[:, 20, 30].mean())) == pytest.approx(-2.83, abs=0.02)
    no_depth = op.flash_relight(lin, None, 0.0, -100.0, 2.0, 0.6, 3.0, 0.8)
    assert torch.allclose(no_depth, lin, atol=1e-6)
    with pytest.raises(ValueError, match="nearer than bokeh.d_far_m"):
        op.flash_relight(lin, depth, 0.0, 0.0, 2.0, 0.0, 0.0, 0.8, subject_m=5.0, far_m=4.0)


def test_flash_exposes_a_dark_subject_to_its_key(op):
    # a night render leaves the subject at 0.01; a flash meters / is rated for the subject, not the render's level
    lin = torch.full((3, 40, 60), 0.002)
    lin[:, 10:30, 15:45] = 0.01
    depth = torch.full((40, 60), 0.1)
    depth[10:30, 15:45] = 0.9
    out = op.flash_relight(lin, depth, -4.0, 0.0, 2.0, 0.0, 0.0, 0.8, key=0.18)
    assert float(out[:, 15:25, 20:40].mean()) == pytest.approx(0.18, rel=0.05)
    assert float(out[:, 2, 2].mean()) < 0.18 * 8.0 ** -2 * 1.1  # the background still falls off
    centre = op.flash_relight(lin, None, -100.0, 0.0, 2.0, 0.0, 0.0, 0.8, key=0.18)  # no depth: the central half
    assert float(centre[:, 15:25, 20:40].mean()) == pytest.approx(0.18, rel=0.05)


def test_flash_flatten_keeps_a_dark_surface_dark(op):
    # a black dress (0.002) on a 0.2 subject: shading is flattened up to 2 EV, past that it is the surface's own
    lin = torch.full((3, 80, 80), 0.2)
    lin[:, 30:80, 20:60] = 0.002
    out = op.flash_relight(lin, None, -100.0, 0.0, 2.0, 1.0, 0.0, 0.8)
    assert float(out[:, 60, 40].mean()) < 0.002 * 4.0 * 1.01


def test_flash_shadow_offset_and_side(op):
    # track D 2.1: QuickSnap at 2 MP, f_px 1540, baseline 4 cm, subject 1.5 m before a wall at 2.5 m -> ~16 px
    m = torch.full((60, 200), 1 / 2.5)
    m[:, 60:100] = 1 / 1.5
    k = 1540 * 0.04
    right = op.flash_shadow(m, k, 0.0)  # flash right of the lens: the shadow falls on the wall left of the subject
    assert float(right[30, 60 - 16:60].min()) > 0.5 and float(right[30, 60 - 18 - 4:60 - 18].max()) < 0.5
    assert float(right[30, 100:].max()) == 0.0 and float(right[30, 60:100].max()) == 0.0
    up = op.flash_shadow(m.T.contiguous(), k, 90.0)  # flash above: the shadow falls below
    assert float(up[100:116, 30].min()) > 0.5 and float(up[:60, 30].max()) == 0.0
    assert float(op.flash_shadow(torch.full((20, 20), 0.5), k, 0.0).max()) == 0.0


def test_ccd_smear_only_in_the_clipped_column(op):
    lin = torch.full((3, 30, 40), 0.2)
    assert torch.equal(op.ccd_smear(lin, 8.7e-5, 3e4), lin)
    lin[:, 5:8, 12] = 1.0
    out = op.ccd_smear(lin, 8.7e-5, 3e4)
    assert out[1, 25, 12] > 0.2 + 0.1 and torch.equal(out[:, :, 13], lin[:, :, 13])


def test_ccd_smear_invisible_for_a_lamp(op):
    lin = torch.full((3, 30, 40), 0.2)
    lin[:, 5:8, 12] = 1.0
    assert (op.ccd_smear(lin, 8.7e-5, 30.0) - lin).abs().max() < 1e-3


def test_soft_lens_blurs_the_corner_more(op):
    img = torch.zeros(3, 61, 61)
    img[:, ::2, :] = 1.0
    out = op.soft_lens(img, 0.3, 2.0)
    assert out[1, 29:32, 28:33].std() > out[1, 1:4, 1:6].std()


def test_flash_lights_white_under_a_warm_ambient(op):
    warm = torch.tensor([1.4, 1.0, 0.55])
    lin = (torch.full((3, 40, 40), 0.1) * warm.view(3, 1, 1))
    rgb = warm / (warm * torch.tensor([0.2126, 0.7152, 0.0722])).sum()
    plain = op.flash_relight(lin, None, -4.0, 2.0, 2.0, 0.0, 0.0, 0.6)
    white = op.flash_relight(lin, None, -4.0, 2.0, 2.0, 0.0, 0.0, 0.6, rgb)
    ratio = lambda x: float(x[0].mean() / x[2].mean())
    assert ratio(plain) > 2.0 and ratio(white) < 1.2


def test_fisheye_projection_keeps_the_corners_and_bows_outward(op):
    img = torch.zeros(3, 81, 121)
    img[:, 40, 90] = 1.0  # halfway to the right edge on the centre row
    out = op.distort(img, 0.0, 0.0, "equidistant", 21.63 / 14)
    xs = torch.nonzero(out[1, 40] > 0.05).flatten().float()
    assert xs.mean() > 92  # the centre is magnified: a mid-radius point moves outward
    corner = torch.rand(3, 81, 121, generator=torch.Generator().manual_seed(0))
    for proj in ("equidistant", "equisolid", "stereographic"):
        assert torch.allclose(op.distort(corner, 0, 0, proj, 1.5)[:, 0, 0], corner[:, 0, 0], atol=1e-4)
    assert op.distort(corner, 0, 0, "rectilinear", 1.5) is corner
    with pytest.raises(ValueError, match="optics.projection 'fish'"):
        op.distort(corner, 0, 0, "fish", 1.5)


def test_shake_follows_the_one_over_focal_rule(op):
    assert op.shake_px(0.03, 1 / 26, 0, 26, 1800) == pytest.approx(1.5)  # 0.03 mm on 36 mm at t = 1 / focal
    assert op.shake_px(0.03, 1 / 3, 3, 26, 1800) == pytest.approx(0.03 / 3 * 26 / 36 * 1800 / 8)
    assert op.shake_px(0.03, None, 0, 26, 1800) == 0.0 and op.shake_px(0, 1.0, 0, 26, 1800) == 0.0


def test_point_lights_are_small_bright_blobs(op):
    for h in (100, 300):  # full size, and the quarter-size opening from 256 px up
        lin = torch.full((3, h, 400), 0.1)  # the opening's radius: 0.006 x 400 = 2 px
        lin[:, 20:23, 30:33] = 1.0      # a lamp
        lin[:, 60:, :] = 1.0            # a large white area
        m = op.point_lights(lin)
        assert m[21, 31] > 0.9 and float(m[60:, :].max()) == 0.0, h
