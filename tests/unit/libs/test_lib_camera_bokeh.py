"""Camera bokeh (libs/camera/bokeh.py): the thin-lens disc of a FF 50 mm f/1.8 at 1.5 m (0.958 mm, 2.66 % of
36 mm); no blur on the focus plane; the CoC map is unchanged by an affine change of the depth after the robust
renormalisation; a sharp red disc in front of a far blue plane keeps its interior red and leaves no red far out in
the background; the auto focus finds the near subject."""

import pytest
import torch


@pytest.fixture
def bk(bcnodes):
    return bcnodes["libs.camera.bokeh"]


def test_thin_lens(bk):
    b = bk.thin_lens_blur_mm(50, 1.8, 1.5)
    assert b == pytest.approx(0.958, abs=0.002) and b / 36 == pytest.approx(0.0266, abs=0.0002)
    with pytest.raises(ValueError, match="inside the focal length"):
        bk.thin_lens_blur_mm(50, 1.8, 0.04)


def test_no_blur_on_the_focus_plane(bk):
    lin = torch.rand(3, 32, 48, generator=torch.Generator().manual_seed(0))
    depth = torch.full((32, 48), 0.5)
    coc = bk.coc_radius(depth, 30.0, 0.5, 0.02, 1.0, 10.0)
    assert float(coc.abs().max()) == 0.0
    assert torch.allclose(bk.render(lin, coc, 3.0, 6), lin, atol=1e-6)


def test_coc_is_affine_invariant_after_renormalisation(bk):
    d = torch.rand(40, 40, generator=torch.Generator().manual_seed(2))
    a, b = bk.robust_normalise(d), bk.robust_normalise(0.7 * d + 0.2)
    assert torch.allclose(bk.coc_radius(a, 20, 0.4, 0.02, 1, 9), bk.coc_radius(b, 20, 0.4, 0.02, 1, 9), atol=1e-4)


def test_occlusion_red_disc_before_blue_plane(bk):
    h, w = 64, 64
    lin = torch.zeros(3, h, w)
    lin[2] = 0.5
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    disc = ((ys - 32) ** 2 + (xs - 32) ** 2) < 100
    lin[0][disc], lin[2][disc] = 0.8, 0.0
    depth = torch.where(disc, torch.tensor(0.9), torch.tensor(0.1))
    coc = bk.coc_radius(depth, 16.0, 0.9, 0.02, 1.0, 8.0)
    out = bk.render(lin, coc, 1.0, 6)
    assert out[0, 32, 32] == pytest.approx(0.8, abs=1e-3) and out[2, 32, 32] == pytest.approx(0.0, abs=1e-3)
    assert float(out[0, :, :6].max()) < 0.02  # no red halo far into the background


def test_auto_focus_finds_the_near_subject(bk):
    depth = torch.full((60, 80), 0.1)
    depth[15:45, 25:55] = 0.8
    focus, dead = bk.auto_focus(depth)
    assert focus == pytest.approx(0.8, abs=0.03) and 0.01 <= dead <= 0.08


def test_blade_polygon_and_round_disc(bk):
    disc = bk._kernel(10.0, torch.device("cpu"))
    hexa = bk._kernel(10.0, torch.device("cpu"), blades=6, roundness=0.0)
    assert disc.sum() == pytest.approx(1.0) and hexa.sum() == pytest.approx(1.0)
    assert int((hexa > 0).sum()) < int((disc > 0).sum())  # the polygon sits inside the circle
    assert torch.allclose(bk._kernel(10.0, torch.device("cpu"), blades=6, roundness=1.0), disc)


def test_cat_eye_cuts_the_outer_side(bk):
    k = bk._kernel(10.0, torch.device("cpu"), cat=(1.0, 0.0, 0.6))  # a point right of centre: cut on its right
    p = (k.shape[0] - 1) // 2
    assert float(k.sum()) < 0.95
    assert float(k[p, p + 9]) == 0.0 and float(k[p, p - 9]) > 0.0 and float(k[p + 9, p]) > 0.0


def test_cat_eye_render_dims_a_corner_highlight_only(bk):
    lin = torch.full((3, 80, 120), 0.05)
    lin[:, 8, 8] = lin[:, 40, 60] = 1.0
    coc = torch.full((80, 120), -6.0)
    plain = bk.render(lin, coc, 3.0, 3)
    cat = bk.render(lin, coc, 3.0, 3, cat_eye=0.6)
    assert float(cat[:, :20, :20].sum()) < float(plain[:, :20, :20].sum())  # the corner disc loses its outer part
    assert torch.allclose(cat[:, 30:50, 50:70], plain[:, 30:50, 50:70], atol=2e-3)  # the centre disc stays round


def test_highlight_boost_only_out_of_focus(bk):
    lin = torch.full((3, 40, 40), 0.05)
    lin[:, 20, 20] = 1.0
    sharp = bk.render(lin, torch.zeros(40, 40), 5.0, 3)
    assert torch.allclose(sharp, lin, atol=1e-6)
    blurred = bk.render(lin, torch.full((40, 40), -4.0), 5.0, 3)
    flat = bk.render(lin, torch.full((40, 40), -4.0), 1.0, 3)
    assert float(blurred.sum()) > 2 * float(flat.sum() - 0.05 * 3 * 1600) + 0.05 * 3 * 1600


def test_refine_depth_snaps_to_the_image_edge(bk):
    guide = torch.zeros(40, 40)
    guide[:, 20:] = 1.0  # the image's edge at x = 20
    soft = torch.linspace(0, 1, 40).view(1, -1).expand(40, 40).contiguous()  # a depth ramp across it
    out = bk.refine_depth(soft, guide, 4)
    assert float(out[20, 23] - out[20, 16]) > float(soft[20, 23] - soft[20, 16])  # steeper at the edge
