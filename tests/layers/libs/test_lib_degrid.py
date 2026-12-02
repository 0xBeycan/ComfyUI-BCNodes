"""VAE DeGrid (libs/degrid.py) on synthetic images:

  - a smooth image with an injected 2 px grid (columns, rows and a checkerboard, each with a slowly varying amplitude)
    comes back within a fraction of an 8-bit level of the image without it (a quarter inside, half at the edges),
    and the report finds each axis;
  - a clean image (smooth shading, 2-3 px textures, noise, edges, one-pixel lines) with skip_when_clean comes back as
    the input tensor itself, bit for bit, and is reported clean;
  - the same textures without the grid, skip_when_clean off, change by less than a quarter of an 8-bit level;
  - the notch is exact on flat areas and linear ramps (no change at all);
  - no pixel changes by more than the limit (manual), and auto's limit is never above it;
  - a batch: a clean image and a gridded one are each handled on their own, the alpha channel passes, the removed
    grid is 0.5 + 0.5 x correction / limit (grey on the clean image);
  - a float16 image comes back float16, the same as its float32 run within float16's step; a bfloat16 one too;
  - an image smaller than the Gaussian's reach is an error that says what to do.
"""

import math

import pytest
import torch
import torch.nn.functional as F

LEVEL = 1 / 255
SIZE = 128


@pytest.fixture
def dg(bcnodes):
    return bcnodes["libs.degrid"]


def axes(h=SIZE, w=SIZE):
    y = torch.arange(h, dtype=torch.float32)[:, None]
    x = torch.arange(w, dtype=torch.float32)[None, :]
    return y.expand(h, w), x.expand(h, w)


def smooth(seed, h=SIZE, w=SIZE):
    """(3, H, W) shading: low-frequency noise inside (0.25, 0.75)."""
    g = torch.Generator().manual_seed(seed)
    coarse = F.interpolate(torch.rand(1, 3, h // 16, w // 16, generator=g), size=(h, w), mode="bicubic", align_corners=True)
    return (0.25 + 0.5 * coarse[0]).clamp(0.25, 0.75)


def grid(h=SIZE, w=SIZE):
    """(H, W): columns 1.5, rows 1 and a checkerboard 2 levels alternating, their amplitude rising from half to full
    across the image."""
    y, x = axes(h, w)
    cx, cy = 1 - 2 * (x % 2), 1 - 2 * (y % 2)
    amp = 0.5 + 0.5 * torch.sigmoid((x - w / 2) / 12)
    return amp * LEVEL * (1.5 * cx + 1.0 * cy + 2.0 * cx * cy)


def textured(seed, h=SIZE, w=SIZE):
    """(3, H, W) a clean image with real fine detail: 2.2-3.5 px textures at several angles, fine noise, two edges
    and one-pixel lines."""
    g = torch.Generator().manual_seed(seed)
    y, x = axes(h, w)
    out = smooth(seed, h, w)
    for period, angle, a in ((2.2, 0.3, 0.03), (2.6, 1.2, 0.04), (3.1, 2.0, 0.04), (3.5, 2.7, 0.03)):
        phase = float(torch.rand(1, generator=g)) * 6.28
        out = out + a * torch.sin(2 * math.pi / period * (x * math.cos(angle) + y * math.sin(angle)) + phase)
    out = out + 0.02 * torch.randn(3, h, w, generator=g)
    out[:, 20:60, 15:100] += 0.3
    out[:, 75:115, 50:90] -= 0.25
    out[:, 30, 10:120] += 0.25
    out[:, 50:110, 64] -= 0.25
    return out.clamp(0, 1)


def batch(*frames):
    return torch.stack(frames).permute(0, 2, 3, 1).contiguous()


def test_an_injected_grid_is_removed(dg):
    clean = smooth(1)
    image = batch(clean + grid())
    out, removed, reports = dg.degrid(image, "manual", 0.02, True, True)
    err = out[0].permute(2, 0, 1) - clean
    assert float(err.square().mean().sqrt()) < 0.05 * LEVEL
    assert float(err[:, 12:-12, 12:-12].abs().max()) < 0.25 * LEVEL
    assert float(err.abs().max()) < 0.5 * LEVEL  # at the edges, where the shading is extrapolated
    r = reports[0]
    assert r.corrected and not r.clean
    # the RMS of each component over the image: amplitude x the RMS of its rising profile (about 0.78)
    for found, injected in zip(r.strength, (1.5, 1.0, 2.0)):
        assert 0.7 * injected * LEVEL < found < 0.85 * injected * LEVEL


def test_the_grid_is_removed_in_auto_mode_too(dg):
    clean = smooth(2)
    out, _, reports = dg.degrid(batch(clean + grid()), "auto", 0.02, True, False)
    assert float((out[0].permute(2, 0, 1) - clean).abs().max()) < 0.5 * LEVEL
    assert 4 * LEVEL < reports[0].limit <= 0.02  # the grid's peak is 4.5 levels


def test_a_clean_image_comes_back_bit_identical(dg):
    image = batch(textured(3), smooth(4))
    out, removed, reports = dg.degrid(image, "auto", 0.02, True, True)
    assert out is image
    assert all(r.clean and not r.corrected for r in reports)
    assert torch.equal(removed, torch.full((2, SIZE, SIZE, 3), 0.5))


@pytest.mark.parametrize("mode", ["manual", "auto"])
def test_fine_texture_without_a_grid_barely_changes(dg, mode):
    image = batch(textured(5))
    out, _, reports = dg.degrid(image, mode, 0.02, False, False)
    assert reports[0].corrected
    assert float((out - image).abs().max()) < 0.25 * LEVEL


def test_flat_areas_and_ramps_are_not_touched(dg):
    y, x = axes()
    image = batch(torch.stack((torch.full((SIZE, SIZE), 0.5), 0.2 + 0.004 * x, 0.1 + 0.003 * x + 0.002 * y)))
    out, _, reports = dg.degrid(image, "manual", 0.02, False, False)
    assert float((out - image).abs().max()) < 1e-6
    assert max(reports[0].strength) < 1e-6


def test_no_pixel_changes_by_more_than_the_limit(dg):
    image = batch(smooth(6) + 4 * grid())
    out, _, reports = dg.degrid(image, "manual", 0.005, False, False)
    assert float((out - image).abs().max()) <= 0.005 + 1e-6
    assert reports[0].limit == pytest.approx(0.005)
    _, _, auto = dg.degrid(image, "auto", 0.005, False, False)
    assert auto[0].limit <= 0.005


def test_a_batch_is_handled_image_by_image(dg):
    clean, gridded = smooth(7), smooth(8) + grid()
    rgba = batch(torch.cat((clean, torch.full((1, SIZE, SIZE), 0.3))), torch.cat((gridded, torch.full((1, SIZE, SIZE), 0.7))))
    out, removed, reports = dg.degrid(rgba, "manual", 0.02, True, True)
    assert [r.corrected for r in reports] == [False, True]
    assert torch.equal(out[0], rgba[0])
    assert torch.equal(out[..., 3], rgba[..., 3])
    alone, alone_removed, _ = dg.degrid(rgba[1:, ..., :3], "manual", 0.02, True, True)
    assert torch.equal(out[1:, ..., :3], alone)
    assert removed.shape == (2, SIZE, SIZE, 3) and torch.equal(removed[0], torch.full((SIZE, SIZE, 3), 0.5))
    assert torch.equal(removed[1:], alone_removed)
    # inside (0, 1) the output is not clamped, so the removed grid shows the correction exactly
    assert torch.allclose(removed[1], 0.5 + 0.5 * (rgba[1, ..., :3] - out[1, ..., :3]) / 0.02, atol=1e-5)
    assert dg.degrid(rgba, "manual", 0.02, True, False)[1] is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_a_half_image_keeps_its_dtype(dg, dtype):
    image = batch(smooth(9) + grid()).to(dtype)
    out, removed, _ = dg.degrid(image, "manual", 0.02, True, True)
    assert out.dtype == dtype and removed.dtype == dtype
    ref, _, _ = dg.degrid(image.float(), "manual", 0.02, True, True)
    step = 2 ** -11 if dtype == torch.float16 else 2 ** -8
    assert float((out.float() - ref).abs().max()) <= step


def test_an_image_too_small_for_the_notch_is_an_error(dg):
    with pytest.raises(ValueError, match="at least 27 px a side"):
        dg.degrid(torch.rand(1, 26, 40, 3), "auto", 0.02, True, True)
    out, removed, reports = dg.degrid(torch.rand(0, 26, 40, 3), "auto", 0.02, True, True)
    assert out.shape == (0, 26, 40, 3) and reports == []


def test_the_report_names_each_axis_in_levels(dg):
    _, _, reports = dg.degrid(batch(smooth(10) + grid(), smooth(11)), "auto", 0.02, True, False)
    text = dg.report_text(reports, "auto").splitlines()
    assert text[0].startswith("VAE DeGrid (auto)")
    assert text[1].startswith("image 1: x 1.") and "removed, limit 0.0" in text[1]
    assert text[2].startswith("image 2: x 0.00, y 0.00, checker 0.00") and text[2].endswith("clean, unchanged")
