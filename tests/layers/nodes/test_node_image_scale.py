"""Image Scale By Aspect Ratio (nodes/image_scale.py) resamples in float32 (PIL's float images, one per channel),
not through 8 bit: settings that change nothing return the input's values, a soft mask keeps its sub-level values,
the letterbox fill is the background colour exactly, and an overshooting filter is clipped to [0, 1]. The background
colour is read only where a letterbox fills with it: crop and fill run with any text there."""

import pytest
import torch


@pytest.fixture
def scale(bcnodes):
    return bcnodes["image_scale"].ImageScaleByAspectRatio().scale


def test_identity_settings_return_the_input(scale):
    image = torch.rand(2, 24, 32, 3, generator=torch.Generator().manual_seed(0))
    mask = torch.rand(2, 24, 32, generator=torch.Generator().manual_seed(1))
    for method in ("lanczos", "bicubic", "nearest"):
        out, m = scale("original", 1, 1, "fill", method, "None", "None", 1024, "#000000", image=image, mask=mask)[:2]
        assert torch.allclose(out, image, atol=1e-6) and torch.allclose(m, mask, atol=1e-6), method


def test_letterbox_fill_and_clip(scale):
    image = torch.zeros(1, 16, 32, 3)
    image[:, :, ::2] = 1.0  # stripes: lanczos overshoots past 0 and 1
    out = scale("1:1", 1, 1, "letterbox", "lanczos", "None", "width", 24, "#336699", image=image)[0]
    assert out.shape == (1, 24, 24, 3)
    assert torch.allclose(out[0, 0, 0], torch.tensor([0x33, 0x66, 0x99]) / 255.0, rtol=0, atol=1e-7)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_the_background_colour_is_read_only_by_a_letterbox(scale):
    image = torch.rand(1, 16, 32, 3, generator=torch.Generator().manual_seed(2))
    for fit, colour in (("crop", "none"), ("fill", "")):
        assert scale("1:1", 1, 1, fit, "bicubic", "None", "width", 24, colour, image=image)[0].shape == (1, 24, 24, 3)
    with pytest.raises(ValueError, match="unknown color specifier"):
        scale("1:1", 1, 1, "letterbox", "bicubic", "None", "width", 24, "none", image=image)
