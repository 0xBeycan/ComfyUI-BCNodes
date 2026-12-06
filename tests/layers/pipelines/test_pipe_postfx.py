"""The PostFx flows (pipelines/postfx.py) with postfx's own catalogs and a stand-in for its processing, no ComfyUI:

  - apply_look: an all-zero mask counts as no mask (the look everywhere); LoadImage's placeholder for an image
    without alpha (a zero 64x64 mask on an image of another size) silently, any other all-zero mask with a
    warning; a mask with white limits the look to it;
  - signature_sheet: the contact sheet goes through a lossless PNG file, never a JPEG.
"""

import logging
import os

import numpy as np
import pytest
import torch

postfx = pytest.importorskip("postfx")


@pytest.fixture
def fx(bcnodes):
    return bcnodes["pipelines.postfx"]


@pytest.fixture
def halved(monkeypatch):
    """postfx.process as a stand-in: every pixel halved."""
    monkeypatch.setattr(postfx, "process", lambda src, look, cond, strength, seed: src * 0.5)


def apply(fx, image, mask):
    return fx.apply_look(image, "none", "neutral", 1.0, 0, "fixed", fx.neutral_look(), mask)[0]


def test_loadimages_placeholder_is_no_mask_without_a_warning(fx, halved, caplog):
    image = torch.full((1, 128, 96, 3), 0.8)
    with caplog.at_level(logging.WARNING):
        out = apply(fx, image, torch.zeros(1, 64, 64))
    assert torch.allclose(out, image * 0.5) and not caplog.records


def test_any_other_all_zero_mask_applies_everywhere_with_a_warning(fx, halved, caplog):
    image = torch.full((1, 128, 96, 3), 0.8)
    with caplog.at_level(logging.WARNING):
        out = apply(fx, image, torch.zeros(1, 128, 96))
    assert torch.allclose(out, image * 0.5)
    assert "PostFx Apply: the mask is all zero (1x128x96)" in caplog.text and "whole image" in caplog.text


def test_a_mask_limits_the_look(fx, halved, caplog):
    image = torch.full((1, 8, 8, 3), 0.8)
    mask = torch.zeros(1, 8, 8)
    mask[:, :, 4:] = 1.0
    with caplog.at_level(logging.WARNING):
        out = apply(fx, image, mask)
    assert torch.allclose(out[:, :, :4], image[:, :, :4]) and torch.allclose(out[:, :, 4:], image[:, :, 4:] * 0.5)
    assert not caplog.records


def test_the_contact_sheet_goes_through_a_png(fx, monkeypatch):
    import postfx.sheet
    from PIL import Image

    paths = []

    def build_contact_sheet(src, out_path, **kwargs):
        paths.append(out_path)
        Image.fromarray((src * 255).round().astype(np.uint8)).save(out_path)

    monkeypatch.setattr(postfx.sheet, "build_contact_sheet", build_contact_sheet)
    image = torch.rand(1, 16, 24, 3)
    (sheet,) = fx.signature_sheet(image, "signature", "neutral", 1.0, 5)
    [path] = paths
    assert path.endswith(".png") and not os.path.exists(path)
    assert torch.equal(sheet, (image * 255).round() / 255)  # lossless: the 8-bit frame back exactly
