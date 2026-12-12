"""Camera encode (libs/camera/encode.py): a lower JPEG quality is further from the source, the chroma subsampling is the one asked for
(read back from the file), a bad quality or subsampling is an error."""

import io

import numpy as np
import pytest


@pytest.fixture
def en(bcnodes):
    return bcnodes["libs.camera.encode"]


@pytest.fixture
def u8():
    return (np.random.default_rng(0).random((48, 64, 3)) * 255).astype(np.uint8)


def test_quality_sets_the_loss(en, u8):
    lo, hi = en.jpeg_roundtrip(u8, 60, "4:4:4"), en.jpeg_roundtrip(u8, 95, "4:4:4")
    off = [float(np.abs(x.astype(float) - u8).mean()) for x in (lo, hi)]
    assert off[0] > off[1] > 0 and lo.shape == hi.shape == u8.shape and lo.dtype == np.uint8


@pytest.mark.parametrize("sub, code", [("4:4:4", 0), ("4:2:2", 1), ("4:2:0", 2)])
def test_subsampling(en, u8, sub, code, monkeypatch):
    from PIL import Image, JpegImagePlugin

    saved = {}
    real = Image.Image.save

    def save(self, fp, format=None, **kw):
        real(self, fp, format, **kw)
        saved["bytes"] = fp.getvalue()

    monkeypatch.setattr(Image.Image, "save", save)
    en.jpeg_roundtrip(u8, 90, sub)
    assert JpegImagePlugin.get_sampling(Image.open(io.BytesIO(saved["bytes"]))) == code


def test_errors(en, u8):
    with pytest.raises(ValueError, match="subsampling '4:1:1'"):
        en.jpeg_roundtrip(u8, 90, "4:1:1")
    with pytest.raises(ValueError, match="outside 1-100"):
        en.jpeg_roundtrip(u8, 0, "4:2:0")
