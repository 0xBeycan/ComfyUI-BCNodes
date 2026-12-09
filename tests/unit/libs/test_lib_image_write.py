"""libs/image_write.py write_image's PNG compression level: quality in steps of 20 (1-19 level 0, 20-39 1,
40-59 2, 60-79 3, 80-100 4); quality 0 is DEFAULT_QUALITY (90), so 4; Save Image With Caption's
PNG_QUALITY (100) is level 4. A TIFF written with save_metadata reads back with the prompt in EXIF
`Make` and the workflow in `ImageDescription`, a workflow larger than JPEG's 64 KB too. JPEG 2000 does
not use the value: every quality below 100 writes the same lossy file, 100 a lossless one. AVIF at 100
asks its writer for quality 100 (it has no lossless option) and full-resolution chroma (4:4:4); below 100 the
writer's own chroma subsampling."""

import json

import pytest


@pytest.fixture
def image_write(bcnodes):
    return bcnodes["libs.image_write"]


class RecordingImage:
    """Stands in for a PIL image: keeps the keyword arguments save() was called with."""

    def save(self, path, **kwargs):
        self.kwargs = kwargs


def png_level(image_write, quality):
    img = RecordingImage()
    image_write.write_image("out.png", img, None, False, None, quality)
    return img.kwargs["compress_level"]


@pytest.mark.parametrize("quality, level", [(1, 0), (19, 0), (20, 1), (39, 1), (40, 2), (59, 2), (60, 3), (79, 3),
                                            (80, 4), (90, 4), (100, 4), (0, 4)])
def test_png_level_steps_by_twenty_up_to_four(image_write, quality, level):
    assert png_level(image_write, quality) == level


def test_caption_saves_keep_level_four(bcnodes, image_write):
    assert png_level(image_write, bcnodes["pipelines.save_image"].PNG_QUALITY) == 4


def test_tiff_keeps_prompt_and_workflow(image_write, tmp_path):
    from PIL import Image

    prompt = {"1": {"class_type": "KSampler", "inputs": {"seed": 7}}}
    workflow = {"nodes": [{"id": i, "widgets_values": ["word " * 200]} for i in range(100)]}  # ~100 KB
    path = tmp_path / "out.tiff"
    image_write.write_image(str(path), Image.new("RGB", (8, 8), (10, 20, 30)), prompt, True, {"workflow": workflow}, 90)
    with Image.open(path) as image:
        exif = image.getexif()
    assert exif[0x010F] == "Prompt: " + json.dumps(prompt)
    assert exif[0x010E] == "Workflow: " + json.dumps(workflow)


def test_jpeg2000_lossy_below_100_lossless_at_100(image_write, tmp_path):
    import numpy as np
    from PIL import Image, features

    if not features.check("jpg_2000"):
        pytest.skip("Pillow built without OpenJPEG")
    pixels = np.random.default_rng(0).integers(0, 256, (24, 32, 3), dtype=np.uint8)
    for quality in (50, 95, 100):
        image_write.write_image(str(tmp_path / f"{quality}.jp2"), Image.fromarray(pixels), None, False, None, quality)
    assert (tmp_path / "50.jp2").read_bytes() == (tmp_path / "95.jp2").read_bytes()
    assert not np.array_equal(np.array(Image.open(tmp_path / "95.jp2")), pixels)
    assert np.array_equal(np.array(Image.open(tmp_path / "100.jp2")), pixels)


def test_avif_at_100_asks_quality_100(image_write, monkeypatch):
    # Neither AVIF writer (pillow_avif's, Pillow's own) reads `lossless`: it would encode at their default 75
    import sys
    import types

    monkeypatch.setitem(sys.modules, "pillow_avif", types.ModuleType("pillow_avif"))
    img = RecordingImage()
    image_write.write_image("out.avif", img, None, False, None, 100)
    assert img.kwargs["quality"] == 100 and "lossless" not in img.kwargs
    assert img.kwargs["subsampling"] == "4:4:4"
    image_write.write_image("out.avif", img, None, False, None, 90)
    assert img.kwargs["quality"] == 90 and "subsampling" not in img.kwargs


def test_avif_at_100_keeps_full_chroma(image_write, monkeypatch, tmp_path):
    # Pillow's own AVIF writer (pillow_avif stood in by nothing: Pillow's codec writes) takes the 4:4:4 at 100: a
    # one-pixel red / blue stripe pattern, which 4:2:0 halves, comes back closer than Pillow's default chroma gives
    import sys
    import types

    import numpy as np
    from PIL import Image, features

    if not features.check("avif"):
        pytest.skip("Pillow built without AVIF")
    monkeypatch.setitem(sys.modules, "pillow_avif", types.ModuleType("pillow_avif"))
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    pixels[:, 0::2, 0] = 255
    pixels[:, 1::2, 2] = 255
    image_write.write_image(str(tmp_path / "ours.avif"), Image.fromarray(pixels), None, False, None, 100)
    Image.fromarray(pixels).save(tmp_path / "default.avif", quality=100)

    def error(name):
        return np.abs(np.asarray(Image.open(tmp_path / name).convert("RGB"), dtype=np.int16) - pixels).mean()
    assert error("ours.avif") < error("default.avif")
