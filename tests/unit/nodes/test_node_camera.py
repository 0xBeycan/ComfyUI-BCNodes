"""Camera Look (nodes/camera.py): one node, its image in and out; every camera of its list runs, with the depth model
replaced by a ramp; the postfx colour reaches the picture; a config cannot make postfx read a file."""

import pytest
import torch


@pytest.fixture
def look(bcnodes, monkeypatch):
    def ramp(image, model, resolution, size=None):
        assert model == "v2-small"
        return torch.linspace(0, 1, image.shape[2]).view(1, 1, -1, 1).expand(1, image.shape[1], -1, 3)

    monkeypatch.setattr(bcnodes["pipelines.depth_anything"], "estimate", ramp)
    return bcnodes["camera"].CameraLook


@pytest.fixture
def image():
    return torch.rand(1, 24, 32, 3, generator=torch.Generator().manual_seed(0))


def test_the_surface(bcnodes, look):
    assert list(bcnodes["camera"].NODE_CLASS_MAPPINGS) == ["BC_CameraLook"] and look.RETURN_TYPES == ("IMAGE",)
    cameras, options = look.INPUT_TYPES()["required"]["camera"]
    assert options["default"] in cameras and len(cameras) == len(set(cameras)) == 43


def test_every_camera_runs(look, image):
    for camera in look.INPUT_TYPES()["required"]["camera"][0]:
        for flash in ("on", "off"):
            out = look().apply(image, camera, 1.0, flash, 1.0, 0)[0]
            assert out.shape[0] == 1 and out.shape[3] == 3 and out.dtype == torch.float32, camera
            assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0, camera


def test_the_preset_colour_reaches_the_picture(look, image):
    plain = look().apply(image, "camera/ff_50mm", 1.0, "off", 0.0, 0, config='{"look": {"vibrance": {"saturation": 1.0}}}')[0]
    grey = look().apply(image, "camera/ff_50mm", 1.0, "off", 0.0, 0, config='{"look": {"vibrance": {"saturation": 0.0}}}')[0]

    def spread(x):
        return float((x.amax(-1) - x.amin(-1)).mean())

    assert spread(grey) < 0.5 * spread(plain)


@pytest.mark.parametrize("config, says", [
    ('{"look": {"lut": {"path": "/etc/passwd"}}}', "lut not allowed"),
    ('{"look": {"theme": "../../secret"}}', "Camera Look: look: theme '../../secret' is not in its list"),
    ('{"isp": {"sharpness": 1}}', "unknown key 'iphone14_main.isp.sharpness'"),
])
def test_a_config_is_checked(look, image, config, says):
    with pytest.raises(ValueError, match=says):
        look().apply(image, "phone/iphone14_main", 1.0, "off", 0.0, 0, config=config)
