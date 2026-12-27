"""Camera Look on the real server: each camera validates and runs on a still and on a batch, the size unchanged;
an unknown config key comes back as the node's error."""

import pytest
from _prompt import N

CAMERAS = ("phone/iphone18pro_main", "phone/iphone18pro_front", "phone/pixel11pro_main", "phone/galaxys26ultra_main")


def _prompt(camera, batch_size, config=""):
    return {
        "1": N("EmptyImage", width=40, height=24, batch_size=batch_size, color=8355711),
        "2": N("BC_CameraLook", image=["1", 0], camera=camera, strength=0.7, clean=0.5, noise=1.0, seed=1,
               batch_seed="increment", light="auto", batch="auto", config=config, device="cpu"),
        "3": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["2", 0]),
    }


@pytest.mark.parametrize("camera", CAMERAS)
@pytest.mark.parametrize("batch_size", [1, 3])
def test_every_camera_keeps_the_size(comfy_server, camera, batch_size):
    result = comfy_server.run(_prompt(camera, batch_size))
    assert result.error is None, result.error
    assert result.outputs["3"]["value"] == [40024]


def test_an_unknown_config_key_is_the_nodes_error(comfy_server):
    result = comfy_server.run(_prompt(CAMERAS[0], 1, '{"sharpen": {"amnt": 1}}'))
    assert result.error is not None and "amnt" in str(result.error)
