"""nodes/camera.py, Camera Look's surface: the widgets, their defaults and advanced flags, an empty batch passed
through, and the config error a user sees."""

import pytest
import torch


@pytest.fixture
def node(bcnodes):
    return bcnodes["camera"].CameraLook()


def test_the_widgets_and_their_defaults(node):
    spec = node.INPUT_TYPES()
    req, opt = spec["required"], spec["optional"]
    assert list(req) == ["image", "camera", "strength", "clean", "noise", "seed", "batch_seed"]
    assert list(opt) == ["light", "batch", "config", "device"]
    assert req["camera"][1]["default"] == "none" and req["camera"][0][0] == "none"
    assert [req[k][1]["default"] for k in ("strength", "clean", "noise", "seed")] == [0.7, 0.5, 1.0, 0]
    assert req["batch_seed"][1]["default"] == "increment"
    assert all(opt[k][1]["advanced"] for k in opt)


def test_an_empty_batch_passes_through(node):
    empty = torch.zeros((0, 8, 8, 3))
    assert node.apply(empty, "phone/pixel11pro_main", 0.7, 0.5, 1.0, 0, "increment")[0] is empty


def test_a_config_that_is_not_an_object_says_what_to_write(node):
    with pytest.raises(ValueError, match="write a JSON object"):
        node.apply(torch.rand((1, 8, 8, 3)), "phone/pixel11pro_main", 0.7, 0.5, 1.0, 0, "increment", config="[1]")
