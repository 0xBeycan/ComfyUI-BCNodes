"""Image Quality Gate (nodes/image_quality_gate.py): every output is a list (OUTPUT_IS_LIST), one entry per frame, so
downstream nodes run once per frame as with an image list; a batch of one gives lists of one, the values of that
image."""

import pytest
import torch

pytest.importorskip("cv2")

ARGS = dict(shot_type="custom", blur_mode="full image", blur_threshold=0.4, blur_var_threshold=30.0,
            sharpness_threshold=15.0, noise_threshold=25.0, clipping_threshold=0.02, entropy_threshold=5.0)


@pytest.fixture
def node(bcnodes):
    return bcnodes["image_quality_gate"].ImageQualityGate


def test_every_output_is_a_list(node):
    assert node.OUTPUT_IS_LIST == (True,) * len(node.RETURN_TYPES)


def test_one_entry_per_frame(node, bcnodes):
    frames = torch.cat([torch.full((1, 48, 64, 3), 0.5), torch.rand(2, 48, 64, 3)])
    out = node().analyze(frames, **ARGS)
    assert len(out) == 8 and all(len(column) == 3 for column in out)
    assert all(badge.shape == (1, 310, 420, 3) for badge in out[0])
    alone = bcnodes["pipelines.quality_gate"].analyze(frames[1:2], *ARGS.values())[0]
    assert out[1][1] == alone[1] and out[4][1] == alone[4]
    assert out[1][0] == 0 and out[7][0] == 0.0  # the flat frame: entropy 0, FAIL


def test_a_batch_of_one_gives_lists_of_one(node):
    out = node().analyze(torch.full((1, 48, 64, 3), 0.5), **ARGS)
    assert [len(column) for column in out] == [1] * 8
    assert out[1] == [0] and out[2][0].startswith("FAIL") and torch.allclose(out[0][0][0, 5, 5], torch.tensor([170, 30, 30]) / 255.0)
