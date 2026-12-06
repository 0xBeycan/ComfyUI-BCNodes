"""pipelines/quality_gate.py: every frame of a batch is checked on its own and gets its own verdict, report, badge
and scores, the same as that frame alone; a batch's report names the frame; an empty batch stops. The report and
the badge show each threshold exactly, with the sign the check uses (>= for sharpness / entropy, <= for blur /
noise / clipping)."""

import pytest
import torch

pytest.importorskip("cv2")


@pytest.fixture
def qg(bcnodes):
    return bcnodes["pipelines.quality_gate"]


ARGS = dict(blur_threshold=0.4, blur_var_threshold=30.0, sharpness_threshold=15.0, noise_threshold=25.0,
            clipping_threshold=0.02, entropy_threshold=5.0)


def analyze(qg, image, shot_type="custom"):
    return qg.analyze(image, shot_type, "full image", **ARGS)


def test_every_frame_of_a_batch_is_checked_on_its_own(qg):
    frames = [torch.full((1, 64, 64, 3), 0.5), torch.rand(1, 64, 64, 3, generator=torch.Generator().manual_seed(0))]
    alone = [analyze(qg, f)[0] for f in frames]
    batch = analyze(qg, torch.cat(frames))
    assert len(batch) == 2 and alone[0][1] == 0  # the flat frame fails on entropy
    for i, (one, own) in enumerate(zip(alone, batch)):
        assert own[1] == one[1] and own[3:] == one[3:]  # verdict and the five scores
        assert own[2] == one[2].replace("\n\n", f"\nFrame {i} of a 2-image batch\n\n", 1)
        assert own[0].tobytes() == one[0].tobytes()  # the badge


def test_a_single_image_report_names_no_frame(qg):
    assert "Frame" not in analyze(qg, torch.rand(1, 64, 64, 3))[0][2]


def test_an_empty_batch_stops(qg):
    with pytest.raises(ValueError, match="empty"):
        analyze(qg, torch.zeros(0, 64, 64, 3))


def test_the_condition_shows_the_exact_threshold(qg):
    check = qg.evaluate_lower("Entropy", 4.23, 5.0 * 0.85, qg.MARGIN_FACTOR)
    assert check.state == "marginal" and check.condition == ">= 4.25"
    upper = qg.evaluate_upper("Clipping", 0.01, 0.02 * 1.2, qg.MARGIN_FACTOR)
    assert upper.condition == "<= 0.024" and upper.margin == "<= 0.0336"


def test_the_report_carries_the_condition(qg):
    report = analyze(qg, torch.full((1, 64, 64, 3), 0.5), "wide / full-body")[0][2]
    assert "(need >= 4.25)" in report
