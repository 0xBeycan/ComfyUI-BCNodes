"""pipelines/quality_gate.py: a batch of more than one image is scored on its first image, with a console line
naming the frames not checked; the report and the badge show each threshold exactly, with the sign the check
uses (>= for sharpness / entropy, <= for blur / noise / clipping)."""

import logging

import pytest
import torch

pytest.importorskip("cv2")


@pytest.fixture
def qg(bcnodes):
    return bcnodes["pipelines.quality_gate"]


ARGS = dict(blur_threshold=0.4, blur_var_threshold=30.0, sharpness_threshold=15.0, noise_threshold=25.0,
            clipping_threshold=0.02, entropy_threshold=5.0)


def test_a_batch_names_the_frames_not_checked(qg, caplog):
    with caplog.at_level(logging.WARNING):
        qg.analyze(torch.rand(1, 64, 64, 3), "custom", "full image", **ARGS)
    assert caplog.text == ""
    with caplog.at_level(logging.WARNING):
        qg.analyze(torch.rand(4, 64, 64, 3), "custom", "full image", **ARGS)
    assert "frames 1-3" in caplog.text and "image list" in caplog.text


def test_the_condition_shows_the_exact_threshold(qg):
    check = qg.evaluate_lower("Entropy", 4.23, 5.0 * 0.85, qg.MARGIN_FACTOR)
    assert check.state == "marginal" and check.condition == ">= 4.25"
    upper = qg.evaluate_upper("Clipping", 0.01, 0.02 * 1.2, qg.MARGIN_FACTOR)
    assert upper.condition == "<= 0.024" and upper.margin == "<= 0.0336"


def test_the_report_carries_the_condition(qg):
    report = qg.analyze(torch.full((1, 64, 64, 3), 0.5), "wide / full-body", "full image", **ARGS)[2]
    assert "(need >= 4.25)" in report
