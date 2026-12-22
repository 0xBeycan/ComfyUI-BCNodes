"""Pose Jitter (nodes/pose.py): its outputs' shapes, frame 0 the input pose to the pixel, the POSEDATA every reader of
Pose Detection's reads, the person picked among several, a hidden keypoint placed by SAM 3D Body, and the errors on
inputs it cannot use."""
import numpy as np
import pytest
import torch

from _jitter_fakes import HEIGHT, SEATED, STANDING, WIDTH, keypoints_3d, mhr_pose_data, pack, pose_data


@pytest.fixture
def run(bcnodes):
    def run(pose, mhr, frame_count=9, strength=1.0, seed=1):
        return bcnodes["pose"].PoseJitter().jitter(pose, mhr, frame_count, strength, seed)
    return run


@pytest.fixture
def person(bcnodes):
    return keypoints_3d(STANDING)


def test_outputs(run, person):
    pose = pose_data(person)
    images, out = run(pose, mhr_pose_data(person))
    assert images.shape == (9, HEIGHT, WIDTH, 3) and images.dtype == torch.float32
    assert list(out) == list(pose)
    assert len(out["pose_metas"]) == len(out["pose_metas_original"]) == len(out["detections"]) == 9
    first, start = out["pose_metas_original"][0], pose["pose_metas_original"][0]
    assert list(first) == list(start)
    for key in ("keypoints_body", "keypoints_left_hand", "keypoints_right_hand", "keypoints_face"):
        assert first[key].dtype == np.float32
        assert np.allclose(first[key], start[key], atol=1e-5)
        assert np.array_equal(out["pose_metas_original"][8][key][:, 2], start[key][:, 2])
    assert torch.equal(images[0], pack("pipelines.pose").draw(pose)[0])
    assert np.allclose(out["detections"][0]["bbox"], pose["detections"][0]["bbox"], atol=1e-2)


def test_the_input_is_left_as_it_was(run, person):
    pose = pose_data(person)
    before = pose["pose_metas_original"][0]["keypoints_body"].copy()
    run(pose, mhr_pose_data(person), strength=3.0)
    assert len(pose["pose_metas"]) == 1
    assert np.array_equal(pose["pose_metas_original"][0]["keypoints_body"], before)


def test_the_nearest_person_is_taken(run, person):
    other = keypoints_3d(SEATED) + np.array([.9, 0, 1.0])
    alone, among = (run(pose_data(person), mhr_pose_data(*people), 41)[1] for people in ((person,), (other, person)))
    assert np.array_equal(alone["pose_metas_original"][40]["keypoints_body"],
                          among["pose_metas_original"][40]["keypoints_body"])


def test_a_hidden_keypoint_does_not_bend_the_rest(run, person):
    pose, lost = pose_data(person), pose_data(person)
    lost["pose_metas_original"][0]["keypoints_body"][3] = (0, 0, .1)     # the right elbow, not found
    a, b = (run(p, mhr_pose_data(person), 41)[1]["pose_metas_original"][40]["keypoints_body"] for p in (pose, lost))
    assert np.allclose(np.delete(a, 3, 0), np.delete(b, 3, 0), atol=1e-3)


@pytest.mark.parametrize("break_it, message", [
    (lambda p, m: (None, m), "pose_data"),
    (lambda p, m: (p, None), "mhr_pose_data"),
    (lambda p, m: (p, {**m, "frames": [[]]}), "no person"),
    (lambda p, m: (p, {**m, "image_size": (640, 640)}), "same image"),
    (lambda p, m: ({**p, "pose_metas_original": p["pose_metas_original"] * 2}, m), "one image"),
])
def test_inputs_it_cannot_use(run, person, break_it, message):
    with pytest.raises(ValueError, match=message):
        run(*break_it(pose_data(person), mhr_pose_data(person)))
