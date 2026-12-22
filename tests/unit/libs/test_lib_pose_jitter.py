"""libs/pose/jitter.py, the 3D movement of Pose Jitter: frame 0 the input, bones that keep their length, planted feet,
slow curves without a jump, the joint limits, no hand, elbow or knee nearer to the body than it was or than its
thickness, hands that touch staying together, the seed, and a longer sequence continuing a shorter one."""
import numpy as np
import pytest

from _jitter_fakes import SEATED, STANDING, keypoints_3d, pack

BONES = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (8, 9), (9, 10), (11, 12), (12, 13), (0, 14), (14, 16), (8, 11)]
SEEDS = range(12)


def points(joints):
    """The [131, 3] layout: body 20, left hand 21, right hand 21, face 69."""
    split = pack("libs.pose.wan.pose2d_utils").split_kp2ds_for_aa
    coco = pack("models.pose.sapiens2_keypoints").to_coco133(keypoints_3d(joints)[None])[0].astype(np.float64)
    coco[23:91] = coco[0]
    return np.concatenate(split(coco, ret_face=True))


def lengths(p):
    return np.stack([np.linalg.norm(p[..., a, :] - p[..., b, :], axis=-1) for a, b in BONES], axis=-1)


def segment_distance(p, a, b):
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * ab, axis=-1)


@pytest.fixture
def jitter(bcnodes):
    return pack("libs.pose.jitter").jitter


@pytest.fixture(params=[STANDING, SEATED], ids=["standing", "seated"])
def start(request, bcnodes):
    return points(request.param)


def test_frame_0_is_the_input_and_strength_0_repeats_it(jitter, start):
    assert np.allclose(jitter(start, 81, 2.0, 3)[0], start, atol=1e-6)
    assert np.allclose(jitter(start, 9, 0.0, 3), start, atol=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("strength", [1.0, 3.0])
def test_bones_keep_their_length_and_feet_stay(jitter, start, seed, strength):
    out = jitter(start, 161, strength, seed)
    assert np.isfinite(out).all()
    assert np.allclose(lengths(out), lengths(start), atol=5e-3)
    assert np.allclose(out[:, [10, 13, 18, 19]], start[[10, 13, 18, 19]], atol=1e-2)


def test_everything_moves(jitter, start):
    moved = np.abs(jitter(start, 161, 1.0, 1) - start).max(axis=(0, 2))
    assert (moved[[0, 3, 4, 6, 7, 14, 16]] > .01).all()


@pytest.mark.parametrize("seed", SEEDS)
def test_no_frame_jumps(jitter, start, seed):
    out = jitter(start, 161, 1.0, seed)
    step = np.diff(out, axis=0)
    assert np.linalg.norm(step, axis=-1).max() < .02            # under 2 cm a frame
    assert np.linalg.norm(np.diff(step, axis=0), axis=-1).max() < .012
    assert np.linalg.norm(step[0], axis=-1).max() < .002        # starts from rest


@pytest.mark.parametrize("seed", SEEDS)
def test_nothing_sinks_into_the_body(jitter, start, seed):
    out = jitter(start, 161, 2.0, seed)
    for hand in (slice(20, 41), slice(41, 62)):
        for hip, knee in ((8, 9), (11, 12)):
            before = segment_distance(start[hand], start[None, hip], start[None, knee]).min()
            after = segment_distance(out[:, hand], out[:, hip, None], out[:, knee, None]).min()
            assert after > min(before, .07) - .01


def test_an_elbow_never_bends_backwards(jitter, bcnodes):
    straight = points({**STANDING, "elbow": (.20, -.19, 0), "wrist": (.22, .07, -.01)})
    for seed in SEEDS:
        out = jitter(straight, 161, 3.0, seed)
        upper, fore = out[:, 6] - out[:, 5], out[:, 7] - out[:, 6]
        across = out[:, 5] - out[:, 2]                          # right to left shoulder
        up = out[:, 1] - (out[:, 8] + out[:, 11]) / 2
        front = np.cross(across, up)
        front /= np.linalg.norm(front, axis=-1, keepdims=True)
        bend = fore / np.linalg.norm(fore, axis=-1, keepdims=True) - upper / np.linalg.norm(upper, axis=-1, keepdims=True)
        assert (bend * front).sum(-1).min() > -.1


def test_hands_that_touch_stay_together(jitter, bcnodes):
    clasped = points({**STANDING, "elbow": (.27, -.20, -.08), "wrist": (.03, -.12, -.28)})
    before = np.linalg.norm(clasped[4] - clasped[7])
    for seed in SEEDS:
        out = jitter(clasped, 161, 1.0, seed)
        assert np.abs(np.linalg.norm(out[:, 4] - out[:, 7], axis=-1) - before).max() < .04


def test_the_seed_decides_and_a_longer_run_continues(jitter, start):
    short = jitter(start, 41, 1.0, 5)
    assert np.array_equal(short, jitter(start, 41, 1.0, 5))
    assert np.allclose(short, jitter(start, 161, 1.0, 5)[:41], atol=1e-9)
    assert not np.allclose(short, jitter(start, 41, 1.0, 6))
