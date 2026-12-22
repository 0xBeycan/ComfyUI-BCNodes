"""Pose Retarget (nodes/pose.py): the person's bone lengths at the photos' joint angles, frame 0 the input pose, the rest
on each pose, the feet's place, the mask over every pose, the hidden face of a turned head, and the inputs it cannot use."""
import numpy as np
import pytest
import torch

from _jitter_fakes import HEIGHT, SEATED, STANDING, WIDTH, keypoints_3d, mhr_pose_data, pack, pose_data

RAISED = {**STANDING, "elbow": (.42, -.55, 0), "wrist": (.45, -.82, -.05)}
SIDES = [(2, 3), (3, 4), (5, 6), (6, 7), (8, 9), (9, 10), (11, 12), (12, 13), (1, 2), (1, 5)]


def photos(*people):
    data = mhr_pose_data(people[0])
    return {**data, "frames": [mhr_pose_data(p)["frames"][0] for p in people]}


@pytest.fixture
def run(bcnodes):
    def run(person, targets, frames_per_pose=20, pose=None):
        return bcnodes["pose"].PoseRetarget().retarget(pose or pose_data(person), mhr_pose_data(person), targets,
                                                       frames_per_pose)
    return run


@pytest.fixture
def move(bcnodes):
    """The 3D poses, from the same rows the node hands on."""
    rows, lib = pack("pipelines.pose_sequence")._rows, pack("libs.pose.retarget")
    return lambda person, targets, n=20, on_feet=True: lib.retarget(rows(person), [rows(t) for t in targets], n, on_feet)


def turned(person, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return person @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T


def test_outputs(run):
    person = keypoints_3d(STANDING)
    pose = pose_data(person)
    images, mask, keys, out = run(person, photos(keypoints_3d(RAISED), keypoints_3d(SEATED)), pose=pose)
    assert images.shape == (41, HEIGHT, WIDTH, 3) and images.dtype == torch.float32
    assert mask.shape == (1, HEIGHT, WIDTH) and mask.dtype == torch.float32 and set(mask.unique().tolist()) == {0, 1}
    assert keys == "17, 37"
    assert list(out) == list(pose) and len(out["pose_metas"]) == len(out["detections"]) == 41
    for key in ("keypoints_body", "keypoints_left_hand", "keypoints_right_hand", "keypoints_face"):
        assert np.allclose(out["pose_metas_original"][0][key], pose["pose_metas_original"][0][key], atol=1e-5)
    assert torch.equal(images[0], pack("pipelines.pose").draw(pose)[0])


def test_the_gallery_takes_the_key_frames(run, bcnodes, comfy_runtime):
    person = keypoints_3d(STANDING)
    keys = run(person, photos(keypoints_3d(RAISED), keypoints_3d(SEATED)))[2]
    frames = torch.arange(41.0)[:, None, None, None].expand(41, 2, 2, 3) / 41
    gallery = bcnodes["image_comparer"].BatchGallery()
    picked = gallery.pick(frames, "", keys)["result"][0]
    assert torch.equal(picked, frames[[16, 36]])


def test_bones_keep_the_persons_length_and_take_the_photos_direction(move):
    person, tall = keypoints_3d(STANDING), keypoints_3d(RAISED) * 1.3
    out = move(person, [tall])
    rows = pack("pipelines.pose_sequence")._rows
    start, target = rows(person), rows(tall)
    for a, b in SIDES:
        assert np.allclose(np.linalg.norm(out[:, a] - out[:, b], axis=1), np.linalg.norm(start[a] - start[b]))
        there, wanted = out[-1, b] - out[-1, a], target[b] - target[a]
        assert np.allclose(there / np.linalg.norm(there), wanted / np.linalg.norm(wanted), atol=1e-6)


def test_the_persons_own_pose_moves_nothing(move):
    person = keypoints_3d(STANDING)
    out = move(person, [person * 1.2])
    assert np.allclose(out, out[:1], atol=1e-6)


def test_it_rests_on_each_pose_and_never_jumps(move):
    out = move(keypoints_3d(STANDING), [keypoints_3d(RAISED), keypoints_3d(SEATED)])
    keys = pack("libs.pose.retarget").key_frames(2, 20)
    for key in keys:
        assert np.allclose(out[key - 3:key + 4], out[key])
    steps = np.linalg.norm(np.diff(out[:, :20], axis=0), axis=-1).max(1)
    travelled = np.linalg.norm(out[keys[1], :20] - out[keys[0], :20], axis=-1).max()
    assert steps.max() < travelled / 4


@pytest.mark.parametrize("on_feet", [True, False])
def test_what_keeps_its_place(move, on_feet):
    out = move(keypoints_3d(STANDING), [keypoints_3d(SEATED) + (.5, -.3, 1)], on_feet=on_feet)
    if on_feet:
        middle = out[:, [10, 13]].mean(1)
        assert np.allclose(middle[-1, [0, 2]], middle[0, [0, 2]])
        assert np.isclose(out[-1, [10, 13, 18, 19], 1].max(), out[0, [10, 13, 18, 19], 1].max())
    else:
        assert np.allclose(out[-1, [8, 11]].mean(0), out[0, [8, 11]].mean(0))


def test_an_ankle_off_the_image_leaves_the_place_to_the_hips(run):
    person = keypoints_3d(STANDING)
    cut = pose_data(person)
    cut["pose_metas_original"][0]["keypoints_body"][[10, 13], 1] = 1.2
    body = run(person, photos(keypoints_3d(SEATED)), pose=cut)[3]["pose_metas_original"]
    hips = [m["keypoints_body"][[8, 11], :2].mean(0) for m in (body[0], body[-1])]
    assert np.allclose(*hips, atol=2e-3)


def test_the_head_turns_as_one_piece(move):
    person = keypoints_3d(STANDING)
    out = move(person, [turned(person, 60)])
    head = [0, 14, 15, 16, 17]
    apart = lambda p: np.linalg.norm(p[head][:, None] - p[head][None], axis=-1)
    assert np.allclose(apart(out[-1]), apart(out[0]), atol=1e-6)
    facing = out[-1, 0] - out[-1, [16, 17]].mean(0)
    assert np.isclose(abs(np.degrees(np.arctan2(facing[0], -facing[2]))), 60, atol=1)


def test_a_head_turned_away_shows_no_face(run):
    person = keypoints_3d(STANDING)
    last = run(person, photos(turned(person, 180)))[3]["pose_metas_original"][-1]
    assert (last["keypoints_face"][1:, 2] == 0).all() and (last["keypoints_body"][[0, 14, 15], 2] == 0).all()
    assert (last["keypoints_body"][[2, 5, 16, 17], 2] == 1).all()


def test_the_mask_covers_every_joint_of_every_frame(run):
    _, mask, _, out = run(keypoints_3d(STANDING), photos(keypoints_3d(RAISED), keypoints_3d(SEATED)))
    for meta in out["pose_metas_original"][1:]:
        for key in ("keypoints_body", "keypoints_left_hand", "keypoints_right_hand"):
            x, y = np.round(meta[key][:, :2] * (WIDTH, HEIGHT)).astype(int).T
            inside = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
            assert mask[0, y[inside], x[inside]].all()
    assert mask.mean() < .5


def test_the_largest_person_of_a_photo_is_taken(run):
    person, near, far = keypoints_3d(STANDING), keypoints_3d(RAISED), keypoints_3d(SEATED) * .4
    alone, among = photos(near), {**photos(near), "frames": mhr_pose_data(far, near)["frames"]}
    a, b = (run(person, t)[3]["pose_metas_original"][-1]["keypoints_body"] for t in (alone, among))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("broken, message", [
    (None, "target_mhr_pose_data"), ({"frames": []}, "holds no photo"), ("second empty", "photo 2")])
def test_inputs_it_cannot_use(run, broken, message):
    person = keypoints_3d(STANDING)
    if broken == "second empty":
        broken = {"frames": [*photos(person)["frames"], []]}
    with pytest.raises(ValueError, match=message):
        run(person, broken)
