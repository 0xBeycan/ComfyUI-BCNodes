"""Pose Retarget's movement: one person's 3D pose taken through the poses of others, every bone at that person's length.

A pose is [131, 3] as in jitter.py. A bone takes its direction from the target and its length from the person; the head
turns as one piece. What the poses keep to is in docs/guide/image.md, Pose Retarget. Numpy only.
"""
import numpy as np

from .jitter import FACE, HEAD, L_HAND, R_HAND, _dot, _unit
from .keypoints import (L_ANKLE, L_EAR, L_ELBOW, L_FOOT, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, NECK, NOSE, R_ANKLE, R_EAR,
                        R_ELBOW, R_FOOT, R_HIP, R_KNEE, R_SHOULDER, R_WRIST)

R_HEEL = 62
HIPS, EARS = 131, 132       # rows after the pose: the middle of the hips, the middle of the ears


def _hand(wrist, rows):
    return [(rows[0], wrist)] + [(rows[i], rows[0] if i % 4 == 1 else rows[i - 1]) for i in range(1, 21)]


# (row, the row it hangs on), a parent before its children
BONES = [(NECK, HIPS), (R_HIP, HIPS), (L_HIP, HIPS), (R_SHOULDER, NECK), (L_SHOULDER, NECK), (R_ELBOW, R_SHOULDER),
         (L_ELBOW, L_SHOULDER), (R_WRIST, R_ELBOW), (L_WRIST, L_ELBOW), (R_KNEE, R_HIP), (L_KNEE, L_HIP),
         (R_ANKLE, R_KNEE), (L_ANKLE, L_KNEE), (R_FOOT, R_ANKLE), (L_FOOT, L_ANKLE), (R_HEEL, R_ANKLE),
         *_hand(L_WRIST, L_HAND), *_hand(R_WRIST, R_HAND), (EARS, NECK), *((row, EARS) for row in HEAD)]
CHILD, PARENT = (np.array(rows) for rows in zip(*BONES))
FACE_ROWS = [NOSE, 14, 15, *FACE]                       # what a head turned away hides
HOLD = 0.4          # the part of a pose's frames that rest on it


def _with_middles(p):
    return np.concatenate([p, [(p[R_HIP] + p[L_HIP]) / 2, (p[R_EAR] + p[L_EAR]) / 2]])


def _head_axes(p):
    """[3, 3], rows: the head's left, up and front."""
    left = _unit(p[L_EAR] - p[R_EAR])
    front = p[NOSE] - p[EARS]
    front = _unit(front - left * _dot(front, left))
    return np.stack([left, np.cross(front, left), front])


def _build(root, directions, lengths):
    """[133, 3] from the middle of the hips, a unit vector and a length per bone."""
    p = np.zeros((133, 3))
    p[HIPS] = root
    for (row, parent), direction, length in zip(BONES, directions, lengths):
        p[row] = p[parent] + direction * length
    return p


def _slerp(a, b, t):
    """Unit vectors [N, 3] turned from a to b by the part t of the angle between them."""
    cos = np.clip(_dot(a, b), -1, 1)
    angle = np.arccos(cos)
    side = b - a * cos
    # opposite vectors: any way round is as short
    side = np.where(np.linalg.norm(side, axis=-1, keepdims=True) > 1e-6, side, np.cross(a, [0.0, 0.0, 1.0]) + 1e-6)
    return a * np.cos(angle * t) + _unit(side) * np.sin(angle * t)


def _anchor(p, on_feet):
    """What keeps its place: on the feet, their middle across and in depth, the lowest one in height; else the hips."""
    if not on_feet:
        return p[HIPS]
    x, _, z = (p[R_ANKLE] + p[L_ANKLE]) / 2
    return np.array([x, p[[R_ANKLE, L_ANKLE, R_FOOT, L_FOOT], 1].max(), z])


def key_frames(count, frames_per_pose):
    """The frame in the middle of each pose's rest, from 0."""
    rest = round(frames_per_pose * HOLD)
    return [(i + 1) * frames_per_pose - rest // 2 for i in range(count)]


def retarget(start, targets, frames_per_pose, on_feet=True):
    """[1 + targets * frames_per_pose, 131, 3]: from the pose `start` [131, 3] (frame 0) to each of the `targets` in turn,
    eased, resting on each. A target's face rows are not read. `on_feet`: the feet keep their place, else the hips."""
    start = _with_middles(np.asarray(start, dtype=np.float64))
    bones = start[CHILD] - start[PARENT]
    lengths = np.linalg.norm(bones, axis=1)
    head = PARENT == EARS
    keys = [(start[HIPS], _unit(bones))]
    for target in targets:
        target = _with_middles(np.asarray(target, dtype=np.float64))
        directions = _unit(target[CHILD] - target[PARENT])
        directions[head] = _unit(bones[head]) @ _head_axes(start).T @ _head_axes(target)
        built = _build(start[HIPS], directions, lengths)
        keys.append((start[HIPS] + _anchor(start, on_feet) - _anchor(built, on_feet), directions))

    moving = frames_per_pose - round(frames_per_pose * HOLD)
    out = [start]
    for (root_a, a), (root_b, b) in zip(keys, keys[1:]):
        for t in np.minimum(np.arange(1, frames_per_pose + 1) / moving, 1):
            t = t * t * (3 - 2 * t)
            out.append(_build(root_a + (root_b - root_a) * t, _slerp(a, b, t), lengths))
    return np.stack(out)[:, :131]


def faces_away(poses):
    """[F] bool: the head shows the camera its back (z grows away from the camera)."""
    return poses[:, NOSE, 2] > poses[:, [R_EAR, L_EAR], 2].mean(1)
