"""Pose Jitter's movement: one 3D pose turned slowly at its joints into a sequence of poses.

A pose is [131, 3], metres in the camera's axes (x right, y down, z away): the body's 20 points (keypoints.BODY_NAMES),
the left hand's 21, the right hand's 21, then the face's 69 as POSEDATA holds them (row 0 is the right heel). Every
function works on all frames at once, [F, ..., 3]. What the movement keeps to is in docs/guide/image.md, Pose Jitter.
Numpy only.
"""
import numpy as np

from .keypoints import (L_ANKLE, L_EAR, L_ELBOW, L_EYE, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, NECK, NOSE, R_ANKLE, R_EAR,
                        R_ELBOW, R_EYE, R_HIP, R_KNEE, R_SHOULDER, R_WRIST)

POINTS = 131
L_HAND, R_HAND, FACE = range(20, 41), range(41, 62), range(63, 131)
HEAD = [NOSE, R_EYE, L_EYE, R_EAR, L_EAR, *FACE]
# Rows after the pose: where each wrist (right, left) would be if it were fixed to the torso, and to the head.
ON_TORSO, ON_HEAD = (131, 132), (133, 134)
UPPER_BODY = [NECK, R_SHOULDER, R_ELBOW, R_WRIST, L_SHOULDER, L_ELBOW, L_WRIST, *L_HAND, *R_HAND, *HEAD, *ON_TORSO,
              *ON_HEAD]

# Frames from one random value of a curve to the next: 1 to 2 seconds at 30 fps.
EASE_FRAMES = (30, 60)
# The largest movement of each curve at strength 1, in degrees (the hips' in metres). The order is the curves' seeds.
RANGE = {"hips": 0.02, "torso_roll": 3, "torso_pitch": 2, "torso_yaw": 4, "head_yaw": 18, "head_pitch": 8,
         "head_roll": 6, "r_knee": 8, "l_knee": 8, "r_arm_side": 8, "r_arm_front": 8, "r_elbow": 12,
         "l_arm_side": 8, "l_arm_front": 8, "l_elbow": 12}
HEAD_YAW, HEAD_PITCH, ELBOW = 70, 40, (5, 150)      # joint limits, degrees
# Metres from a limb's axis to its surface.
TORSO_R, HEAD_R, THIGH_R, SHIN_R, ARM_R = 0.12, 0.10, 0.07, 0.05, 0.04
TOUCH = 0.02        # a hand this near to a surface rests on it
HOLD = 0.7          # how much of a resting hand's movement is that of what it rests on


def _curve(seed, channel, frames):
    """[frames] in -1..1, from 0: eased between random values, the same start for any `frames`."""
    rng = np.random.default_rng([seed, channel])
    out = np.empty(frames)
    start, value = 0, 0.0
    while start < frames:
        length, target = int(rng.integers(*EASE_FRAMES)), rng.uniform(-1, 1)
        t = np.arange(min(length, frames - start)) / length
        out[start:start + len(t)] = value + (target - value) * t * t * (3 - 2 * t)
        start, value = start + length, target
    return out


def _dot(a, b):
    return (a * b).sum(-1, keepdims=True)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _rotate(points, pivot, axis, angle):
    """points [F, K, 3] turned by `angle` [F] radians around the unit `axis` [F, 3] through `pivot` [F, 3]."""
    v, k = points - pivot[:, None], np.broadcast_to(axis[:, None], points.shape)
    c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    return pivot[:, None] + v * c + np.cross(k, v) * s + k * _dot(k, v) * (1 - c)


def _axes(p):
    """The torso's (to its left, up, to its front), each [F, 3]."""
    up = _unit(p[:, NECK] - (p[:, R_HIP] + p[:, L_HIP]) / 2)
    across = p[:, L_SHOULDER] - p[:, R_SHOULDER]
    left = _unit(across - up * _dot(across, up))
    return left, up, np.cross(left, up)


def _within(move, start, low, high):
    """`move` cut so that start + move stays in low..high, or where `start` is when that is outside."""
    return np.clip(move, min(low - start, 0), max(high - start, 0))


def _reach(root, end, upper, lower, pole):
    """(middle, end) of a two-bone limb of lengths `upper` and `lower` from `root` towards `end`, bent towards
    `pole`; an `end` out of reach comes back to the nearest one within."""
    along = _unit(end - root)
    d = np.clip(np.linalg.norm(end - root, axis=-1, keepdims=True), abs(upper - lower) + 1e-6, upper + lower)
    a = (upper ** 2 - lower ** 2 + d ** 2) / (2 * d)
    side = pole - root
    side = _unit(side - along * _dot(side, along))
    return root + along * a + side * np.sqrt(np.maximum(upper ** 2 - a ** 2, 0)), root + along * d


def _from_axis(points, a, b):
    """[F, K, 3]: from the nearest place on the segments a-b [F, 3] to the points [F, K, 3]."""
    ab = (b - a)[:, None]
    v = points - a[:, None]
    return v - ab * np.clip(_dot(v, ab) / np.maximum(_dot(ab, ab), 1e-9), 0, 1)


def _push(points, start, obstacles, p, p0):
    """[F, 3]: the shift that takes points [F, K, 3] out of the obstacles (row a, row b, radius), read in `p`. A
    point may be as near as the radius, or as it was in the input pose (`start` [K, 3] in `p0`) when that is nearer.
    It leaves on the side it was on in the input pose: the side it is on now can be the far one."""
    shift = np.zeros((len(points), 3))
    for _ in range(4):                      # out of one obstacle can be into the next
        for a, b, radius in obstacles:
            side = _from_axis(start[None], _at(p0, a), _at(p0, b))
            allowed = np.minimum(np.linalg.norm(side, axis=-1, keepdims=True), radius)
            side = _unit(side)
            v = _from_axis(points + shift[:, None], _at(p, a), _at(p, b))
            inside, along = allowed ** 2 - _dot(v, v), _dot(v, side)
            step = np.where(inside > 1e-12, np.sqrt(np.maximum(along ** 2 + inside, 0)) - along, 0)
            shift += _unit((side * step).sum(1)) * step.max(1)
    return shift


def _at(p, rows):
    """[F, 3]: a row of `p`, or the middle of two."""
    return p[:, rows] if isinstance(rows, int) else (p[:, rows[0]] + p[:, rows[1]]) / 2


TORSO_AXIS = ((R_HIP, L_HIP), NECK, TORSO_R)
HEAD_BALL = ((R_EAR, L_EAR), (R_EAR, L_EAR), HEAD_R)
LEGS = {"r": (R_HIP, R_KNEE, R_ANKLE), "l": (L_HIP, L_KNEE, L_ANKLE)}
ARMS = {"r": (R_SHOULDER, R_ELBOW, R_WRIST, R_HAND), "l": (L_SHOULDER, L_ELBOW, L_WRIST, L_HAND)}


def _leg_axes(side):
    hip, knee, ankle = LEGS[side]
    return [(hip, knee, THIGH_R), (knee, ankle, SHIN_R)]


def jitter(start, frames, strength, seed):
    """[frames, 131, 3]: the pose `start` [131, 3] moved; frame 0 is `start`."""
    move = {name: _curve(seed, i, frames) * size * strength for i, (name, size) in enumerate(RANGE.items())}
    for name in move.keys() - {"hips"}:
        move[name] = np.radians(move[name])
    start = np.asarray(start, dtype=np.float64)
    p0 = np.concatenate([start, start[[R_WRIST, L_WRIST] * 2]])[None]
    p = np.repeat(p0, frames, axis=0)

    left, up, front = _axes(p)
    hips = left * move["hips"][:, None]
    p[:, [R_HIP, L_HIP, *UPPER_BODY]] += hips[:, None]
    middle = _at(p, (R_HIP, L_HIP))
    for axis, name in ((front, "torso_roll"), (left, "torso_pitch"), (up, "torso_yaw")):
        p[:, UPPER_BODY] = _rotate(p[:, UPPER_BODY], middle, axis, move[name])

    _move_head(p, p0, move)
    for side in LEGS:
        _move_leg(p, p0, side, move)
    for side in ARMS:
        _move_arm(p, p0, side, move)
    return p[:, :POINTS]


def _move_head(p, p0, move):
    left0, up0, front0 = _axes(p0)
    ears0 = _at(p0, (R_EAR, L_EAR))
    facing = p0[:, NOSE] - ears0
    ahead = _dot(facing, front0).item()
    yaw = np.arctan2(_dot(facing, left0).item(), ahead)
    pitch = np.arctan2(-_dot(facing, up0).item(), np.hypot(ahead, _dot(facing, left0).item()))
    turns = {"head_yaw": _within(move["head_yaw"], yaw, *np.radians((-HEAD_YAW, HEAD_YAW))),
             "head_pitch": _within(move["head_pitch"], pitch, *np.radians((-HEAD_PITCH, HEAD_PITCH))),
             "head_roll": move["head_roll"]}
    left, up, front = _axes(p)
    rows = [*HEAD, *ON_HEAD]
    pivot = _at(p, (R_EAR, L_EAR)) * 2 / 3 + p[:, NECK] / 3     # the top of the neck
    for axis, name in ((front, "head_roll"), (left, "head_pitch"), (up, "head_yaw")):
        p[:, rows] = _rotate(p[:, rows], pivot, axis, turns[name])


def _move_leg(p, p0, side, move):
    """The foot stays; the knee follows the hip and turns around the line from hip to ankle."""
    hip, knee, ankle = LEGS[side]
    thigh, shin = (np.linalg.norm(p0[0, a] - p0[0, b]) for a, b in ((hip, knee), (knee, ankle)))
    p[:, knee], end = _reach(p[:, hip], p[:, ankle], thigh, shin, p[:, knee])
    turned = _rotate(p[:, [knee]], p[:, hip], _unit(end - p[:, hip]), move[f"{side}_knee"])
    others = [axis for other in LEGS if other != side for axis in _leg_axes(other)]
    pole = turned[:, 0] + _push(turned, p0[0, [knee]], others, p, p0)
    p[:, knee], p[:, ankle] = _reach(p[:, hip], end, thigh, shin, pole)


def _move_arm(p, p0, side, move):
    shoulder, elbow, wrist, hand = ARMS[side]
    hand = list(hand)
    upper, lower = (np.linalg.norm(p0[0, a] - p0[0, b]) for a, b in ((shoulder, elbow), (elbow, wrist)))
    left, _, front = _axes(p)
    arm = [elbow, wrist, *hand]
    for axis, name in ((front, f"{side}_arm_side"), (left, f"{side}_arm_front")):
        p[:, arm] = _rotate(p[:, arm], p[:, shoulder], axis, move[name])

    # the elbow's hinge: square to the arm's plane, or, for a nearly straight arm, the one that bends it forward
    u, f = _unit(p[:, elbow] - p[:, shoulder]), _unit(p[:, wrist] - p[:, elbow])
    normal = np.cross(u, f)
    bent = np.clip(np.linalg.norm(normal, axis=-1, keepdims=True) / np.sin(np.radians(15)), 0, 1)
    hinge = _unit(_unit(normal) * bent + _unit(np.cross(u, front)) * (1 - bent))
    bend = np.arccos(np.clip(_dot(u, f)[0, 0], -1, 1))
    p[:, [wrist, *hand]] = _rotate(p[:, [wrist, *hand]], p[:, elbow], hinge,
                                   _within(move[f"{side}_elbow"], bend, *np.radians(ELBOW)))

    obstacles = [TORSO_AXIS, HEAD_BALL, *_leg_axes("r"), *_leg_axes("l")]
    if side == "l":                         # the right arm has moved already
        obstacles += [(R_SHOULDER, R_ELBOW, ARM_R), (R_ELBOW, R_WRIST, ARM_R)]
    out = p[:, elbow] + _push(p[:, [elbow]], p0[0, [elbow]], obstacles, p, p0)
    pole = p[:, shoulder] + _unit(out - p[:, shoulder]) * upper

    free = p[:, wrist].copy()
    held, hold = _held(p, p0, side)
    target = free + (held - free) * hold
    fingers = p[:, hand] - free[:, None]
    target = target + _push(target[:, None] + fingers, p0[0, hand], obstacles, p, p0)
    p[:, elbow], p[:, wrist] = _reach(p[:, shoulder], target, upper, lower, pole)
    p[:, hand] = p[:, wrist, None] + fingers


def _held(p, p0, side):
    """(where the wrist is carried [F, 3], how firmly 0..1) by what the hand touches in the input pose."""
    wrist, hand = ARMS[side][2], list(ARMS[side][3])
    if side == "l":
        gap = np.linalg.norm(p0[0, hand][:, None] - p0[0, list(R_HAND)][None], axis=-1).min()
        if gap < 2 * TOUCH:
            return p0[:, wrist] + p[:, R_WRIST] - p0[:, R_WRIST], 1.0
    row = "rl".index(side)
    carried = [(HEAD_BALL, p[:, ON_HEAD[row]]), (TORSO_AXIS, p[:, ON_TORSO[row]]),
               *((axis, np.broadcast_to(p0[:, wrist], p[:, wrist].shape)) for s in LEGS for axis in _leg_axes(s))]
    gaps = [np.linalg.norm(_from_axis(p0[:, hand], _at(p0, a), _at(p0, b)), axis=-1).min() - radius
            for (a, b, radius), _ in carried]
    nearest = int(np.argmin(gaps))
    return carried[nearest][1], HOLD if gaps[nearest] < TOUCH else 0.0
