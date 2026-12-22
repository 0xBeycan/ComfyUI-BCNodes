"""Pose Jitter's and Pose Retarget's flow: the input pose lifted into 3D (its keypoints where Pose Detection found them,
as far from the camera as SAM 3D Body says), moved (libs/pose/jitter.py, libs/pose/retarget.py) and projected back into a
POSEDATA of one pose per frame.

MHR_POSE_DATA is ComfyUI core's (comfy_extras/nodes_sam3d_body.py): read here are image_size and, per person,
pred_keypoints_3d and pred_keypoints_2d (MHR70 order), pred_cam_t and focal_length.
"""
import numpy as np

from ..libs.pose.data import Detection, PoseData, PoseMeta
from ..libs.pose.jitter import FACE, HEAD, L_HAND, R_HAND, jitter
from ..libs.pose.keypoints import L_ANKLE, L_EYE, L_HIP, L_SHOULDER, LIMBS, NOSE, R_ANKLE, R_EYE, R_HIP, R_SHOULDER
from ..libs.pose.retarget import FACE_ROWS, faces_away, key_frames, retarget
from ..libs.pose.wan.pose2d_utils import AAPoseMeta, split_kp2ds_for_aa
from ..models.pose.sapiens2_keypoints import to_coco133

PARTS = [20, 41, 62]        # where the hands and the face start, after the body


def _rows(kp70):
    """[70, 3] in MHR70 order -> [131, 3] in the POSEDATA's parts, one after the other."""
    return np.concatenate(split_kp2ds_for_aa(to_coco133(np.asarray(kp70)[None, :70])[0], ret_face=True)).astype(np.float64)


def _person(mhr_pose_data, xy, seen, node):
    """The person of the first frame whose 2D keypoints lie nearest to the pose's seen body keypoints."""
    people = mhr_pose_data["frames"][0] if mhr_pose_data["frames"] else []
    if not people:
        raise ValueError(f"{node}: mhr_pose_data holds no person. Run SAM3D Body Prediction on an image with the "
                         "person on it.")
    rows = np.flatnonzero(seen[:20]) if seen[:20].any() else np.arange(20)

    def distance(person):
        found = _rows(np.pad(np.asarray(person["pred_keypoints_2d"], dtype=np.float32)[:70], ((0, 0), (0, 1))))
        return np.linalg.norm(found[rows, :2] - xy[rows], axis=1).mean()

    return min(people, key=distance)


class _Lifted:
    """The pose of one image in 3D, metres in the camera's axes, and its way back into the image."""

    def __init__(self, pose_data: PoseData, mhr_pose_data, node):
        metas = pose_data["pose_metas_original"]
        if len(metas) != 1:
            raise ValueError(f"{node}: pose_data holds {len(metas)} poses; it takes the pose of one image.")
        meta = metas[0]
        self.size = width, height = meta["width"], meta["height"]
        if tuple(mhr_pose_data["image_size"]) != (height, width):
            h, w = mhr_pose_data["image_size"]
            raise ValueError(f"{node}: pose_data is of a {width}x{height} image and mhr_pose_data of a {w}x{h} one. "
                             "Give Pose Detection and Run SAM3D Body Prediction the same image.")
        keypoints = np.concatenate([meta["keypoints_body"], meta["keypoints_left_hand"], meta["keypoints_right_hand"],
                                    meta["keypoints_face"]]).astype(np.float64)
        self.confidence = keypoints[:, 2]
        self.xy = xy = keypoints[:, :2] * (width, height)
        self.seen = seen = keypoints[:, 2] >= pose_data.get("draw_threshold", 0.5)
        person = _person(mhr_pose_data, xy, seen, node)

        self.focal = float(np.asarray(person["focal_length"]).reshape(-1)[0])
        self.centre = np.array([width / 2, height / 2])
        space = _rows(person["pred_keypoints_3d"]) + np.asarray(person["pred_cam_t"], dtype=np.float64).reshape(3)
        # ponytail: the face as a flat plate at the eyes' depth; SAM 3D Body's own face points when a reader needs its
        # relief
        space[list(FACE), 2] = space[[NOSE, R_EYE, L_EYE], 2].mean()
        seen[list(FACE)] = True
        space[seen, :2] = (xy[seen] - self.centre) * space[seen, 2:] / self.focal
        self.space = space

    def project(self, points):
        return points[..., :2] * self.focal / np.maximum(points[..., 2:], 1e-3) + self.centre


def pose_jitter(pose_data: PoseData, mhr_pose_data, frame_count, strength, seed) -> PoseData:
    """`pose_data` of one image -> the POSEDATA of `frame_count` poses, the first one the input's."""
    pose = _Lifted(pose_data, mhr_pose_data, "Pose Jitter")
    seen_at = pose.project(jitter(pose.space, frame_count, strength, seed))
    out = pose.xy + seen_at - seen_at[:1]       # a keypoint not seen keeps its place in the input too
    return _posedata(pose_data, out, np.broadcast_to(pose.confidence, out.shape[:2]), pose.seen, *pose.size)


def pose_retarget(pose_data: PoseData, mhr_pose_data, target_mhr_pose_data, frames_per_pose):
    """`pose_data` of one image and the people of other photos -> (the POSEDATA from the input's pose through each of
    theirs, the area [H, W] in 0..1 the poses cover, the frame each pose rests on, from 0)."""
    pose = _Lifted(pose_data, mhr_pose_data, "Pose Retarget")
    targets = [_rows(_largest(people, i)["pred_keypoints_3d"]) for i, people in
               enumerate(target_mhr_pose_data["frames"], 1)]
    if not targets:
        raise ValueError("Pose Retarget: target_mhr_pose_data holds no photo.")
    ankles = pose.xy[[R_ANKLE, L_ANKLE]]
    on_feet = bool(pose.seen[[R_ANKLE, L_ANKLE]].all() and ((ankles >= 0) & (ankles < pose.size)).all())
    moved = retarget(pose.space, targets, frames_per_pose, on_feet)
    xy = pose.project(moved)
    xy[0] = pose.xy
    # ponytail: SAM 3D Body says where a joint is, not whether it is hidden: a hand behind the back is drawn; the photos'
    # own pose_data would tell
    confidence = np.ones(xy.shape[:2])
    confidence[np.ix_(faces_away(moved), FACE_ROWS)] = 0
    confidence[0] = pose.confidence
    out = _posedata(pose_data, xy, confidence, pose.seen, *pose.size)
    return out, _area(moved[1:], pose), key_frames(len(targets), frames_per_pose)


def _largest(people, photo):
    if not people:
        raise ValueError(f"Pose Retarget: no person was found on photo {photo} of target_mhr_pose_data. Take it out, or "
                         "use one with the person on it.")

    def size(person):
        points = np.asarray(person["pred_keypoints_2d"])[:70]
        return np.ptp(points, axis=0).prod()

    return max(people, key=size)


# Metres from a bone to the outside of clothes and hair.
LIMB_R, HEAD_R = 0.10, 0.17


def _area(poses, pose: _Lifted):
    """[H, W] float32: the bodies of all `poses` [F, 131, 3], as thick lines on their bones."""
    import cv2

    width, height = pose.size
    out = np.zeros((height, width), dtype=np.uint8)
    torso = [R_SHOULDER, L_SHOULDER, L_HIP, R_HIP]
    lines = [limb for limb in LIMBS if not set(limb) & set(HEAD)]
    lines += [(torso[i], torso[i - 1]) for i in range(4)]
    for p, xy in zip(poses, pose.project(poses)):
        at = np.clip(np.round(xy), -2 ** 14, 2 ** 14).astype(np.int32)

        def radius(rows, metres, p=p):
            return max(int(np.ceil(metres * pose.focal / max(p[rows, 2].mean(), 0.1))), 1)

        cv2.fillConvexPoly(out, cv2.convexHull(at[torso]), 1)
        for limb in lines:
            cv2.line(out, at[limb[0]].tolist(), at[limb[1]].tolist(), 1, 2 * radius(list(limb), LIMB_R))
        for hand in (L_HAND, R_HAND):
            for point in at[list(hand)]:
                cv2.circle(out, point.tolist(), radius(list(hand), LIMB_R / 2), 1, -1)
        head = [NOSE, R_EYE, L_EYE, 16, 17]
        cv2.circle(out, at[head].mean(0).round().astype(int).tolist(), radius(head, HEAD_R), 1, -1)
    return out.astype(np.float32)


def _posedata(pose_data, xy, confidence, seen, width, height) -> PoseData:
    """The input's POSEDATA with the poses `xy` [F, 131, 2] (pixels) at `confidence` [F, 131], the box's edges moved with the
    seen keypoints'."""
    keypoints = np.concatenate([xy / (width, height), confidence[..., None]], axis=2).astype(np.float32)
    body, left, right, face = np.split(keypoints, PARTS, axis=1)
    metas: list[PoseMeta] = [
        {"width": width, "height": height, "keypoints_body": body[i], "keypoints_left_hand": left[i],
         "keypoints_right_hand": right[i], "keypoints_face": face[i]} for i in range(len(xy))]
    edges = np.concatenate([xy[:, seen].min(1), xy[:, seen].max(1)], axis=1)
    found = pose_data["detections"][0]
    boxes = np.asarray(found["bbox"], dtype=np.float64) + edges - edges[:1]
    detections: list[Detection] = [{"bbox": box, "score": found["score"], "persons": found["persons"]}
                                   for box in boxes.tolist()]
    return {**pose_data, "pose_metas": [AAPoseMeta.from_humanapi_meta(m) for m in metas], "pose_metas_original": metas,
            "detections": detections}
