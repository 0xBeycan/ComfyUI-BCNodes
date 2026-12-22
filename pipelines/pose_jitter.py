"""Pose Jitter's flow: the input pose lifted into 3D (its keypoints where Pose Detection found them, as far from the
camera as SAM 3D Body says), moved (libs/pose/jitter.py) and projected back into a POSEDATA of one pose per frame.

MHR_POSE_DATA is ComfyUI core's (comfy_extras/nodes_sam3d_body.py): read here are image_size and, per person of frame 0,
pred_keypoints_3d and pred_keypoints_2d (MHR70 order), pred_cam_t and focal_length.
"""
import numpy as np

from ..libs.pose.data import Detection, PoseData, PoseMeta
from ..libs.pose.jitter import FACE, jitter
from ..libs.pose.keypoints import L_EYE, NOSE, R_EYE
from ..libs.pose.wan.pose2d_utils import AAPoseMeta, split_kp2ds_for_aa
from ..models.pose.sapiens2_keypoints import to_coco133

PARTS = [20, 41, 62]        # where the hands and the face start, after the body


def _rows(kp70):
    """[70, 3] in MHR70 order -> [131, 3] in the POSEDATA's parts, one after the other."""
    return np.concatenate(split_kp2ds_for_aa(to_coco133(np.asarray(kp70)[None, :70])[0], ret_face=True)).astype(np.float64)


def _person(mhr_pose_data, xy, seen):
    """The person of the first frame whose 2D keypoints lie nearest to the pose's seen body keypoints."""
    people = mhr_pose_data["frames"][0] if mhr_pose_data["frames"] else []
    if not people:
        raise ValueError("Pose Jitter: mhr_pose_data holds no person. Run SAM3D Body Prediction on an image with the "
                         "person on it.")
    rows = np.flatnonzero(seen[:20]) if seen[:20].any() else np.arange(20)

    def distance(person):
        found = _rows(np.pad(np.asarray(person["pred_keypoints_2d"], dtype=np.float32)[:70], ((0, 0), (0, 1))))
        return np.linalg.norm(found[rows, :2] - xy[rows], axis=1).mean()

    return min(people, key=distance)


def pose_jitter(pose_data: PoseData, mhr_pose_data, frame_count, strength, seed) -> PoseData:
    """`pose_data` of one image -> the POSEDATA of `frame_count` poses, the first one the input's."""
    metas = pose_data["pose_metas_original"]
    if len(metas) != 1:
        raise ValueError(f"Pose Jitter: pose_data holds {len(metas)} poses; it takes the pose of one image.")
    meta = metas[0]
    width, height = meta["width"], meta["height"]
    if tuple(mhr_pose_data["image_size"]) != (height, width):
        h, w = mhr_pose_data["image_size"]
        raise ValueError(f"Pose Jitter: pose_data is of a {width}x{height} image and mhr_pose_data of a {w}x{h} one. "
                         "Give Pose Detection and Run SAM3D Body Prediction the same image.")
    keypoints = np.concatenate([meta["keypoints_body"], meta["keypoints_left_hand"], meta["keypoints_right_hand"],
                                meta["keypoints_face"]]).astype(np.float64)
    xy = keypoints[:, :2] * (width, height)
    seen = keypoints[:, 2] >= pose_data.get("draw_threshold", 0.5)
    person = _person(mhr_pose_data, xy, seen)

    focal = float(np.asarray(person["focal_length"]).reshape(-1)[0])
    centre = np.array([width / 2, height / 2])
    space = _rows(person["pred_keypoints_3d"]) + np.asarray(person["pred_cam_t"], dtype=np.float64).reshape(3)
    # ponytail: the face as a flat plate at the eyes' depth; SAM 3D Body's own face points when a reader needs its relief
    space[list(FACE), 2] = space[[NOSE, R_EYE, L_EYE], 2].mean()
    seen[list(FACE)] = True
    space[seen, :2] = (xy[seen] - centre) * space[seen, 2:] / focal

    moved = jitter(space, frame_count, strength, seed)
    seen_at = moved[..., :2] * focal / np.maximum(moved[..., 2:], 1e-3)
    out = xy + seen_at - seen_at[:1]            # a keypoint not seen keeps its place in the input too
    return _posedata(pose_data, out, keypoints[:, 2], seen, width, height)


def _posedata(pose_data, xy, confidence, seen, width, height) -> PoseData:
    """The input's POSEDATA with the poses `xy` [F, 131, 2] (pixels), the box's edges moved with the seen keypoints'."""
    keypoints = np.concatenate([xy / (width, height), np.broadcast_to(confidence[:, None], (*xy.shape[:2], 1))],
                               axis=2).astype(np.float32)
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
