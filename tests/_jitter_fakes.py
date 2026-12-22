"""A person for the Pose Jitter tests: SAM 3D Body's 70 keypoints (MHR70 order, metres, x right, y down, z away from
the camera) built from named joints, as core's Run SAM3D Body Prediction hands them on, and the POSEDATA Pose Detection
gives for the same person."""
import importlib

import numpy as np

from _harness import PKG_NAME

WIDTH, HEIGHT, FOCAL, CAMERA = 720, 1280, 1400.0, np.array([0.0, 0.0, 4.0])

STANDING = {
    "nose": (0, -.68, -.12), "eye": (.03, -.71, -.10), "ear": (.075, -.69, 0), "shoulder": (.18, -.45, 0),
    "elbow": (.30, -.20, .02), "wrist": (.36, .04, -.06), "hip": (.10, .05, 0), "knee": (.11, .47, -.02),
    "ankle": (.12, .88, .02), "big_toe": (.13, .93, -.15), "small_toe": (.18, .93, -.12), "heel": (.12, .92, .06)}
# on a chair facing the camera, each hand on its thigh
SEATED = {**STANDING, "elbow": (.26, -.17, -.05), "wrist": (.14, -.045, -.25), "hip": (.10, .05, 0),
          "knee": (.14, .05, -.43), "ankle": (.14, .48, -.40), "big_toe": (.15, .53, -.57),
          "small_toe": (.20, .53, -.54), "heel": (.14, .52, -.36)}


def pack(module):
    return importlib.import_module(f"{PKG_NAME}.{module}")


def keypoints_3d(joints):
    """[70, 3]: the left side at +x (a person facing the camera), the fingers a flat fan past the wrist."""
    out = np.zeros((70, 3))
    for i, name in enumerate(pack("models.pose.sapiens2_keypoints").SAPIENS2_70_NAMES):
        side, _, part = name.partition("_")
        mirror = np.array([-1 if side == "right" else 1, 1, 1])
        if name == "nose":
            out[i] = joints["nose"]
        elif name == "neck":
            out[i] = np.array(joints["shoulder"]) * (0, 1, 1)
        elif part in joints:
            out[i] = np.array(joints[part]) * mirror
        elif 21 <= i < 62:
            finger, joint = divmod((i - 21) % 21, 4)
            wrist, elbow = np.array(joints["wrist"]), np.array(joints["elbow"])
            along = (wrist - elbow) / np.linalg.norm(wrist - elbow)
            out[i] = (wrist + along * (.17 - .025 * joint) + np.array([.015 * (finger - 2), 0, 0])) * mirror
        else:                                   # olecranon, cubital fossa, acromion: not read
            out[i] = np.array(joints["elbow"]) * mirror
    return out


def project(points):
    points = np.asarray(points) + CAMERA
    return points[..., :2] * FOCAL / points[..., 2:] + (WIDTH / 2, HEIGHT / 2)


def mhr_pose_data(*people, size=(HEIGHT, WIDTH)):
    persons = [{"pred_keypoints_3d": p.astype(np.float32), "pred_keypoints_2d": project(p).astype(np.float32),
                "pred_cam_t": CAMERA.astype(np.float32), "focal_length": np.float32(FOCAL)} for p in people]
    return {"frames": [persons], "image_size": size}


def pose_data(person, confidence=1.0):
    """Pose Detection's pose_data of one image, the 2D keypoints the person's projection."""
    kp = np.concatenate([project(person), np.full((70, 1), confidence)], axis=1)
    coco = pack("models.pose.sapiens2_keypoints").to_coco133(kp[None])
    coco[0, 23:91] = [*project(np.array(STANDING["nose"])), confidence]
    utils = pack("libs.pose.wan.pose2d_utils")
    metas = utils.load_pose_metas_from_kp2ds_seq(coco, WIDTH, HEIGHT)
    config = pack("pipelines.pose").PoseConfig()
    return {"pose_metas": [utils.AAPoseMeta.from_humanapi_meta(m) for m in metas], "pose_metas_original": metas,
            "detections": [{"bbox": [200.0, 300.0, 520.0, 1000.0], "score": 1.0, "persons": 1}],
            "pose_config": pack("pipelines.pose").asdict(config), "draw_threshold": 0.5}
