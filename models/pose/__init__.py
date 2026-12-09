"""Pose detection's models: YOLOv10x (the person box), ViTPose-H (the 133 COCO-WholeBody keypoints) and Sapiens2 (the
body, the feet and the hands with a Sapiens2 pose_model). The native modules and their files are models/shared/
(pose_checkpoint.py and sapiens2.py, the same in ComfyUI-BCVideoNodes); this package holds this pack's wrappers
around them (pre- and post-processing), ported from ComfyUI-BCVideoNodes' models/yolo, models/vitpose and
models/sapiens2, and the pose_model choices registered under the pose family (choices.py)."""

from . import choices  # noqa: F401  (registers the pose models under POSE)
