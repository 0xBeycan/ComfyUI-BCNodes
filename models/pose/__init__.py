"""Pose detection's models: YOLOv10x (the person box) and ViTPose-H (the 133 COCO-WholeBody keypoints). The native
modules and their files are models/shared/ (pose_checkpoint.py, the same in ComfyUI-BCVideoNodes); this package holds
this pack's wrappers around them (pre- and post-processing), ported from ComfyUI-BCVideoNodes' models/yolo and
models/vitpose. No registry: there is one detector and one pose model."""
