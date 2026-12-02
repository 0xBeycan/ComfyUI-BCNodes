"""Pose detection's models: YOLOv10x (the person box) and ViTPose-H (the 133 COCO-WholeBody keypoints), native torch
modules ported from ComfyUI-BCVideoNodes (its models/yolo, models/vitpose and the parts of models/common they use),
reading the same files. No registry: there is one detector and one pose model."""
