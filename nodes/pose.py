"""BC_PoseConfig (Pose Config), BC_PoseDetection (Pose Detection), BC_PoseJitter (Pose Jitter), BC_PoseRetarget
(Pose Retarget)

Ported from ComfyUI-BCVideoNodes' Pose Config and Pose Detection, its pose_model widget included (ViTPose-H, or a
Sapiens2 model): the same inputs, defaults, tooltips and outputs, the model files at its paths (models/pose/weights.py).
The types (POSE_CONFIG, POSEDATA, BBOX) are BCVideoNodes', so either pack's pose nodes connect to the other's. The flow
is pipelines/pose.py. Pose Jitter and Pose Retarget are this pack's own
(pipelines/pose_sequence.py).
"""

from .common import LINK_INPUTS, drop_unwanted, heavy_wanted, require_input, wants

# Pose Detection's optional width and height: the size the pose images are drawn at.
MAX_SIZE = 16384
SIZE_TOOLTIP = ("Optional, with the other one: the pose images are drawn at width x height directly, the keypoints scaled "
                "to it (a -1 stick width picked from that size); a frame of another aspect is cut centred first, as core's "
                "ControlNet cuts a hint of another aspect ('center'). Not connected: drawn at the frame size. pose_data, "
                "bboxes and key_frame_body_points stay at the frame size.")

# Pose Detection's `pose_model` widget: the pose family's names (models/pose/choices.py: ViTPose-H, the default, then
# the Sapiens2 models by size and precision, the largest first, the names ComfyUI-BCVideoNodes' widget shows).
VITPOSE = "ViTPose-H"
POSE_MODEL_TOOLTIP = ("The pose model: ViTPose-H, or a Sapiens2 model (body, feet and hands from Sapiens2 on its own "
                      "1024x768 crop, the 68 face points from ViTPose-H on the same box). int8 convrot is the int8 "
                      "ConvRot quantized file, computing in bf16. The models are downloaded on first use.")


def _pose_models():
    """The `pose_model` choices, in the widget's order."""
    from ..models.common import registry

    return registry.names(registry.POSE)


def _draw_size(width, height):
    """The (width, height) the pose images are drawn at from the optional inputs, None (the frame
    size) when neither is connected."""
    if width is None and height is None:
        return None
    if width is None or height is None:
        raise ValueError("The pose images' width and height go together: connect both, or neither to draw the pose "
                         "images at the frame size.")
    if width < 1 or height < 1:
        raise ValueError(f"The pose images cannot be drawn at {width}x{height}; connect a width and a height of 1 or more.")
    return int(width), int(height)


def _experimental(why, doc):
    """The tooltip of an experimental Pose Config field: why it is experimental, then what it does."""
    return f"Experimental: {why}. {doc}"


class PoseConfig:
    @classmethod
    def INPUT_TYPES(cls):
        from dataclasses import fields

        from ..pipelines.pose import EXPERIMENTAL_BOX_SWITCH, EXPERIMENTAL_DRAW_RULE
        from ..pipelines.pose import PoseConfig as Config

        doc = {f.name: f.metadata["doc"] for f in fields(Config)}
        default = Config()
        return {
            "required": {
                "min_keypoint_conf": ("FLOAT", {"default": default.min_keypoint_conf, "min": 0.0, "max": 1.0,
                                                "step": 0.05, "tooltip": doc["min_keypoint_conf"]}),
                "detection_threshold": ("FLOAT", {"default": default.detection_threshold, "min": 0.0, "max": 1.0,
                                                  "step": 0.01, "tooltip": doc["detection_threshold"]}),
                "box_window": ("INT", {"default": default.box_window, "min": 0, "max": 30, "step": 1,
                                       "display_name": "box_window (experimental)",
                                       "tooltip": _experimental(EXPERIMENTAL_BOX_SWITCH, doc["box_window"])}),
                "forearm_limit": ("FLOAT", {"default": default.forearm_limit, "min": 0.0, "max": 10.0, "step": 0.1,
                                            "display_name": "forearm_limit (experimental)",
                                            "tooltip": _experimental(EXPERIMENTAL_DRAW_RULE, doc["forearm_limit"])}),
                "limb_dedup": ("BOOLEAN", {"default": default.limb_dedup, "display_name": "limb_dedup (experimental)",
                                           "tooltip": _experimental(EXPERIMENTAL_DRAW_RULE, doc["limb_dedup"])}),
                "back_view_face": ("BOOLEAN", {"default": default.back_view_face,
                                               "display_name": "back_view_face (experimental)",
                                               "tooltip": _experimental(EXPERIMENTAL_DRAW_RULE, doc["back_view_face"])}),
                "edge_snap": ("BOOLEAN", {"default": default.edge_snap, "display_name": "edge_snap (experimental)",
                                          "tooltip": _experimental(EXPERIMENTAL_BOX_SWITCH, doc["edge_snap"])}),
            },
        }

    RETURN_TYPES = ("POSE_CONFIG",)
    RETURN_NAMES = ("pose_config",)
    FUNCTION = "build"
    CATEGORY = "BCNodes/image"
    SEARCH_ALIASES = ["BCNodes", "pose config", "pose", "vitpose"]
    DESCRIPTION = ("Overrides the Pose Detection tunables. Without it Pose Detection runs with the measured defaults, "
                   "which are the values shown here. min_keypoint_conf is carried in pose_data and is the keypoint "
                   "threshold ComfyUI-BCVideoNodes' SAM 3.1 Multiplex box_keypoint mode uses; the guards count the "
                   "keypoints that reach Pose Detection's draw_threshold.")

    def build(self, **values):
        from ..pipelines.pose import PoseConfig as Config

        return (Config(**values),)


class PoseDetection:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "body_stick_width": ("INT", {"default": -1, "min": -1, "max": 20, "step": 1, "tooltip": "Width of the body sticks in the pose images; 0 leaves the body out, -1 picks it from the size the pose images are drawn at: max(int(min(H, W) / 200) - 1, 1), the official Wan width (2 at 720p)"}),
                "hand_stick_width": ("INT", {"default": -1, "min": -1, "max": 20, "step": 1, "tooltip": "Width of the hand sticks in the pose images; 0 leaves the hands out, -1 picks it from the size the pose images are drawn at: half the body's -1 width, at least 1 (1 at 720p)"}),
                "draw_head": ("BOOLEAN", {"default": True, "tooltip": "Whether to draw head keypoints"}),
                "draw_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "A limb is drawn when both its ends reach this confidence; key_frame_body_points uses the same threshold. Carried in pose_data: ComfyUI-BCVideoNodes' guards count the keypoints that reach it, and its SAM 3.1 Multiplex prompt_pose picks its positive points from the keypoints drawn at it (with the Pose Config draw rules). SAM 3.1 Multiplex box_keypoint mode reads pose_config.min_keypoint_conf instead"}),
            },
            "optional": {
                "bboxes": ("BBOX", {"tooltip": "Person boxes (x1, y1, x2, y2), one per frame or one for all. When connected the detector does not run and pose_config.detection_threshold is ignored; the boxes still go through pose_config.box_window (widened) and pose_config.edge_snap (snapped to a frame edge they nearly touch), both off by default."}),
                "pose_config": ("POSE_CONFIG", {"tooltip": "Overrides from Pose Config; the measured defaults without it. Its min_keypoint_conf travels in pose_data to ComfyUI-BCVideoNodes' SAM 3.1 Multiplex."}),
                # sockets, not widgets
                "width": ("INT", {"forceInput": True, "min": 1, "max": MAX_SIZE, "tooltip": SIZE_TOOLTIP}),
                "height": ("INT", {"forceInput": True, "min": 1, "max": MAX_SIZE, "tooltip": SIZE_TOOLTIP}),
                # the last widget, so a workflow saved before it keeps its widget values and runs ViTPose-H
                "pose_model": (_pose_models(), {"default": VITPOSE, "tooltip": POSE_MODEL_TOOLTIP}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "POSEDATA", "BBOX", "STRING")
    RETURN_NAMES = ("pose_images", "pose_data", "bboxes", "key_frame_body_points")
    # nodes/common.py: not drawn when nothing links them
    HEAVY_OUTPUTS = ("pose_images",)
    FUNCTION = "detect"
    CATEGORY = "BCNodes/image"
    SEARCH_ALIASES = ["BCNodes", "pose detection", "pose", "openpose", "vitpose", "yolo", "skeleton", "dwpose"]
    DESCRIPTION = ("Wholebody pose on every frame: YOLOv10x finds the person (skipped when bboxes are connected) and "
                   "the pose model gives the 133 keypoints: ViTPose-H, or with a Sapiens2 pose_model Sapiens2 (Meta) "
                   "for the body, the feet and the hands, on its own 1024x768 crop, with the 68 face keypoints from "
                   "ViTPose-H on the same box, so ComfyUI-BCVideoNodes' Face Crop and guards read the face ViTPose-H "
                   "gives. The pose images (the skeleton on black) are drawn at the frame size, or at width x height "
                   "when both are connected. key_frame_body_points is frame 0's confident body keypoints as a points "
                   "JSON string (KJNodes PointsEditor format). The models are downloaded on first use into "
                   "models/detection, the files ComfyUI-BCVideoNodes uses.")

    def detect(self, images, body_stick_width, hand_stick_width, draw_head, draw_threshold, bboxes=None, pose_config=None,
               width=None, height=None, pose_model=VITPOSE, prompt_graph=None, unique_id=None):
        from ..models.pose import loader
        from ..pipelines import pose

        models = _pose_models()
        if pose_model not in models:
            raise ValueError(f"pose_model {pose_model!r}: expected one of {', '.join(models)}")
        size = _draw_size(width, height)
        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        # supplied boxes skip the detector, so it is not loaded either; ViTPose-H also gives Sapiens2's face
        detector, vitpose = loader.load_pose_models(detector=bboxes is None)
        widgets = dict(bboxes=bboxes, config=pose_config, body_stick_width=body_stick_width,
                       hand_stick_width=hand_stick_width, draw_head=draw_head, draw_threshold=draw_threshold,
                       draw_images=wants(wanted, "pose_images"), size=size)
        if pose_model == VITPOSE:
            outputs = pose.pose_detection(images, detector, vitpose, **widgets)
        else:
            outputs = pose.sapiens2_pose(images, detector, loader.load_pose_estimator(pose_model), vitpose, **widgets)
        return drop_unwanted(type(self), outputs, wanted)


class PoseJitter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pose_data": ("POSEDATA", {"tooltip": "Pose Detection's pose_data of one image: the pose the sequence starts from."}),
                "mhr_pose_data": ("MHR_POSE_DATA", {"tooltip": "Run SAM3D Body Prediction's output on the same image: how far each joint is from the camera."}),
                "frame_count": ("INT", {"default": 81, "min": 1, "max": 10000, "step": 4, "tooltip": "How many poses to make, the input pose included. The step keeps to the 4n + 1 lengths video models take. The pace is in frames: more frames give more movement, not a slower one."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "Scales every movement; 0 repeats the input pose."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Another seed gives another movement."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "POSEDATA")
    RETURN_NAMES = ("pose_images", "pose_data")
    # nodes/common.py: not drawn when nothing links them
    HEAVY_OUTPUTS = ("pose_images",)
    FUNCTION = "jitter"
    CATEGORY = "BCNodes/image"
    SEARCH_ALIASES = ["BCNodes", "pose jitter", "pose", "pose variation", "skeleton", "sam3d body"]
    DESCRIPTION = ("Turns one pose into a sequence that drifts slowly away from it: the head turns, the torso sways, the "
                   "arms lift, lower and bend, the knees open and close. The joints turn in 3D, so bones keep their "
                   "length; joint limits hold, the feet stay in place, and a hand resting on the body does not sink into "
                   "it. Frame 0 is the input pose.")

    def jitter(self, pose_data, mhr_pose_data, frame_count, strength, seed, prompt_graph=None, unique_id=None):
        from ..pipelines.pose_sequence import pose_jitter

        require_input(pose_data, "Pose Jitter", "pose_data", "POSEDATA")
        require_input(mhr_pose_data, "Pose Jitter", "mhr_pose_data", "MHR_POSE_DATA")
        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        poses = pose_jitter(pose_data, mhr_pose_data, frame_count, strength, seed)
        images = _drawn(poses, wants(wanted, "pose_images"))
        return drop_unwanted(type(self), (images, poses), wanted)


class PoseRetarget:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pose_data": ("POSEDATA", {"tooltip": "Pose Detection's pose_data of one image: the person who takes the poses."}),
                "mhr_pose_data": ("MHR_POSE_DATA", {"tooltip": "Run SAM3D Body Prediction's output on the same image."}),
                "target_mhr_pose_data": ("MHR_POSE_DATA", {"tooltip": "Run SAM3D Body Prediction's output on the photos whose poses are taken, as one batch, in their order. With several people on a photo the largest one's pose is taken."}),
                "frames_per_pose": ("INT", {"default": 20, "min": 8, "max": 400, "step": 4, "tooltip": "The frames from one pose to the next: the movement, then a rest on the pose. The sequence is 1 + photos x this long, a 4n + 1 length as video models take."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "POSEDATA")
    RETURN_NAMES = ("pose_images", "mask", "key_frames", "pose_data")
    OUTPUT_TOOLTIPS = ("The poses, drawn as Pose Detection draws them.",
                       "One mask: the area the person covers over the whole sequence.",
                       "The frame that rests on each photo's pose, numbered from 1, as Batch Gallery's preselected takes them.",
                       "The poses, one per frame.")
    # nodes/common.py: not drawn when nothing links them
    HEAVY_OUTPUTS = ("pose_images",)
    FUNCTION = "retarget"
    CATEGORY = "BCNodes/image"
    SEARCH_ALIASES = ["BCNodes", "pose retarget", "pose copy", "copy pose", "pose transfer", "skeleton", "sam3d body"]
    DESCRIPTION = ("Takes one person through the poses of other photos: every joint turns as on the photo, every bone keeps "
                   "the person's own length, and the poses between are filled in. key_frames says which frames rest on "
                   "the photos' poses. Frame 0 is the person's own pose.")

    def retarget(self, pose_data, mhr_pose_data, target_mhr_pose_data, frames_per_pose, prompt_graph=None, unique_id=None):
        import torch

        from ..pipelines.pose_sequence import pose_retarget

        require_input(pose_data, "Pose Retarget", "pose_data", "POSEDATA")
        require_input(mhr_pose_data, "Pose Retarget", "mhr_pose_data", "MHR_POSE_DATA")
        require_input(target_mhr_pose_data, "Pose Retarget", "target_mhr_pose_data", "MHR_POSE_DATA")
        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        poses, area, keys = pose_retarget(pose_data, mhr_pose_data, target_mhr_pose_data, frames_per_pose)
        images = _drawn(poses, wants(wanted, "pose_images"))
        numbers = ", ".join(str(k + 1) for k in keys)
        return drop_unwanted(type(self), (images, torch.from_numpy(area)[None], numbers, poses), wanted)


def _drawn(poses, every):
    """The pose images of a sequence; of its first pose alone when nothing reads them."""
    from ..pipelines import pose

    drawn = poses.copy()
    if not every:
        drawn.update(pose_metas=poses["pose_metas"][:1], pose_metas_original=poses["pose_metas_original"][:1])
    return pose.draw(drawn, draw_threshold=poses.get("draw_threshold", 0.5))


NODE_CLASS_MAPPINGS = {
    "BC_PoseConfig": PoseConfig,
    "BC_PoseDetection": PoseDetection,
    "BC_PoseJitter": PoseJitter,
    "BC_PoseRetarget": PoseRetarget,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_PoseConfig": "Pose Config",
    "BC_PoseDetection": "Pose Detection",
    "BC_PoseJitter": "Pose Jitter",
    "BC_PoseRetarget": "Pose Retarget",
}
