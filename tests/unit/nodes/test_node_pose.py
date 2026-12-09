"""Pose Detection and Pose Config (nodes/pose.py), ported from ComfyUI-BCVideoNodes' tests/nodes/test_nodes_pose.py
and test_nodes_sapiens2.py: supplied boxes that never build the detector, the optional width and height the pose
images are drawn at (the unused pose images: tests/unit/nodes/test_node_unused_outputs.py); the pose_model widget
(ViTPose-H, then the Sapiens2 models; ViTPose-H the default and the last widget, so a workflow saved before it keeps
its widget values and its pose), the models Pose Detection builds for each choice, and Pose Detection with a Sapiens2
model being the Sapiens2 pipeline; Pose Config's box_window and edge_snap widgets and its forearm_limit, limb_dedup and
back_view_face widgets, off and marked experimental, and nothing else marked; its widgets are PoseConfig's fields
with their ranges. Fake models, synthetic frames, ComfyUI's real modules.
"""
import importlib

import pytest
import torch

from _harness import PKG_NAME
from _pose_fakes import FakeDetector, FakePose, Module, frames, pose, same
from _pose_fakes import no_device  # noqa: F401  (registers the autouse fixture `no_device`)
from _prompt import node_class
from _sapiens2_fakes import FakeSapiens2, sapiens2

DETECTOR_FILE, POSE_FILE = "yolov10x_fp32.safetensors", "vitpose_h_wholebody_fp16.safetensors"
SAPIENS2_URL = "https://huggingface.co/beycanai/sapiens2-convrot/resolve/main/"
MODELS = ["5b int8 convrot", "5b bf16", "1b int8 convrot", "1b bf16", "0.8b int8 convrot", "0.8b bf16",
          "0.4b int8 convrot", "0.4b bf16"]
POSE_MODELS = ["ViTPose-H"] + [f"Sapiens2 {m}" for m in MODELS]
WIDGET_TYPES = ("INT", "FLOAT", "BOOLEAN", "STRING")
# Pose Detection's widgets before pose_model, in the order a workflow saved before it stores their values
SAVED_WIDGETS = ["body_stick_width", "hand_stick_width", "draw_head", "draw_threshold"]
WIDGETS = dict(body_stick_width=-1, hand_stick_width=-1, draw_head=True, draw_threshold=0.5)


@pytest.fixture
def nodes(bcnodes, comfy_runtime):
    """nodes/pose.py, with the pack's node classes in ComfyUI's registry (comfy_runtime), which spec and node_class
    read."""
    return bcnodes["pose"]


def spec(nodes, key):
    return node_class(key).INPUT_TYPES()


def _fake_models(monkeypatch, built=None):
    loader = importlib.import_module(f"{PKG_NAME}.models.pose.loader")

    def load_pose_models(detector=True):
        if built is not None:
            built.extend(([DETECTOR_FILE] if detector else []) + [POSE_FILE])
        return (FakeDetector() if detector else None), FakePose()

    monkeypatch.setattr(loader, "load_pose_models", load_pose_models)


EXPERIMENTAL = ("forearm_limit", "limb_dedup", "back_view_face")
EXPERIMENTAL_TOOLTIP = ("Experimental: off by default; in a diffusion comparison it gave no clear gain and can "
                        "remove a correct part. ")
BOX_SWITCHES = ("box_window", "edge_snap")
BOX_SWITCH_TOOLTIP = ("Experimental: off by default; in a pose comparison it gave no net gain (the errors moved "
                      "between frames rather than going away). ")


def test_supplied_boxes_never_build_the_detector(nodes, monkeypatch):
    built = []
    _fake_models(monkeypatch, built)
    out = nodes.PoseDetection().detect(frames(), -1, -1, True, 0.5, bboxes=[(30.0, 20.0, 90.0, 140.0)])
    assert built == [POSE_FILE] and len(out[2]) == len(frames())
    built.clear()
    nodes.PoseDetection().detect(frames(), -1, -1, True, 0.5)
    assert built == [DETECTOR_FILE, POSE_FILE]


def test_the_model_files_are_the_other_packs_own(bcnodes):
    weights = Module("models.pose.weights")
    assert (weights.FOLDER, weights.DETECTOR, weights.POSE) == ("detection", DETECTOR_FILE, POSE_FILE)
    assert weights.URL == "https://huggingface.co/beycanai/utility-models/resolve/main/detection/"


def test_the_surface_is_the_originals(nodes):
    inputs = spec(nodes, "BC_PoseDetection")
    assert list(inputs["required"]) == ["images", "body_stick_width", "hand_stick_width", "draw_head", "draw_threshold"]
    assert list(inputs["optional"]) == ["bboxes", "pose_config", "width", "height", "pose_model"]
    for name in ("width", "height"):
        kind, options = inputs["optional"][name]
        assert kind == "INT" and options["forceInput"] is True and options["min"] == 1, name
        assert "drawn at width x height" in options["tooltip"]
    cls = node_class("BC_PoseDetection")
    assert cls.RETURN_TYPES == ("IMAGE", "POSEDATA", "BBOX", "STRING")
    assert cls.RETURN_NAMES == ("pose_images", "pose_data", "bboxes", "key_frame_body_points")
    assert cls.HEAVY_OUTPUTS == ("pose_images",)
    assert node_class("BC_PoseConfig").RETURN_TYPES == ("POSE_CONFIG",)


def widgets(nodes, key):
    """The node's widgets in the order the frontend creates them (required, then optional), which is the order a saved
    workflow stores their values in: every input that is a combo or a widget type and not a socket (forceInput)."""
    types = spec(nodes, key)
    return [name for group in ("required", "optional") for name, options in types.get(group, {}).items()
            if (isinstance(options[0], list) or options[0] in WIDGET_TYPES)
            and not (len(options) > 1 and options[1].get("forceInput"))]


def test_pose_model_is_the_last_widget_with_vitpose_as_default(nodes):
    assert widgets(nodes, "BC_PoseDetection") == SAVED_WIDGETS + ["pose_model"]
    values, options = spec(nodes, "BC_PoseDetection")["optional"]["pose_model"]
    assert values == POSE_MODELS and options["default"] == "ViTPose-H" == nodes.VITPOSE == sapiens2.VITPOSE
    # the tooltip ComfyUI-BCVideoNodes' pose_model shows, word for word
    assert options["tooltip"] == (
        "The pose model: ViTPose-H, or a Sapiens2 model (body, feet and hands from Sapiens2 on its own 1024x768 crop, "
        "the 68 face points from ViTPose-H on the same box). int8 convrot is the int8 ConvRot quantized file, computing "
        "in bf16. The models are downloaded on first use.")
    description = node_class("BC_PoseDetection").DESCRIPTION
    assert "Sapiens2" in description and "downloaded on first use" in description


def test_a_workflow_saved_before_pose_model_maps_its_widget_values_as_before_and_runs_vitpose(nodes, monkeypatch):
    # a saved workflow's widgets_values of today's length (the four widgets before pose_model): each value goes to the
    # same input as before, pose_model takes its default, and the run is the ViTPose-H pipeline's, as before
    _fake_models(monkeypatch)
    saved = [3, 0, False, 0.35]
    mapped = dict(zip(widgets(nodes, "BC_PoseDetection"), saved))
    assert mapped == {"body_stick_width": 3, "hand_stick_width": 0, "draw_head": False, "draw_threshold": 0.35}
    assert spec(nodes, "BC_PoseConfig")["required"].keys() == pose.PoseConfig.__dataclass_fields__.keys()
    images = frames()
    old = nodes.PoseDetection().detect(images, **mapped)
    assert same(old, nodes.PoseDetection().detect(images, **mapped, pose_model="ViTPose-H"))
    assert same(old, pose.pose_detection(images, FakeDetector(), FakePose(), body_stick_width=3, hand_stick_width=0,
                                         draw_head=False, draw_threshold=0.35))


def test_pose_detection_builds_vitpose_the_detector_and_the_chosen_sapiens2_file(nodes, monkeypatch):
    built = []

    def build(cls, filename, url=None):
        built.append((filename, url))
        return FakeDetector() if cls.__name__ == "Yolo" else FakeSapiens2() if url else FakePose()

    monkeypatch.setattr(importlib.import_module(f"{PKG_NAME}.models.pose.loader"), "_load", build)
    out = nodes.PoseDetection().detect(frames(), **WIDGETS, pose_model="Sapiens2 0.8b bf16")
    assert built == [(DETECTOR_FILE, None), (POSE_FILE, None), ("sapiens2_pose_0.8b_bf16.safetensors", SAPIENS2_URL)]
    assert len(out) == 4 and len(out[2]) == len(frames())
    built.clear()
    nodes.PoseDetection().detect(frames(), **WIDGETS, bboxes=[(30.0, 20.0, 90.0, 140.0)],
                                 pose_model="Sapiens2 5b int8 convrot")
    assert built == [(POSE_FILE, None), ("sapiens2_pose_5b_int8_convrot.safetensors", SAPIENS2_URL)]
    # ViTPose-H, the default, builds no Sapiens2 file
    built.clear()
    nodes.PoseDetection().detect(frames(), **WIDGETS)
    assert built == [(DETECTOR_FILE, None), (POSE_FILE, None)]


@pytest.fixture
def fake_sapiens2(monkeypatch):
    _fake_models(monkeypatch)
    models = {}
    monkeypatch.setattr(sapiens2, "load_pose_estimator", lambda name: models.setdefault(name, FakeSapiens2()))
    return models


@pytest.mark.parametrize("size", [{}, {"width": 60, "height": 40}])
def test_pose_detection_with_a_sapiens2_model_is_the_sapiens2_pipeline(nodes, fake_sapiens2, size):
    images, config = frames(), pose.PoseConfig(box_window=1)
    out = nodes.PoseDetection().detect(images, **WIDGETS, pose_config=config, pose_model="Sapiens2 0.4b bf16", **size)
    assert list(fake_sapiens2) == ["Sapiens2 0.4b bf16"]
    expected = sapiens2.sapiens2_pose(images, FakeDetector(), FakeSapiens2(), FakePose(), config=config, **WIDGETS,
                                      size=(size["width"], size["height"]) if size else None)
    assert same(out, expected)
    assert out[0].shape == (len(images), *((40, 60) if size else images.shape[1:3]), 3)
    # and not what ViTPose-H gives: the body is Sapiens2's
    vitpose_out = nodes.PoseDetection().detect(images, **WIDGETS, pose_config=config, **size)
    assert not same(out[1]["pose_metas_original"], vitpose_out[1]["pose_metas_original"])


def test_an_unknown_pose_model_raises(nodes):
    with pytest.raises(ValueError, match="pose_model 'Sapiens2 2b bf16': expected one of ViTPose-H, Sapiens2 5b"):
        nodes.PoseDetection().detect(frames(), **WIDGETS, pose_model="Sapiens2 2b bf16")


def test_pose_config_builds_the_pipelines_config(nodes):
    config = nodes.PoseConfig().build(min_keypoint_conf=0.4, detection_threshold=0.1, box_window=2, forearm_limit=2.0,
                                      limb_dedup=True, back_view_face=True, edge_snap=True)[0]
    assert isinstance(config, pose.PoseConfig) and config.box_window == 2 and config.edge_snap is True


def test_pose_config_widgets_are_the_fields_with_their_ranges(nodes):
    inputs = spec(nodes, "BC_PoseConfig")["required"]
    fields = pose.PoseConfig.__dataclass_fields__
    assert list(inputs) == list(fields)
    for name, (kind, options) in inputs.items():
        meta = fields[name].metadata
        assert options["default"] == fields[name].default, name
        assert {k: options[k] for k in ("min", "max", "step") if k in options} == {
            k: meta[k] for k in ("min", "max", "step") if k in meta}, name


def test_width_and_height_draw_the_pose_images_at_that_size(nodes, monkeypatch):
    _fake_models(monkeypatch)
    images = frames()
    plain = nodes.PoseDetection().detect(images, -1, -1, True, 0.5)
    sized = nodes.PoseDetection().detect(images, -1, -1, True, 0.5, width=60, height=60)
    assert sized[0].shape == (len(images), 60, 60, 3)
    assert torch.equal(sized[0], pose.draw(plain[1], size=(60, 60)))
    # pose_data, the boxes and the key frame's points stay at the frame size
    assert same(sized[1:], plain[1:])
    for width, height in ((60, None), (None, 60)):
        with pytest.raises(ValueError, match="connect both, or neither"):
            nodes.PoseDetection().detect(images, -1, -1, True, 0.5, width=width, height=height)


def test_pose_config_shows_the_forearm_limit_off(nodes):
    inputs = spec(nodes, "BC_PoseConfig")["required"]
    assert list(inputs) == [f.name for f in pose.PoseConfig.__dataclass_fields__.values()]
    kind, options = inputs["forearm_limit"]
    assert (kind, {k: options[k] for k in ("default", "min", "max", "step")}) == (
        "FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1})
    assert "0 is off" in options["tooltip"]
    assert options["tooltip"].startswith(EXPERIMENTAL_TOOLTIP + "Leave out of the pose images a wrist")


def test_pose_config_shows_the_limb_dedup_off(nodes):
    inputs = spec(nodes, "BC_PoseConfig")["required"]
    kind, options = inputs["limb_dedup"]
    assert (kind, options["default"], set(options)) == ("BOOLEAN", False, {"default", "display_name", "tooltip"})
    tooltip = options["tooltip"]
    assert tooltip.startswith(EXPERIMENTAL_TOOLTIP + "Leave out of the pose images a hand or an arm")
    assert all(part in tooltip for part in ("a hand on the other hand", "a whole arm (elbow, wrist and hand) along "
                                            "the other arm", "pose_data keeps the keypoints"))
    # the one switch: the separate hand and arm switches are gone
    assert "hand_dedup" not in inputs and "mirror_rule" not in inputs


def test_pose_config_shows_the_back_view_face_off(nodes):
    inputs = spec(nodes, "BC_PoseConfig")["required"]
    assert list(inputs)[-2] == "back_view_face"
    kind, options = inputs["back_view_face"]
    assert (kind, options["default"], set(options)) == ("BOOLEAN", False, {"default", "display_name", "tooltip"})
    tooltip = options["tooltip"]
    assert tooltip.startswith(EXPERIMENTAL_TOOLTIP + "Leave the nose and both eyes out of the pose images")
    assert all(part in tooltip for part in (
        "Leave the nose and both eyes out of the pose images", "seen from behind",
        "the mean confidence of the 17 jaw-line face keypoints under 0.835",
        "ViTPose invents a nose and eyes on the back of the head, up to 0.99 confident",
        "flips side", "The ears keep the head's place", "pose_data keeps the keypoints"))


def test_pose_config_shows_the_box_window_off(nodes):
    inputs = spec(nodes, "BC_PoseConfig")["required"]
    kind, options = inputs["box_window"]
    assert (kind, {k: options[k] for k in ("default", "min", "max", "step")}) == (
        "INT", {"default": 0, "min": 0, "max": 30, "step": 1})
    tooltip = options["tooltip"]
    assert tooltip.startswith(BOX_SWITCH_TOOLTIP + "Frames either side whose person boxes each frame's box is widened")
    assert all(part in tooltip for part in ("supplied bboxes are widened too", "0 is off"))


def test_pose_config_shows_the_edge_snap_off(nodes):
    inputs = spec(nodes, "BC_PoseConfig")["required"]
    assert list(inputs)[-1] == "edge_snap"
    kind, options = inputs["edge_snap"]
    assert (kind, options["default"], set(options)) == ("BOOLEAN", False, {"default", "display_name", "tooltip"})
    tooltip = options["tooltip"]
    assert tooltip.startswith(BOX_SWITCH_TOOLTIP + "Extend a person box edge")
    assert all(part in tooltip for part in (
        "within 15% of the box's size from a frame edge", "SAM 3.1 Multiplex's box prompt",
        "clothing at the frame edge", "The same box also cuts the pose crop", "nearly every frame",
        "Supplied bboxes are snapped too"))


def test_pose_config_marks_the_box_switches_and_the_draw_rules_experimental_and_nothing_else(nodes):
    # the label is the input's display_name, which the frontend shows as the widget's label; the
    # input name saved workflows use stays the field name
    inputs = spec(nodes, "BC_PoseConfig")["required"]
    for name, (_, options) in inputs.items():
        if name in EXPERIMENTAL + BOX_SWITCHES:
            assert options["display_name"] == f"{name} (experimental)"
            assert options["tooltip"].startswith(EXPERIMENTAL_TOOLTIP if name in EXPERIMENTAL else BOX_SWITCH_TOOLTIP)
        else:
            assert "display_name" not in options and "xperimental" not in options["tooltip"], name
    assert [name for name, (_, options) in inputs.items() if "display_name" in options] == [
        "box_window", "forearm_limit", "limb_dedup", "back_view_face", "edge_snap"]
    assert {"detection_threshold", "min_keypoint_conf"} <= set(inputs) - set(EXPERIMENTAL + BOX_SWITCHES)
