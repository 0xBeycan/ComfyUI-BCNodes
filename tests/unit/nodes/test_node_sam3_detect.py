"""SAM 3 Detect (nodes/mask.py) through its node method: the checkpoint the node picks is loaded inside (models/sam3/
loader.py, the model center), the text is encoded only when there is one, core's SAM3_Detect gets the text, box and
point prompts and the settings as the node got them, and the masks are dropped when nothing links them. A node with
no prompt of any kind stops with an error; an empty batch returns empty outputs without loading anything. The load
and core's detection are stand-ins (no model).
"""

import types

import pytest
import torch

IMAGE = torch.rand(2, 16, 12, 3)
BOXES = [[{"x": 1, "y": 2, "width": 3, "height": 4, "score": 0.9}], []]


@pytest.fixture
def sam3(bcnodes, monkeypatch):
    """The stand-ins: `sam3.loaded` the checkpoint names loaded, `sam3.encoded` the texts encoded, `sam3.calls` the
    detect calls' arguments."""
    state = types.SimpleNamespace(loaded=[], encoded=[], calls=[], model=object(), clip=object())

    def load(name):
        state.loaded.append(name)
        return state.model, state.clip

    def text_condition(clip, text):
        assert clip is state.clip
        state.encoded.append(text)
        return f"cond:{text}"

    def detect(model, cond, image, threshold, refine_iterations, individual_masks, bboxes, positive_coords,
               negative_coords):
        assert model is state.model
        state.calls.append(dict(cond=cond, threshold=threshold, refine_iterations=refine_iterations,
                                individual_masks=individual_masks, bboxes=bboxes, positive_coords=positive_coords,
                                negative_coords=negative_coords))
        return torch.ones(image.shape[0], image.shape[1], image.shape[2]), BOXES

    monkeypatch.setattr(bcnodes["models.sam3.loader"], "load", load)
    monkeypatch.setattr(bcnodes["models.sam3.detect"], "text_condition", text_condition)
    monkeypatch.setattr(bcnodes["models.sam3.detect"], "detect", detect)
    return state


def node(bcnodes):
    return bcnodes["mask"].SAM3Detect()


def test_a_text_prompt_is_encoded_and_detected_with_the_nodes_settings(bcnodes, sam3):
    masks, boxes = node(bcnodes).detect(IMAGE, "  face ", "sam3.safetensors", 0.4, 3, True)
    assert sam3.loaded == ["sam3.safetensors"] and sam3.encoded == ["face"]
    assert sam3.calls == [dict(cond="cond:face", threshold=0.4, refine_iterations=3, individual_masks=True,
                               bboxes=None, positive_coords=None, negative_coords=None)]
    assert masks.shape == (2, 16, 12) and boxes is BOXES


def test_without_text_the_boxes_and_points_go_to_core_alone(bcnodes, sam3):
    box = {"x": 0, "y": 0, "width": 8, "height": 8}
    node(bcnodes).detect(IMAGE, "", "sam3.safetensors", 0.5, 2, False, bboxes=box, positive_coords='[{"x": 1, "y": 1}]',
                         negative_coords='[{"x": 5, "y": 5}]')
    assert sam3.encoded == []
    assert sam3.calls == [dict(cond=None, threshold=0.5, refine_iterations=2, individual_masks=False, bboxes=box,
                               positive_coords='[{"x": 1, "y": 1}]', negative_coords='[{"x": 5, "y": 5}]')]


def test_no_prompt_of_any_kind_stops_the_node(bcnodes, sam3):
    with pytest.raises(ValueError, match=r"^SAM 3 Detect: nothing to find: write a prompt, or connect boxes or points\.$"):
        node(bcnodes).detect(IMAGE, " ", "sam3.safetensors", 0.5, 2, False)
    assert sam3.loaded == []


def test_an_empty_batch_returns_empty_outputs_without_loading(bcnodes, sam3):
    masks, boxes = node(bcnodes).detect(torch.zeros(0, 16, 12, 3), "face", "sam3.safetensors", 0.5, 2, False)
    assert masks.shape == (0, 16, 12) and boxes == [] and sam3.loaded == []


def test_the_masks_are_dropped_when_nothing_links_them(bcnodes, sam3):
    stamp = bcnodes["nodes.common"].STAMP
    graph = {"7": {"class_type": "BC_SAM3Detect", "inputs": {stamp: ""}}}
    masks, boxes = node(bcnodes).detect(IMAGE, "face", "sam3.safetensors", 0.5, 2, False, prompt_graph=graph,
                                        unique_id="7")
    assert masks.shape == (0, 16, 12) and boxes is BOXES


def test_the_prompt_is_empty_and_the_default_checkpoint_offered_with_none_on_disk(bcnodes, comfy_folders):
    required = bcnodes["mask"].SAM3Detect.INPUT_TYPES()["required"]
    default = bcnodes["models.sam3.checkpoint"].DEFAULT_SAM3
    assert required["prompt"][1]["default"] == ""
    assert required["sam3_model"][0] == [default] and required["sam3_model"][1]["default"] == default
