"""Skin Texture's face gate (pipelines/skin_texture.py) with a stand-in SAM 3, no ComfyUI and no model: the gate
follows the tallest face box of a frame, never the span of several faces together.
"""

import pytest
import torch


@pytest.fixture
def st(bcnodes):
    return bcnodes["pipelines.skin_texture"]


def box(y, height):
    return {"x": 10.0, "y": float(y), "width": 40.0, "height": float(height), "score": 0.9}


def test_no_face_keeps_the_full_strength(st):
    assert st.face_gate([], 1000) == 1.0


def test_the_tallest_face_sets_the_gate(st):
    assert st.face_gate([box(100, 50)], 1000) == pytest.approx(50 / 1000 / st.FACE_FULL_FRACTION)
    assert st.face_gate([box(100, 50), box(500, 200)], 1000) == pytest.approx(200 / 1000 / st.FACE_FULL_FRACTION)
    assert st.face_gate([box(0, 600)], 1000) == 1.0


def test_two_small_faces_far_apart_stay_small(st, monkeypatch):
    """A group photo: two 50 px faces 700 px apart in a 1000 px frame gate as one 50 px face, not as the 750 px
    their union mask spans."""
    faces_mask = torch.zeros(1, 1000, 200)
    faces_mask[:, 100:150, 10:50] = 1.0
    faces_mask[:, 800:850, 10:50] = 1.0

    def detect(model, cond, image, threshold):
        if cond == st.FACE_PROMPT:
            return faces_mask, [[box(100, 50), box(800, 50)]]
        return (torch.ones(1, 1000, 200) if cond == st.SKIN_PROMPT else torch.zeros(1, 1000, 200)), [[]]

    gates = []

    def apply_texture(frame, skin, gate, **kwargs):
        gates.append(gate)
        return frame

    monkeypatch.setattr(st, "load", lambda name: ("model", "clip"))
    monkeypatch.setattr(st, "text_condition", lambda clip, text: text)
    monkeypatch.setattr(st, "detect", detect)
    monkeypatch.setattr(st, "apply_texture", apply_texture)
    st.run(torch.rand(1, 1000, 200, 3), "sam3", 0.5, 0.6, 1.0, 0, 1, 0.5, None, None)
    assert gates == [pytest.approx(50 / 1000 / st.FACE_FULL_FRACTION)]
