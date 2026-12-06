"""Krea 2 Projector Scale (nodes/krea2_projector.py): the widgets; no model -> None; a model without Krea 2's projector
stops, at 1.0 too; a start not below end stops, at 1.0 too; at 1.0 the input model itself comes back; otherwise a clone
with one Scale wrapper at the strength, start and end, the input model untouched (the wrapper's work:
tests/layers/models/test_model_krea2_projector.py)."""

import sys
import types

import pytest
import torch

DIFFUSION_MODEL = "diffusion_model"
KEY = "bcnodes_krea2_projector_scale"


class Patcher:
    def __init__(self, krea2=True):
        projector = types.SimpleNamespace(projector=torch.nn.Linear(12, 1, bias=False)) if krea2 else None
        self.model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(txtfusion=projector))
        self.wrappers = {}

    def clone(self):
        n = Patcher()
        n.model = self.model
        n.wrappers = {k: {k1: list(w) for k1, w in v.items()} for k, v in self.wrappers.items()}
        return n

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)


def get_attr(obj, attr):
    for name in attr.split("."):
        obj = getattr(obj, name)
    return obj


@pytest.fixture
def node(bcnodes, monkeypatch):
    extension = types.ModuleType("comfy.patcher_extension")
    extension.WrappersMP = types.SimpleNamespace(DIFFUSION_MODEL=DIFFUSION_MODEL)
    monkeypatch.setitem(sys.modules, "comfy.patcher_extension", extension)
    monkeypatch.setattr(sys.modules["comfy.utils"], "get_attr", get_attr, raising=False)
    return bcnodes["krea2_projector"].Krea2ProjectorScale()


def test_widgets_and_defaults(node):
    types_ = node.INPUT_TYPES()
    req = types_["required"]
    assert list(types_) == ["required"] and list(req) == ["model", "strength", "start", "end"]
    assert req["strength"][0] == req["start"][0] == req["end"][0] == "FLOAT"
    assert [req["strength"][1][k] for k in ("default", "min", "max", "step")] == [1.0, 0.0, 5.0, 0.05]
    assert [req["start"][1][k] for k in ("default", "min", "max", "step")] == [0.0, 0.0, 1.0, 0.05]
    assert [req["end"][1][k] for k in ("default", "min", "max", "step")] == [0.25, 0.0, 1.0, 0.05]
    assert "Beinsezii" in req["strength"][1]["tooltip"]
    cls = type(node)
    assert (cls.RETURN_TYPES, cls.CATEGORY, cls.FUNCTION) == (("MODEL",), "BCNodes/model", "patch")


def test_none_model(node):
    """No MODEL (the node before gave none) stops the node naming the input: its output is used, and None there
    would fail the next node."""
    with pytest.raises(ValueError, match=r"^Krea 2 Projector Scale: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
        node.patch(None, 3.0, 0.0, 1.0)


@pytest.mark.parametrize("strength", [1.0, 3.0])
def test_a_model_without_the_projector_stops(node, strength):
    with pytest.raises(ValueError, match="^Krea 2 Projector Scale: this model has no txtfusion.projector"):
        node.patch(Patcher(krea2=False), strength, 0.0, 1.0)


@pytest.mark.parametrize("strength", [1.0, 3.0])
@pytest.mark.parametrize("start, end", [(0.5, 0.5), (0.75, 0.25)])
def test_a_start_not_below_end_stops(node, strength, start, end):
    with pytest.raises(ValueError, match=f"^Krea 2 Projector Scale: start {start:g} is not below end {end:g}"):
        node.patch(Patcher(), strength, start, end)


def test_strength_1_returns_the_input_model(node):
    model = Patcher()
    assert node.patch(model, 1.0, 0.25, 0.5)[0] is model and model.wrappers == {}


def test_a_clone_with_one_wrapper(node):
    model = Patcher()
    (out,) = node.patch(model, 3.0, 0.25, 0.5)
    (wrapper,) = out.wrappers[DIFFUSION_MODEL][KEY]
    assert out is not model and model.wrappers == {}
    assert (wrapper.strength, wrapper.start, wrapper.end, wrapper.node) == (3.0, 0.25, 0.5, "Krea 2 Projector Scale")
