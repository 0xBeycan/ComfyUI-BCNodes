"""models/krea2/projector.py, Krea 2 Projector Scale's wrapper, on a stand-in model whose txtfusion.projector is a real
torch Linear(12 -> 1) without bias (core's model runs it in tests/test_runtime.py):

  - Scale: during the call the projector's output is strength x its own, so the call sees the projector's weight times
    strength; a forward that replaces the module's (core's bypass LoRA) is scaled with it; two wrappers multiply; the
    hook is gone after the call, also when the call fails;
  - check: a model without the projector stops with an error naming the node;
  - put_on: one DIFFUSION_MODEL wrapper under the node's key.
"""

import sys
import types

import pytest
import torch

DIFFUSION_MODEL = "diffusion_model"
NODE = "Krea 2 Projector Scale"


def dit():
    torch.manual_seed(0)
    return types.SimpleNamespace(txtfusion=types.SimpleNamespace(projector=torch.nn.Linear(12, 1, bias=False)))


class Executor:
    """A DIFFUSION_MODEL executor whose call runs the projector on x; `inner`: a wrapper it runs around the call, as
    core's chain of wrappers."""

    def __init__(self, net, fail=False, inner=None):
        self.class_obj = net
        self.fail = fail
        self.inner = inner

    def __call__(self, x):
        if self.inner is not None:
            return self.inner(Executor(self.class_obj, self.fail), x)
        out = self.class_obj.txtfusion.projector(x)
        if self.fail:
            raise RuntimeError("the call failed")
        return out


def get_attr(obj, attr):
    for name in attr.split("."):
        obj = getattr(obj, name)
    return obj


@pytest.fixture
def projector(bcnodes, monkeypatch):
    extension = types.ModuleType("comfy.patcher_extension")
    extension.WrappersMP = types.SimpleNamespace(DIFFUSION_MODEL=DIFFUSION_MODEL)
    monkeypatch.setitem(sys.modules, "comfy.patcher_extension", extension)
    monkeypatch.setattr(sys.modules["comfy.utils"], "get_attr", get_attr, raising=False)
    return bcnodes["models.krea2.projector"]


def weight(net):
    return net.txtfusion.projector.weight.detach().clone()


def test_the_call_sees_the_weight_times_strength(projector):
    net, x = dit(), torch.randn(3, 5, 12)
    out = projector.Scale(3.0)(Executor(net), x)
    assert torch.allclose(out, x @ (3.0 * weight(net)).t(), atol=1e-6)
    assert not net.txtfusion.projector._forward_hooks


def test_a_replaced_forward_is_scaled_with_it(projector):
    net, x = dit(), torch.randn(2, 12)
    module, delta = net.txtfusion.projector, torch.randn(1, 12)
    own = weight(net)
    original = module.forward
    module.forward = lambda inp: original(inp) + inp @ delta.t()  # core's bypass LoRA: the module's forward replaced
    out = projector.Scale(2.0)(Executor(net), x)
    assert torch.allclose(out, x @ (2.0 * (own + delta)).t(), atol=1e-6)


def test_two_wrappers_multiply(projector):
    net, x = dit(), torch.randn(2, 12)
    out = projector.Scale(2.0)(Executor(net, inner=projector.Scale(1.5)), x)
    assert torch.allclose(out, x @ (3.0 * weight(net)).t(), atol=1e-6)
    assert not net.txtfusion.projector._forward_hooks


def test_the_hook_is_gone_when_the_call_fails(projector):
    net = dit()
    with pytest.raises(RuntimeError, match="the call failed"):
        projector.Scale(2.0)(Executor(net, fail=True), torch.randn(1, 12))
    assert not net.txtfusion.projector._forward_hooks


def test_check_stops_on_a_model_without_the_projector(projector):
    with pytest.raises(ValueError, match=f"^{NODE}: this model has no txtfusion.projector, so it is not Krea 2"):
        projector.check(types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=object())), NODE)
    projector.check(types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dit())), NODE)


def test_put_on_adds_one_wrapper(projector):
    added = []
    projector.put_on(types.SimpleNamespace(add_wrapper_with_key=lambda *a: added.append(a)), 2.5)
    ((kind, key, wrapper),) = added
    assert (kind, key, wrapper.strength) == (DIFFUSION_MODEL, "bcnodes_krea2_projector_scale", 2.5)
