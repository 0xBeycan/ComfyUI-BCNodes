"""models/krea2/projector.py, Krea 2 Projector Scale's wrapper, on a stand-in model whose txtfusion.projector is a real
torch Linear(12 -> 1) without bias (core's model runs it in tests/test_runtime.py):

  - Scale: during the call the projector's output is strength x its own, so the call sees the projector's weight times
    strength; a forward that replaces the module's (core's bypass LoRA) is scaled with it; two wrappers multiply; the
    hook is gone after the call, also when the call fails;
  - Scale's window: start 0 and end 1 need no schedule; otherwise only the calls in steps [steps x start, steps x end)
    of the run, rounded, are scaled (a second-order call between two sigmas follows its step); a window that rounds to
    no step stops with an error naming the node; a window asked outside a sampler run stops;
  - check: a model without the projector stops with an error naming the node;
  - put_on: one DIFFUSION_MODEL wrapper under the node's key.
"""

import sys
import types

import pytest
import torch

DIFFUSION_MODEL = "diffusion_model"
NODE = "Krea 2 Projector Scale"
RUN = [1.0, 0.95, 0.9, 0.84, 0.76, 0.66, 0.51, 0.31, 0.0]  # eight steps, unevenly spaced (Turbo's shifted grid)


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

    def __call__(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}):
        if self.inner is not None:
            return self.inner(Executor(self.class_obj, self.fail), x, timesteps, context, attention_mask, ref_latents,
                              transformer_options)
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


def scale(projector, strength, start=0.0, end=1.0):
    return projector.Scale(strength, start, end, NODE)


def at(sigma):
    """The transformer_options of a call at `sigma` in a sampler run of RUN."""
    return {"sigmas": torch.tensor([sigma]), "sample_sigmas": torch.tensor(RUN)}


def test_the_call_sees_the_weight_times_strength(projector):
    net, x = dit(), torch.randn(3, 5, 12)
    out = scale(projector, 3.0)(Executor(net), x, None, None)
    assert torch.allclose(out, x @ (3.0 * weight(net)).t(), atol=1e-6)
    assert not net.txtfusion.projector._forward_hooks


def test_a_replaced_forward_is_scaled_with_it(projector):
    net, x = dit(), torch.randn(2, 12)
    module, delta = net.txtfusion.projector, torch.randn(1, 12)
    own = weight(net)
    original = module.forward
    module.forward = lambda inp: original(inp) + inp @ delta.t()  # core's bypass LoRA: the module's forward replaced
    out = scale(projector, 2.0)(Executor(net), x, None, None)
    assert torch.allclose(out, x @ (2.0 * (own + delta)).t(), atol=1e-6)


def test_two_wrappers_multiply(projector):
    net, x = dit(), torch.randn(2, 12)
    out = scale(projector, 2.0)(Executor(net, inner=scale(projector, 1.5)), x, None, None)
    assert torch.allclose(out, x @ (3.0 * weight(net)).t(), atol=1e-6)
    assert not net.txtfusion.projector._forward_hooks


def test_the_hook_is_gone_when_the_call_fails(projector):
    net = dit()
    with pytest.raises(RuntimeError, match="the call failed"):
        scale(projector, 2.0)(Executor(net, fail=True), torch.randn(1, 12), None, None)
    assert not net.txtfusion.projector._forward_hooks


@pytest.mark.parametrize("start, end, scaled", [(0.25, 0.5, {2, 3}), (0.0, 0.25, {0, 1}), (0.5, 1.0, {4, 5, 6, 7}),
                                                (0.0, 0.3, {0, 1}), (0.6, 1.0, {5, 6, 7})])
def test_only_the_calls_in_the_window_are_scaled(projector, start, end, scaled):
    net, x = dit(), torch.randn(2, 12)
    wrapper, own = scale(projector, 3.0, start, end), x @ weight(net).t()
    for step, sigma in enumerate(RUN[:-1]):
        out = wrapper(Executor(net), x, None, None, transformer_options=at(sigma))
        assert torch.allclose(out, own * (3.0 if step in scaled else 1.0), atol=1e-6), step
        assert not net.txtfusion.projector._forward_hooks
    # a second-order sampler's call between two sigmas follows the step whose midpoint-split interval holds it
    between = (RUN[3] + 3 * RUN[4]) / 4  # nearer step 4 than step 3
    out = scale(projector, 3.0, 0.25, 0.5)(Executor(net), x, None, None, transformer_options=at(between))
    assert torch.allclose(out, own, atol=1e-6)


def test_a_window_that_rounds_to_no_step_stops(projector):
    with pytest.raises(ValueError, match=f"^{NODE}: start 0 and end 0.05 leave no step of 8 "
                                         r"\(steps x share, rounded: 0 to 0\)"):
        scale(projector, 3.0, 0.0, 0.05)(Executor(dit()), torch.randn(1, 12), None, None, transformer_options=at(1.0))


def test_a_window_outside_a_sampler_run_stops(projector):
    with pytest.raises(RuntimeError, match="outside a sampler run"):
        scale(projector, 3.0, 0.0, 0.5)(Executor(dit()), torch.randn(1, 12), None, None, transformer_options={})


def test_check_stops_on_a_model_without_the_projector(projector):
    with pytest.raises(ValueError, match=f"^{NODE}: this model has no txtfusion.projector, so it is not Krea 2"):
        projector.check(types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=object())), NODE)
    projector.check(types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dit())), NODE)


def test_put_on_adds_one_wrapper(projector):
    added = []
    projector.put_on(types.SimpleNamespace(add_wrapper_with_key=lambda *a: added.append(a)), 2.5, 0.25, 0.5, NODE)
    ((kind, key, wrapper),) = added
    assert (kind, key) == (DIFFUSION_MODEL, "bcnodes_krea2_projector_scale")
    assert (wrapper.strength, wrapper.start, wrapper.end, wrapper.node) == (2.5, 0.25, 0.5, NODE)
