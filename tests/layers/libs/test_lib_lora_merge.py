"""libs/lora_merge.py's stochastic_round, pure torch: a float32 value rounded into bfloat16 or float16, each element to
one of the two values of that dtype around it (exactly representable ones unchanged), kept on average, one result per
seed; in steps of CHUNK elements, the same result at any step size. _non_leaf, the test of the merge's console line: a
parameter of a module with child layers (Wan's modulation), which ComfyUI 0.47.0's load leaves out, and no other.
Merged and the merge itself (core's ModelPatcher, LowVramPatch, dynamic VRAM, the modulation patch left out by
ModelPatcher.load() and the line) are tests/test_runtime.py's lora_merge.
"""

import pytest
import torch


@pytest.fixture
def lib(bcnodes):
    return bcnodes["libs.lora_merge"]


def rounded(lib, value, dtype, seed=0):
    out = torch.empty(value.shape, dtype=dtype)
    lib.stochastic_round(value, out, seed)
    return out


def neighbours(value, dtype):
    """(below, above): the values of `dtype` next to each element (equal when it is one of them)."""
    nearest = value.to(dtype)
    up = torch.nextafter(nearest, torch.full_like(nearest, float("inf")))
    down = torch.nextafter(nearest, torch.full_like(nearest, float("-inf")))
    above = torch.where(nearest.float() >= value, nearest, up)
    below = torch.where(nearest.float() <= value, nearest, down)
    return below.float(), above.float()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_each_element_goes_to_a_neighbour_and_representable_ones_stay(lib, dtype):
    generator = torch.Generator().manual_seed(0)
    value = torch.cat([torch.randn(4000, generator=generator) * 0.02, torch.randn(4000, generator=generator) * 30,
                       torch.tensor([0.0, -0.0, 1.0, -2.0, 1e-6, -3e-7])])
    out = rounded(lib, value, dtype).float()
    below, above = neighbours(value, dtype)
    assert bool(((out == below) | (out == above)).all())
    exact = value.to(dtype).float()
    assert torch.equal(rounded(lib, exact, dtype).float(), exact)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_kept_on_average(lib, dtype):
    """Many draws of the same values (one seed each): the mean is the value within a few hundredths of a step, where
    the nearest value is off by up to half a step."""
    value = torch.randn(512, generator=torch.Generator().manual_seed(1)) * 0.02
    below, above = neighbours(value, dtype)
    step = (above - below).clamp(min=1e-30)
    mean = torch.stack([rounded(lib, value, dtype, seed).float() for seed in range(400)]).mean(0)
    assert float(((mean - value) / step).abs().max()) < 0.1
    nearest = ((value.to(dtype).float() - value) / step).abs()
    assert float(nearest.max()) > 0.4


def test_one_result_per_seed_at_any_step_size(lib, monkeypatch):
    value = torch.randn(3000, generator=torch.Generator().manual_seed(2)) * 0.05
    given = value.clone()
    first = rounded(lib, value, torch.bfloat16, 7)
    assert torch.equal(value, given)  # the value is read, never changed
    assert torch.equal(first, rounded(lib, value, torch.bfloat16, 7))
    assert not torch.equal(first, rounded(lib, value, torch.bfloat16, 8))
    # the same seed in smaller steps draws the same numbers in the same order
    monkeypatch.setattr(lib, "CHUNK", 1000)
    assert torch.equal(first, rounded(lib, value, torch.bfloat16, 7))


def test_a_shaped_value_goes_into_its_own_shape(lib):
    value = torch.randn(3, 4, 5, generator=torch.Generator().manual_seed(3))
    out = rounded(lib, value, torch.float16)
    assert out.shape == (3, 4, 5) and float((out.float() - value).abs().max()) <= float(value.abs().max()) * 2 ** -10


def test_non_leaf_names_parameters_of_modules_with_child_layers(lib, monkeypatch):
    """A Wan block's own modulation (the block also holds layers) is one; a layer's weight, a parameter of a module
    without child layers and the root's own parameter beside its layers are told apart by the same test."""
    import functools
    import sys

    monkeypatch.setattr(sys.modules["comfy.utils"], "get_attr",
                        lambda obj, attr: functools.reduce(getattr, attr.split("."), obj), raising=False)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.modulation = torch.nn.Parameter(torch.zeros(1, 6, 4))
            self.q = torch.nn.Linear(4, 4)

    class Leaf(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(4))

    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([Block()])
    model.norm = Leaf()
    model.bias = torch.nn.Parameter(torch.zeros(4))
    assert lib._non_leaf(model, "blocks.0.modulation") and lib._non_leaf(model, "bias")
    assert not lib._non_leaf(model, "blocks.0.q.weight") and not lib._non_leaf(model, "norm.scale")
