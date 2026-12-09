"""libs/lora_schedule.py (Scheduled Lora Loader's strengths; the curve cases ported from ComfyUI-ZQX's
tests/test_scheduled_bypass.py):
- the three-phase curve: hard plateaus with each boundary in its outer phase; ramps centred on the boundaries, linear,
  the mean of the two phases at a boundary; ramps shrunk so they never overlap or leave [0, 1], the curve continuous;
  negative strengths; invalid boundaries and blends are errors naming the node;
- block weights: ranges and groups parsed, a later entry overriding an earlier one, malformed elements and a group
  name the layouts do not have an error naming the node; each layout's numbered blocks and the refiner / other
  groups; a key's multiplier its block's, else its group's, else 1.
"""

import pytest


@pytest.fixture
def lib(bcnodes):
    return bcnodes["libs.lora_schedule"]


def test_curve_hard_plateaus(lib):
    f = lambda s: lib.three_phase_curve(s, 0.4, 0.7, 1.0, 0.85, 0.35, 0.0)
    assert [f(s) for s in (1.0, 0.86, 0.85)] == [0.4, 0.4, 0.4]
    assert [f(s) for s in (0.849, 0.6, 0.351)] == [0.7, 0.7, 0.7]
    assert [f(s) for s in (0.35, 0.2, 0.0)] == [1.0, 1.0, 1.0]


def test_curve_ramps_centred_and_linear(lib):
    f = lambda s: lib.three_phase_curve(s, 0.0, 1.0, 3.0, 0.8, 0.4, 0.1)
    assert [f(s) for s in (0.85, 0.75, 0.45, 0.35)] == pytest.approx([0.0, 1.0, 1.0, 3.0], abs=1e-12)
    assert (f(0.9), f(0.6), f(0.3)) == (0.0, 1.0, 3.0)
    assert f(0.8) == pytest.approx(0.5) and f(0.4) == pytest.approx(2.0)
    assert f(0.825) == pytest.approx(0.25) and f(0.375) == pytest.approx(2.5)
    assert lib.three_phase_half_widths(0.8, 0.4, 0.1) == pytest.approx((0.05, 0.05))


def test_curve_ramps_never_overlap_or_leave_the_unit_interval(lib):
    h_hi, h_lo = lib.three_phase_half_widths(0.95, 0.9, 0.2)
    assert h_hi == pytest.approx(0.025) and h_lo == pytest.approx(0.025)
    h_hi, h_lo = lib.three_phase_half_widths(0.98, 0.01, 0.2)
    assert h_hi == pytest.approx(0.02) and h_lo == pytest.approx(0.01)
    f = lambda s: lib.three_phase_curve(s, 2.0, 1.0, -1.0, 0.98, 0.01, 0.2)
    assert f(1.0) == 2.0 and f(0.0) == -1.0 and f(0.98) == pytest.approx(1.5)
    grid = [i / 4000 for i in range(4001)]
    values = [lib.three_phase_curve(s, 2.0, 1.0, -1.0, 0.95, 0.9, 0.2) for s in grid]
    assert max(abs(a - b) for a, b in zip(values, values[1:])) < 0.03
    assert lib.three_phase_half_widths(1.0, 0.5, 0.1)[0] == 0.0


def test_curve_negative_strengths_and_invalid_boundaries(lib):
    f = lambda s: lib.three_phase_curve(s, -0.5, -1.0, 0.25, 0.85, 0.35, 0.0)
    assert (f(0.9), f(0.5), f(0.1)) == (-0.5, -1.0, 0.25)
    for args in ((0.35, 0.85, 0.0), (0.5, 0.5, 0.0), (1.2, 0.3, 0.0), (0.8, -0.1, 0.0), (0.8, 0.3, 0.25),
                 (float("nan"), 0.3, 0.0)):
        with pytest.raises(ValueError, match=r"^Node X: "):
            lib.validate_three_phase(*args, "Node X")
    lib.validate_three_phase(1.0, 0.0, 0.2, "Node X")


def test_block_weight_spec(lib):
    blocks, groups = lib.parse_block_weights("0-2:0.5, 1:0.25, other:0.8, refiner:0, 4 : 2", "N")
    assert blocks == {0: 0.5, 1: 0.25, 2: 0.5, 4: 2.0} and groups == {"other": 0.8, "refiner": 0.0}
    assert lib.parse_block_weights("", "N") == ({}, {}) and lib.parse_block_weights(" , ", "N") == ({}, {})
    for spec in ("0-2", "3-1:1", "a1:1", "0:x", "0:inf"):
        with pytest.raises(ValueError, match=r"^N: block_weights"):
            lib.parse_block_weights(spec, "N")


def test_an_unknown_group_is_refused(lib):
    # a misspelt group would leave its layers at 1 with no word
    for spec in ("refiners:0", "otehr:0.5", "0-9:1, embedder:0"):
        with pytest.raises(ValueError, match=r"^N: block_weights group .*block, refiner, other"):
            lib.parse_block_weights(spec, "N")
    assert lib.parse_block_weights("block:0.5, Refiner:0, OTHER:1", "N")[1] == {"block": 0.5, "refiner": 0.0, "other": 1.0}


def test_block_of_key_per_layout(lib):
    assert lib.block_of_key("diffusion_model.transformer_blocks.12.attn.to_q.weight") == (12, "block")
    assert lib.block_of_key("diffusion_model.layers.3.attention.qkv.weight") == (3, "block")
    assert lib.block_of_key("diffusion_model.blocks.7.attn.wq.weight") == (7, "block")
    assert lib.block_of_key("diffusion_model.noise_refiner.0.attention.qkv.weight") == (None, "refiner")
    assert lib.block_of_key("diffusion_model.x_embedder.weight") == (None, "other")
    assert lib.block_of_key("diffusion_model.single_blocks.3.linear1.weight") == (None, "other")
    blocks, groups = {3: 0.5}, {"other": 0.8, "refiner": 0.0}
    assert lib.block_weight("diffusion_model.layers.3.attention.qkv.weight", blocks, groups) == 0.5
    assert lib.block_weight("diffusion_model.layers.4.attention.qkv.weight", blocks, groups) == 1.0
    assert lib.block_weight("diffusion_model.context_refiner.0.attention.qkv.weight", blocks, groups) == 0.0
    assert lib.block_weight("diffusion_model.x_embedder.weight", blocks, groups) == 0.8
