"""Math Expression (nodes/math_expression.py) through its node method: a LATENT's width / height from its last
two axes (a 5-D Wan / Qwen-Image latent too) times the latent's downscale_ratio_spacial when it carries one, else
8; a latent of another rank (an audio LATENT) is an error naming its shape; a result that is no finite number stops
with a ValueError instead of int() / float() raising; an empty expression gives no number: both outputs blocked, no
value shown."""

import pytest
import torch


@pytest.fixture
def run(bcnodes):
    node = bcnodes["math_expression"].MathExpression()
    return lambda expression, **inputs: node.run(expression, **inputs)["result"]


@pytest.mark.parametrize("expression", ["", " \n ", None])
def test_an_empty_expression_blocks_both_outputs(bcnodes, execution_blocker, expression):
    out = bcnodes["math_expression"].MathExpression().run(expression)
    assert out["ui"]["value"] == [] and len(out["result"]) == 2
    for blocked in out["result"]:
        assert isinstance(blocked, execution_blocker)
        assert blocked.message == ("Math Expression: the expression is empty. Write one, or unlink Math Expression's INT "
                                   "and FLOAT outputs.")


def test_a_5d_latent_reads_its_last_two_axes(run):
    latent = {"samples": torch.zeros(1, 16, 1, 96, 64)}
    assert run("a.width", a=latent) == (512, 512.0)
    assert run("a.height", a=latent) == (768, 768.0)


def test_a_latent_with_its_own_ratio(run):
    latent = {"samples": torch.zeros(1, 128, 48, 32), "downscale_ratio_spacial": 16}
    assert run("a.width * 10000 + a.height", a=latent) == (5120768, 5120768.0)
    assert run("a.width", a={"samples": torch.zeros(1, 4, 48, 32)}) == (256, 256.0)  # no key: 8


def test_a_latent_that_is_no_image_latent_is_an_error(run):
    with pytest.raises(ValueError, match=r"a\.width: a is a LATENT of shape \(1, 64, 100\)"):
        run("a.width", a={"samples": torch.zeros(1, 64, 100)})  # an audio latent (B, C, T)


@pytest.mark.parametrize("expression", ["1e308 * 10", "10**400"])
def test_no_finite_number_stops(run, expression):
    with pytest.raises(ValueError, match="Math Expression"):
        run(expression)
