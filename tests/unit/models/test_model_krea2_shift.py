"""Krea 2's shift rule (models/krea2/shift.py): raw_mu is the official line, mu 0.5 at 256 tokens and 1.15 at 6400,
not clamped, the tokens the latent's 2x2 patches (an odd side padded); run_mu picks turbo (1.15), raw, manual, and in
auto mode turbo below cfg 2.0 or without a cfg, raw at 2.0 and above. The wrapper through the node:
tests/layers/nodes/test_node_krea2_shift.py.
"""

import math

import pytest


@pytest.fixture
def shift(bcnodes):
    return bcnodes["models.krea2.shift"]


def test_raw_mu_on_the_line(shift):
    assert math.isclose(shift.raw_mu(32, 32), 0.5) and math.isclose(shift.raw_mu(160, 160), 1.15)
    assert math.isclose(shift.raw_mu(256, 256), 0.5 + 0.65 * (16384 - 256) / (6400 - 256))  # 2048 x 2048: above 1.15
    assert shift.raw_mu(128, 128) == shift.raw_mu(127, 127)  # an odd side padded as the model pads it


@pytest.mark.parametrize("mode, cfg, want", [
    ("turbo", 7.0, (1.15, "turbo")), ("manual", 1.0, (0.42, "manual")), ("raw", 1.0, (None, "raw")),
    ("auto", 1.0, (1.15, "turbo")), ("auto", 1.999, (1.15, "turbo")), ("auto", None, (1.15, "turbo")),
    ("auto", 2.0, (None, "raw")), ("auto", 3.5, (None, "raw")),
])
def test_run_mu(shift, mode, cfg, want):
    mu, side = shift.run_mu(mode, 0.42, cfg, 64, 96)
    assert side == want[1] and mu == (shift.raw_mu(64, 96) if want[0] is None else want[0])
