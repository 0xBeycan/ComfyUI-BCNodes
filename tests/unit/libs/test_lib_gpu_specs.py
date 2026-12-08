"""libs/gpu_specs.py: what NVML cannot tell (NVIDIA's power figure, AI TOPS), found by the exact name NVML gives a card. A variant is its own card (Max-Q and
Server Edition never read as the Workstation Edition, an "RTX 5090 D" never as the 5090); an unknown card has none."""

import pytest


@pytest.fixture
def specs(bcnodes):
    return bcnodes["libs.gpu_specs"]


KEYS = {"power_w", "ai_tops", "ai_tops_at"}


def test_every_row_has_its_two_figures(specs):
    for name, row in specs.SPECS.items():
        assert name.startswith("NVIDIA ") and set(row) == KEYS, name
        assert isinstance(row["power_w"], int) and row["power_w"] > 0, name
        assert isinstance(row["ai_tops"], int) and row["ai_tops_at"], name  # a TOPS figure says its precision


def test_variants_are_cards_of_their_own(specs):
    workstation = specs.spec_for("NVIDIA RTX PRO 6000 Blackwell Workstation Edition")
    max_q = specs.spec_for("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition")
    server = specs.spec_for("NVIDIA RTX PRO 6000 Blackwell Server Edition")
    assert (workstation["power_w"], max_q["power_w"], server["ai_tops"]) == (600, 300, 4000) and max_q["ai_tops"] == 3511
    assert specs.spec_for("NVIDIA GeForce RTX 5090 D") is None and specs.spec_for("NVIDIA GeForce RTX 4090 Laptop GPU") is None


def test_an_unknown_card_or_no_name_has_no_figures_and_a_row_is_a_copy(specs):
    assert specs.spec_for("NVIDIA H200") is None and specs.spec_for(None) is None
    row = specs.spec_for(" NVIDIA GeForce RTX 4090 ")
    row["power_w"] = 1
    assert specs.spec_for("NVIDIA GeForce RTX 4090")["power_w"] == 450
