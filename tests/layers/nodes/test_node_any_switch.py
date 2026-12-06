"""Any Switch (nodes/any_switch.py) through its node method: the first slot in slot order (any_01, any_02, ...) that
holds a value comes out, a falsy value too; no slot holding one (nothing connected, or every node connected gave
None, as a switch whose sources are muted) gives None, so a following Any Switch takes its next input, with one
console line naming the node (its id, a hidden input that is no slot)."""

import logging

import pytest


@pytest.fixture
def switch(bcnodes):
    return bcnodes["any_switch"].AnySwitch().switch


def test_the_first_value_in_slot_order(switch, caplog):
    with caplog.at_level(logging.INFO):
        assert switch(any_03=5, any_02=0, any_01=None) == (0,)
        assert switch(any_10="ten", any_9="nine", unique_id="4") == ("nine",)
    assert caplog.messages == []


def test_the_node_id_is_a_hidden_input(bcnodes):
    assert bcnodes["any_switch"].AnySwitch.INPUT_TYPES()["hidden"] == {"unique_id": "UNIQUE_ID"}


@pytest.mark.parametrize("inputs", [{}, {"any_01": None, "any_02": None}], ids=["nothing connected", "every input None"])
def test_no_value_gives_none_with_a_console_line(switch, caplog, inputs):
    with caplog.at_level(logging.INFO):
        assert switch(unique_id="7", **inputs) == (None,)
    assert caplog.messages == ["[BCNodes] Any Switch (node 7): no input holds a value (nothing is connected, or every "
                               "node connected gave none): it gives none, and a following Any Switch takes its next "
                               "input"]
    assert caplog.records[0].levelno == logging.INFO
