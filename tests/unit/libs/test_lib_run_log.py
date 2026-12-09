"""libs/run_log.py on ComfyUI's own executing context (comfy_execution.utils.CurrentNodeContext, which execution.py
sets around every node it runs): a line is logged once per prompt, the next prompt logs it again, distinct lines each
log, and outside a prompt (no context) every line logs.
"""

import logging

import pytest
from comfy_execution.utils import CurrentNodeContext


@pytest.fixture
def rl(bcnodes):
    return bcnodes["libs.run_log"]


def test_the_prompt_id_is_cores_executing_context(rl):
    assert rl.prompt_id() is None
    with CurrentNodeContext("p1", "7"):
        assert rl.prompt_id() == "p1"
    assert rl.prompt_id() is None


def test_once_per_prompt_and_again_in_the_next(rl, caplog):
    with caplog.at_level(logging.INFO):
        with CurrentNodeContext("p1", "3"):
            rl.info_once_per_prompt("[BCNodes] A: x")
            rl.info_once_per_prompt("[BCNodes] A: x")
            rl.info_once_per_prompt("[BCNodes] A: y")
        with CurrentNodeContext("p1", "9"):  # another node of the same prompt
            rl.info_once_per_prompt("[BCNodes] A: x")
        with CurrentNodeContext("p2", "3"):
            rl.info_once_per_prompt("[BCNodes] A: x")
    assert caplog.messages == ["[BCNodes] A: x", "[BCNodes] A: y", "[BCNodes] A: x"]
    assert all(record.levelno == logging.INFO for record in caplog.records)


def test_outside_a_prompt_every_line_logs(rl, caplog):
    with caplog.at_level(logging.INFO):
        rl.info_once_per_prompt("[BCNodes] A: x")
        rl.info_once_per_prompt("[BCNodes] A: x")
    assert caplog.messages == ["[BCNodes] A: x", "[BCNodes] A: x"]
