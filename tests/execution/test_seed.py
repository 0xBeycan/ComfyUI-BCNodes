"""Seed on the real server: -1 from the API becomes a concrete seed downstream (its record in the prompt and the
workflow: tests/unit/nodes/test_node_seed_runtime.py); a fixed seed passes through and is a cache hit the second time,
-1 draws a new seed, so it and its consumers run every time."""

from _prompt import N


def test_minus_one_becomes_a_concrete_seed_downstream(comfy_server):
    result = comfy_server.run({"1": N("BC_Seed", seed=-1), "2": N("PreviewAny", source=["1", 0])})
    assert result.error is None, result.error
    drawn = int(result.outputs["2"]["text"][0])
    assert drawn != -1 and 0 <= drawn <= 2 ** 53 - 1


def test_a_fixed_seed_passes_through(comfy_server):
    result = comfy_server.run({"1": N("BC_Seed", seed=123456789), "2": N("PreviewAny", source=["1", 0])})
    assert result.error is None, result.error
    assert result.outputs["2"]["text"] == ["123456789"]


def test_seed_0_runs_zero_nodes_on_the_second_queue(run_twice):
    _, executed = run_twice({"1": N("BC_Seed", seed=0), "2": N("PreviewAny", source=["1", 0])})
    assert executed == []


def test_minus_one_reruns_itself_and_its_consumer(run_twice):
    _, executed = run_twice({"1": N("BC_Seed", seed=-1), "2": N("PreviewAny", source=["1", 0])})
    assert executed == ["1", "2"]
