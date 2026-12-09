"""The Process Monitor's hook (pipelines/process_monitor/hook.py) on the real ComfyUI's executor, in this process (the
comfy_runtime fixture): the execution.py hook point found on this ComfyUI and wrapped around the real executor for one
armed run, then the same prompt queued again and served from the cache; a Monitor of its own in a temporary folder
(pipelines/process_monitor/monitor.py), its black box read back (blackbox.py). Then the node times it tells the
browsers in unarmed runs with the black box off: a run, the same prompt served from the cache, a node that fails."""

import copy
import os

import pytest

from _prompt import N

PROMPT = {
    "1": N("EmptyImage", width=64, height=48, batch_size=2, color=0),
    "2": N("ImageInvert", image=["1", 0]),
    "3": N("BC_MathExpression", expression="a.width", a=["2", 0]),
    "4": N("PreviewImage", images=["2", 0]),
}


class Probe:
    """What the monitor reads from ComfyUI's server: no prompt runs as the sampler would see it (no sampler runs here);
    the node times it tells, kept."""

    def __init__(self):
        self.times = []

    def running(self):
        return None

    def status(self, prompt_id):
        return "success"

    def last_node(self):
        return None

    def push(self, payload):
        pass

    def push_times(self, payload):
        self.times.append(payload)


def test_the_execution_hook_point_is_found(bcnodes, comfy_runtime):
    module, reason = bcnodes["pipelines.process_monitor.hook"].find()
    assert module is not None, reason


@pytest.fixture(scope="module")
def armed(bcnodes, comfy_runtime, tmp_path_factory):
    """Two armed queues of one prompt on one executor, the hook installed around them: (the execution module, its execute
    before, its execute after, the Monitor, the records of the second run, of the first)."""
    hook = bcnodes["pipelines.process_monitor.hook"]
    mon = bcnodes["pipelines.process_monitor.monitor"]
    blackbox = bcnodes["pipelines.process_monitor.blackbox"]
    module, reason = hook.find()
    assert module is not None, reason

    original = module.execute
    m = mon.Monitor(str(tmp_path_factory.mktemp("process_monitor")), Probe())
    m.ram, m.gpu = mon.memory_sources.ram_source(), None
    m.hook = hook.Hook(module, m)
    m.hook.install()
    executor = comfy_runtime.executor()
    try:
        for _ in range(2):
            m.arm(True)
            executor, valid = comfy_runtime.run(copy.deepcopy(PROMPT), executor,
                                                {"extra_pnginfo": {"workflow": {"id": "wf-test"}}})
            assert valid[0], valid[1]
            with m._lock:
                m._end_run("success")
    finally:
        m.hook.uninstall()
    second, first = [blackbox.read_records(p) for p in blackbox.run_files(m.runs_dir)]
    return module, original, module.execute, m, second, first


def test_the_hook_is_removed_again(armed):
    _, original, after, _, _, _ = armed
    assert after is original


def test_the_armed_run_measures_every_node(armed):
    first = armed[5]
    ends = {r["node"]: r for r in first if r["type"] == "node_end"}
    assert sorted(ends) == ["1", "2", "3", "4"] and all(e["state"] == "executed" and e["seconds"] >= 0 for e in ends.values()), ends


def test_outputs_by_shape_and_bytes(armed):
    first = armed[5]
    ends = {r["node"]: r for r in first if r["type"] == "node_end"}
    assert ends.get("1", {}).get("outputs") == [{"shape": [2, 48, 64, 3], "dtype": "float32", "device": "cpu",
                                                 "bytes": 2 * 48 * 64 * 3 * 4}], ends.get("1")


def test_a_node_start_sees_its_input_and_the_cache(armed):
    first = armed[5]
    starts = {r["node"]: r for r in first if r["type"] == "node"}
    image = 2 * 48 * 64 * 3 * 4
    assert starts.get("2", {}).get("inputs", [{}])[0].get("bytes") == image and starts["2"]["cache"] == image, starts.get("2")


def test_the_second_queue_is_from_cache_not_measured(bcnodes, armed):
    rows = bcnodes["pipelines.process_monitor.blackbox"].run_report(armed[4])["nodes"]
    assert sorted(r["node"] for r in rows if r["state"] == "cached") == ["1", "2", "3", "4"] and len(rows) == 4, rows


def test_the_run_keeps_its_own_time_and_the_measurement_for_emulate(armed):
    _, _, _, m, _, first = armed
    assert first[-1]["type"] == "end" and first[-1]["monitor"]["hook_s"] > 0 and m.measurement("wf-test") is not None


# -- node times ------------------------------------------------------------------------------------

TIMED = {
    "1": N("EmptyImage", width=64, height=48, batch_size=1, color=0),
    "7:2": N("ImageInvert", image=["1", 0]),  # a node inside subgraph node 7, as the frontend names it in a prompt
    "4": N("PreviewImage", images=["7:2", 0]),
}
FAILING = {"5": N("BC_MathExpression", expression="1 / 0")}  # a ValueError when it runs


@pytest.fixture(scope="module")
def timed(bcnodes, comfy_runtime, tmp_path_factory):
    """The node times an unarmed monitor with the black box off tells on the real executor, by run: TIMED queued twice
    (the second served from the cache), then FAILING. -> [(workflow id, [node time])], one per run."""
    hook = bcnodes["pipelines.process_monitor.hook"]
    mon = bcnodes["pipelines.process_monitor.monitor"]
    module, reason = hook.find()
    assert module is not None, reason
    m = mon.Monitor(str(tmp_path_factory.mktemp("process_monitor")), Probe())
    m.ram, m.gpu = mon.memory_sources.ram_source(), None
    m.update_settings({"black_box": False})
    m.hook = hook.Hook(module, m)
    m.hook.install()
    executor = comfy_runtime.executor()
    try:
        for prompt in (TIMED, TIMED, FAILING):
            executor, valid = comfy_runtime.run(copy.deepcopy(prompt), executor,
                                                {"extra_pnginfo": {"workflow": {"id": "wf-times"}}})
            assert valid[0], valid[1]
    finally:
        m.hook.uninstall()
    runs = {}
    for told in m.probe.times:
        runs.setdefault(told["prompt_id"], (told["workflow"], []))[1].extend(told["nodes"])
    assert not os.path.exists(m.runs_dir)  # nothing logged
    return list(runs.values())


def test_every_node_of_an_unarmed_run_tells_its_time(timed):
    workflow, nodes = timed[0]
    assert workflow == "wf-times"
    assert sorted((n["id"], n["node"], n["state"]) for n in nodes) == [
        ("1", "1", "executed"), ("4", "4", "executed"), ("7:2", "7:2", "executed")], nodes
    assert all(isinstance(n["seconds"], float) and n["seconds"] >= 0 for n in nodes), nodes


def test_a_run_served_from_the_cache_tells_every_node_cached(timed):
    """Every node is in the cache when the run starts (its first node start tells them); the output node, the only one
    ComfyUI calls, tells it again."""
    nodes = timed[1][1]
    assert {(n["node"], n["state"], n["seconds"]) for n in nodes} == {
        ("1", "cached", None), ("7:2", "cached", None), ("4", "cached", None)}, nodes


def test_a_node_that_fails_tells_its_time_as_failed(timed):
    nodes = timed[2][1]
    assert [(n["node"], n["state"]) for n in nodes] == [("5", "failed")] and nodes[0]["seconds"] >= 0, nodes
