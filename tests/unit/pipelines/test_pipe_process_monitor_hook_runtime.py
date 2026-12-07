"""The Process Monitor's hook (pipelines/process_monitor/hook.py) on the real ComfyUI's executor, in this process (the
comfy_runtime fixture): the execution.py hook point found on this ComfyUI and wrapped around the real executor for one
armed run, then the same prompt queued again and served from the cache; a Monitor of its own in a temporary folder
(pipelines/process_monitor/monitor.py), its black box read back (blackbox.py)."""

import copy

import pytest

from _prompt import N

PROMPT = {
    "1": N("EmptyImage", width=64, height=48, batch_size=2, color=0),
    "2": N("ImageInvert", image=["1", 0]),
    "3": N("BC_MathExpression", expression="a.width", a=["2", 0]),
    "4": N("PreviewImage", images=["2", 0]),
}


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

    class Probe:
        def running(self):
            return None

        def status(self, prompt_id):
            return "success"

        def last_node(self):
            return None

        def push(self, payload):
            pass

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
