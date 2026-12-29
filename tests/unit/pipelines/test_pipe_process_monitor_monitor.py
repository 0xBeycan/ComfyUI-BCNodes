"""The monitor controller and the execution.py hook (pipelines/process_monitor/{monitor,hook}.py), the node times
included, against fakes: a fake execution module with ComfyUI's execute signature, fake caches and execution
list, a fake RAM reader and a fake prompt queue; core's DynamicPrompt, its ExecutionResult, and ComfyUI's loaded models
as core's LoadedModel of core's ModelPatcher; the hook point found on core's execution module, each condition it
refuses set by replacing core's execute or taking away the class or method it reads. The fake execute and its caches
stay because each test scripts what a node leaves behind (its outputs, a node that runs again as PENDING, RAM that
grows or spikes mid-node) on test nodes ComfyUI does not have: core's output cache keys an entry by the node's input
signature, computed from the node classes registered in ComfyUI. The real executor with the hook runs in
tests/unit/pipelines/test_pipe_process_monitor_hook_runtime.py.
"""

import asyncio
import builtins
import collections
import contextlib
import functools
import gc
import os
import sys
import threading
import time
import types
import weakref
from collections import namedtuple

import pytest
import torch
from comfy.model_management import LoadedModel
from comfy_execution.graph import DynamicPrompt
from execution import ExecutionResult as Result

Entry = namedtuple("CacheEntry", "ui outputs")


class FakeRam:
    kind, version, limit = "fake", None, 1000

    def __init__(self, value=100, kills=0, container="boot:1"):
        self.value, self.kills, self.container = value, kills, container

    def describe(self):
        return "fake RAM"

    def read(self):
        return {"ram": self.value, "ram_limit": self.limit}

    def oom_kills(self):
        return self.kills

    def identity(self):
        return self.container

    def open_peak_window(self):
        return None


class RawPeak:
    """memory.peak through a descriptor: usage with page cache, above the RAM reading."""

    def __init__(self, raw):
        self.raw = raw

    def close(self):
        return self.raw


class FakeGpu:
    """torch's CUDA peak counter: max since the last reset."""

    def __init__(self):
        self.now, self.top = 0, 0
        self.entered, self.readers = [], set()

    def enter_thread(self):
        self.entered.append(threading.get_ident())

    def read(self):
        self.readers.add(threading.get_ident())
        return {"vram": self.now}

    def alloc(self, n):
        self.now = n
        self.top = max(self.top, n)

    def reset_peak(self):
        self.readers.add(threading.get_ident())
        self.top = self.now

    def peak(self):
        self.readers.add(threading.get_ident())
        return {"vram_peak": self.top}


class Probe:
    def __init__(self):
        self.prompt, self.pushed, self.times = None, [], []

    def running(self):
        return (self.prompt, {"extra_pnginfo": {"workflow": {"id": "wf-1"}}}) if self.prompt else None

    def status(self, prompt_id):
        return "success"

    def last_node(self):
        return None

    def push(self, payload):
        self.pushed.append(payload)

    def push_times(self, payload):
        self.times.append(payload)


class Cache:
    def __init__(self):
        self.cache, self.subcaches = {}, {}

    def get_local(self, uid):
        return self.cache.get(uid)


PROMPT = {"1": {"class_type": "Load", "inputs": {}}, "2": {"class_type": "Grow", "inputs": {"image": ["1", 0], "n": 3}}}


def fake_execution(behaviour):
    """A module whose execute has ComfyUI's signature; behaviour(uid, caches, executed) -> Result."""
    async def execute(server, dynprompt, caches, current_item, extra_data, executed, prompt_id, execution_list,
                      pending_subgraph_results, pending_async_nodes, ui_outputs, asset_manager):
        return (behaviour(current_item, caches, executed, execution_list), None, None)
    return types.SimpleNamespace(execute=execute)


def produce(uid, caches, executed, execution_list):
    """Node 1 makes a 2 x 4 x 4 x 3 image; node 2 reads it and makes one twice as tall."""
    out = torch.zeros(2, 4 if uid == "1" else 8, 4, 3)
    entry = Entry(None, [[out]])
    caches.outputs.cache[uid] = entry
    execution_list.execution_cache.setdefault("2", {})[uid] = entry
    executed.add(uid)
    return Result.SUCCESS


def call_execute(module, uid, caches, executed, execution_list, prompt_id="p1"):
    extra = {"extra_pnginfo": {"workflow": {"id": "wf-1"}}}
    return asyncio.run(module.execute(None, DynamicPrompt(PROMPT), caches, uid, extra, executed, prompt_id, execution_list, {}, {}, {},
                                      None))


@pytest.fixture
def mon(bcnodes, monkeypatch):
    """The monitor module. A run file a test leaves open (a run it never ends, as a killed process leaves it) is closed
    after the test, as the process's end closes it."""
    import comfy.model_management as mm

    monkeypatch.setattr(mm, "current_loaded_models", [])  # no model loaded
    run_log = bcnodes["pipelines.process_monitor.blackbox"].RunLog
    opened = []

    def init(self, path, _init=run_log.__init__):
        _init(self, path)
        opened.append(self)

    monkeypatch.setattr(run_log, "__init__", init)
    yield bcnodes["pipelines.process_monitor.monitor"]
    for log in opened:
        log.close()


@pytest.fixture
def hk(bcnodes):
    return bcnodes["pipelines.process_monitor.hook"]


def make_monitor(mon, tmp_path, ram=None):
    m = mon.Monitor(str(tmp_path), Probe(), platform="linux")
    m.ram, m.gpu = ram or FakeRam(), None
    return m


def records(bcnodes, tmp_path):
    bb = bcnodes["pipelines.process_monitor.blackbox"]
    return bb.read_records(bb.run_files(str(tmp_path / "runs"))[0])


def test_hook_find_needs_the_coroutine_and_get_local(hk, monkeypatch):
    import comfy_execution.caching as caching
    import execution

    with monkeypatch.context() as m:  # an output cache that does not import (a foreign or broken ComfyUI)
        m.delattr(caching, "BasicCache")
        module, reason = hk.find()
        assert module is None and "cannot be imported" in reason
    assert hk.find() == (execution, None)  # core's execute and output cache
    with monkeypatch.context() as m:
        m.setattr(execution, "execute", fake_execution(produce).execute)  # ComfyUI's signature
        assert hk.find() == (execution, None)
        m.setattr(execution, "execute", lambda server, dynprompt: None)
        assert "not a coroutine" in hk.find()[1]

        async def short(server, dynprompt, caches, current_item):
            return None
        m.setattr(execution, "execute", short)
        assert "extra_data, executed, prompt_id, execution_list" in hk.find()[1]
    monkeypatch.delattr(caching.BasicCache, "get_local")
    assert "get_local" in hk.find()[1]


def test_hook_installs_passes_results_through_and_uninstalls(hk):
    module = fake_execution(produce)
    original = module.execute
    seen = []

    class Recorder:
        def node_start(self, call):
            seen.append(("start", call.current_item, call.prompt_id))
            return call.current_item

        def node_end(self, token, call, result, seconds):
            seen.append(("end", token, result[0].name))

    hook = hk.Hook(module, Recorder())
    hook.install()
    assert module.execute is hook.wrapper
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    assert call_execute(module, "1", caches, executed, el)[0] is Result.SUCCESS
    assert seen == [("start", "1", "p1"), ("end", "1", "SUCCESS")] and hook.seconds > 0
    hook.uninstall()
    assert module.execute is original


def test_hook_error_stops_measurement_never_the_node(hk, caplog):
    module = fake_execution(produce)

    class Broken:
        def node_start(self, call):
            raise RuntimeError("boom")

    hook = hk.Hook(module, Broken())
    hook.install()
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    assert call_execute(module, "1", caches, executed, el)[0] is Result.SUCCESS and "1" in executed
    assert not hook.active and "per-node measurement stopped" in hook.error and "boom" in hook.error
    assert "boom" in caplog.text


def test_hook_stays_in_a_later_wrapper_chain(hk):
    module = fake_execution(produce)
    hook = hk.Hook(module, object())
    hook.install()
    later = hook.wrapper

    async def other_pack(*a, **k):
        return await later(*a, **k)
    module.execute = other_pack
    hook.uninstall()
    assert module.execute is other_pack and not hook.active  # a pass-through inside the other pack's chain


@pytest.mark.parametrize("third_pack", [False, True])
def test_hook_turned_on_again_keeps_a_later_wrapper_chain(hk, third_pack):
    """On again after off, the wrapper another pack put around it (and, through functools.wraps, a wrapper put around
    that one meanwhile) stays: the hook only turns itself on again inside the chain; put on top again it would cut the
    other pack out."""
    module = fake_execution(produce)
    started = []

    class Recorder:
        def node_start(self, call):
            started.append(call.current_item)

        def node_end(self, token, call, result, seconds):
            pass

    hook = hk.Hook(module, Recorder())
    hook.install()
    later, passed = hook.wrapper, []

    async def other_pack(*a, **k):
        passed.append("other")
        return await later(*a, **k)
    module.execute = other_pack
    hook.uninstall()
    if third_pack:
        @functools.wraps(other_pack)
        async def third(*a, **k):
            passed.append("third")
            return await other_pack(*a, **k)
        module.execute = third
    top = module.execute
    hook.install()
    assert module.execute is top and hook.active
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    assert call_execute(module, "1", caches, executed, el)[0] is Result.SUCCESS
    assert passed == ["third", "other"][not third_pack:] and started == ["1"]


def test_armed_run_records_nodes(mon, hk, bcnodes, tmp_path):
    m = make_monitor(mon, tmp_path)
    module = fake_execution(produce)
    m.hook = hk.Hook(module, m)
    m.hook.install()
    m.arm(True)
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    m.probe.prompt = "p1"
    call_execute(module, "1", caches, executed, el)
    m.ram.value = 300
    call_execute(module, "2", caches, executed, el)
    with m._lock:
        m._end_run("success")
    recs = records(bcnodes, tmp_path)
    kinds = [r["type"] for r in recs]
    assert kinds == ["start", "cached", "node", "node_end", "node", "node_end", "end"]
    start, n2, end2 = recs[0], recs[4], recs[5]
    assert recs[1]["nodes"] == []  # nothing was in the cache
    assert start["armed"] and start["workflow_id"] == "wf-1" and start["oom_kills"] == 0
    assert n2["inputs"] == [{"name": "image", "bytes": 2 * 4 * 4 * 3 * 4, "count": 1,
                             "tensors": [{"shape": [2, 4, 4, 3], "dtype": "float32", "device": "cpu", "bytes": 384}]}]
    assert n2["cache"] == 384 and n2["ram"] == 300
    assert end2["state"] == "executed" and end2["output_bytes"] == 768 and end2["cache"] == 384 + 768
    assert end2["peak_source"].startswith("sampler maximum") and end2["ram_peak"] == 300
    assert recs[-1]["monitor"]["hook_s"] > 0
    assert m.measurement("wf-1")["nodes"]["2"]["output_bytes"] == 768  # kept for Emulate's calibration
    # with the workflow it ran (class and inputs of each node, as the run started), so Emulate can tell a change
    assert m.measurement("wf-1")["prompt"] == {nid: {"class_type": n["class_type"], "inputs": n["inputs"]} for nid, n in PROMPT.items()}
    assert m.measurement("../settings") is None and m.measurement(None) is None  # an id is a plain token, never a path
    assert not m.armed_next  # one run only


@pytest.mark.parametrize("name", ["wf-1.json", "wf-1.json.tmp"])
def test_a_measurement_file_that_is_a_link_out_is_refused(mon, tmp_path, name):
    m = make_monitor(mon, tmp_path / "pm")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "secret.json").write_text('{"prompt": {}, "nodes": {}}', encoding="utf-8")
    (tmp_path / "pm" / "measurements").mkdir(parents=True)
    (tmp_path / "pm" / "measurements" / name).symlink_to(elsewhere / "secret.json")
    with pytest.raises(ValueError, match=f"^Process Monitor: the measurement file .*{name} is a link that leads out of its "
                                         "folder "):
        m.measurement("wf-1")


def test_node_ram_peak_is_the_ram_reading_and_memory_peak_stays_apart(mon, hk, bcnodes, tmp_path):
    """ram_start, ram_end and the sampled RAM are the RAM reading, page cache out; cgroup memory.peak also counts page
    cache, so the node's ram_peak is the reading's peak and memory.peak is ram_peak_raw. Emulate's transient
    (ram_peak - ram_start - outputs) then counts no page cache."""
    ram = FakeRam(100)
    ram.open_peak_window = lambda: RawPeak(5000)  # files read during the node filled the page cache
    m = make_monitor(mon, tmp_path, ram)

    def grows(uid, caches, executed, execution_list):
        ram.value = 400
        m._tick(live=False)  # a sample during the node
        ram.value = 200
        return produce(uid, caches, executed, execution_list)
    module = fake_execution(grows)
    m.hook = hk.Hook(module, m)
    m.hook.install()
    m.arm(True)
    m.probe.prompt = "p1"
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    call_execute(module, "1", caches, executed, el)
    with m._lock:
        m._end_run("success")
    end = [r for r in records(bcnodes, tmp_path) if r["type"] == "node_end"][0]
    assert (end["ram_start"], end["ram_peak"], end["ram_end"], end["ram_peak_raw"]) == (100, 400, 200, 5000)
    assert end["peak_source"].startswith("sampler maximum")


def test_a_node_records_comfyuis_pinned_weights_at_its_start_and_end(mon, hk, bcnodes, tmp_path, monkeypatch):
    """A node that loads a model grows ComfyUI's pinned weights (model_management.TOTAL_PINNED_MEMORY): the node's
    records carry it at its start and end, for Emulate to take the model out of the node's tensors."""
    import comfy.model_management as mm

    monkeypatch.setattr(mm, "TOTAL_PINNED_MEMORY", 3)
    m = make_monitor(mon, tmp_path)

    def loads(uid, caches, executed, execution_list):
        mm.TOTAL_PINNED_MEMORY = 3 + 20
        return produce(uid, caches, executed, execution_list)
    module = fake_execution(loads)
    m.hook = hk.Hook(module, m)
    m.hook.install()
    m.arm(True)
    m.probe.prompt = "p1"
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    call_execute(module, "1", caches, executed, el)
    with m._lock:
        m._end_run("success")
    start, end = [r for r in records(bcnodes, tmp_path) if r["type"] in ("node", "node_end")]
    assert (start["pinned"], end["pinned_start"], end["pinned_end"]) == (3, 3, 23)


@pytest.mark.parametrize("missed", ["monitor turned off", "node end failed"])
def test_a_node_whose_end_the_monitor_misses_leaves_no_memory_peak_descriptor_open(mon, hk, tmp_path, monkeypatch, missed):
    """An armed node's memory.peak window is closed when node_end never closes it: the monitor turned off while the
    node ran (the hook calls node_end only while it is active), or node_end failing before it got to the window."""
    path = tmp_path / "memory.peak"
    path.write_text("0\n")
    opened = []
    ram = FakeRam(100)

    def window():
        opened.append(os.open(path, os.O_RDWR))
        return mon.memory_sources.PeakWindow(opened[-1])
    ram.open_peak_window = window
    m = make_monitor(mon, tmp_path / "pm", ram)

    def node(uid, caches, executed, execution_list):
        if missed == "monitor turned off":
            m.hook.uninstall()  # stop()'s first step, from a route's thread while the node runs
        return produce(uid, caches, executed, execution_list)
    module = fake_execution(node)
    m.hook = hk.Hook(module, m)
    m.hook.install()
    m.arm(True)
    m.probe.prompt = "p1"
    if missed == "node end failed":
        def gone(payload):  # node_end's message (the node's time), not node_start's (the cached nodes)
            if any(n["state"] == "executed" for n in payload["nodes"]):
                raise ConnectionResetError("the browser went away")
        m.probe.push_times = gone
        monkeypatch.setattr(hk.logging, "exception", lambda *args, **kwargs: None)  # a kept record would keep the frame
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    assert call_execute(module, "1", caches, executed, el)[0] is Result.SUCCESS
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])


def test_run_vram_peak_is_torchs_peak_across_the_node_resets(mon, hk, bcnodes, tmp_path):
    """An armed run resets torch's peak at every node start for the node's own peak; the run's peak keeps
    each node's and what came between."""
    m = make_monitor(mon, tmp_path)
    m.gpu = gpu = FakeGpu()
    peaks = {"1": 700, "2": 300}

    def spikes(uid, caches, executed, execution_list):
        gpu.alloc(peaks[uid])
        gpu.alloc(50)  # freed before the sampler saw it
        return produce(uid, caches, executed, execution_list)
    module = fake_execution(spikes)
    m.hook = hk.Hook(module, m)
    m.hook.install()
    m.arm(True)
    m.probe.prompt = "p1"
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    gpu.alloc(900)  # before the run: not the run's
    gpu.alloc(10)
    call_execute(module, "1", caches, executed, el)
    gpu.alloc(800)  # between the nodes: before node 2's reset
    gpu.alloc(50)
    call_execute(module, "2", caches, executed, el)
    with m._lock:
        m._end_run("success")
    recs = records(bcnodes, tmp_path)
    assert [r["vram_peak"] for r in recs if r["type"] == "node_end"] == [700, 300]
    assert recs[-1]["type"] == "end" and recs[-1]["vram_peak"] == 800
    bb = bcnodes["pipelines.process_monitor.blackbox"]
    assert bb.run_report(recs)["vram_peak"] == 800


def test_a_sampler_error_ends_the_run_with_its_end_record(mon, hk, bcnodes, tmp_path, monkeypatch, caplog):
    """The sampler thread that dies of an error writes the run's end record first: a run without one
    reads as a crash at the next start. The hook stops too: no run starts without the sampler."""
    module = fake_execution(produce)
    ram = FakeRam(100)
    monkeypatch.setattr(mon, "PERIOD", 0.001)
    monkeypatch.setattr(mon, "find", lambda: (module, None))
    monkeypatch.setattr(mon.memory_sources, "ram_source", lambda: ram)
    monkeypatch.setattr(mon.memory_sources, "gpu_source", lambda: None)
    m = mon.Monitor(str(tmp_path), TickingProbe(), platform="linux")
    m.start()
    try:
        m.probe.prompt = "p1"
        m.probe.sampled()
        assert m.run is not None

        def broken():
            raise OSError("cgroup file gone")
        ram.read = broken
        m._thread.join(5)
        assert not m._thread.is_alive() and "cgroup file gone" in m.error
    finally:
        m.stop()
    end = records(bcnodes, tmp_path)[-1]
    assert end["type"] == "end" and end["status"].startswith("monitor stopped during the run")
    assert module.execute is not m.hook.wrapper and m.run is None


def test_the_sampler_thread_enters_the_gpu_source_before_its_first_read(mon, tmp_path, monkeypatch):
    """A CUDA read from the sampler thread during another thread's graph capture aborts the process
    unless the sampler thread switched itself to the relaxed capture mode first (CudaMemory.enter_thread)."""
    gpu = FakeGpu()
    monkeypatch.setattr(mon, "PERIOD", 0.001)
    monkeypatch.setattr(mon, "LIVE_EVERY", 1)
    monkeypatch.setattr(mon, "find", lambda: (None, "no hook in this test"))
    monkeypatch.setattr(mon.memory_sources, "ram_source", lambda: FakeRam())
    monkeypatch.setattr(mon.memory_sources, "gpu_source", lambda: gpu)
    m = mon.Monitor(str(tmp_path), TickingProbe(), platform="linux")
    m.start()
    try:
        m.probe.sampled()
        sampler = m._thread.ident
    finally:
        m.stop()
    assert gpu.entered == [sampler] and gpu.readers == {sampler}


def test_cached_and_pending_nodes(mon, hk, bcnodes, tmp_path):
    m = make_monitor(mon, tmp_path)
    calls = {"n": 0}

    def behaviour(uid, caches, executed, el):
        if uid == "1":  # served from the cache: SUCCESS without being executed
            caches.outputs.cache["1"] = Entry(None, [[torch.zeros(3)]])
            return Result.SUCCESS
        calls["n"] += 1
        if calls["n"] == 1:
            return Result.PENDING
        return produce(uid, caches, executed, el)

    module = fake_execution(behaviour)
    m.hook = hk.Hook(module, m)
    m.hook.install()
    m.arm(True)
    m.probe.prompt = "p1"
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    for uid in ("1", "2", "2"):
        call_execute(module, uid, caches, executed, el)
    with m._lock:
        m._end_run("success")
    ends = [r for r in records(bcnodes, tmp_path) if r["type"] == "node_end"]
    assert [(e["node"], e["state"]) for e in ends] == [("1", "cached"), ("2", "executed")]
    assert "seconds" not in ends[0] and ends[0]["output_bytes"] == 12  # from cache, not measured


# -- node times ------------------------------------------------------------------------------------


def told(m):
    """[(prompt id, workflow id, [(id, node, state, seconds)])] of the node times the monitor told the browsers."""
    return [(t["prompt_id"], t["workflow"], [(n["id"], n["node"], n["state"], n["seconds"]) for n in t["nodes"]])
            for t in m.probe.times]


def test_every_node_of_an_unarmed_run_tells_its_time(mon, hk, tmp_path):
    """No run armed and the black box off: nothing is measured or logged, yet every node tells its time as it ends.
    The run's first node start tells the run first, with the nodes the output cache serves (none in the first run,
    both in the second)."""
    m = make_monitor(mon, tmp_path)
    m.update_settings({"black_box": False})
    module = fake_execution(produce)
    m.hook = hk.Hook(module, m)
    m.hook.install()
    m.probe.prompt = "p1"
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    for uid in ("1", "2"):
        call_execute(module, uid, caches, executed, el)
    m.probe.prompt = "p2"
    call_execute(module, "2", caches, set(), el, prompt_id="p2")
    times = told(m)
    assert [(p, w, [(i, n, s) for i, n, s, _ in nodes]) for p, w, nodes in times] == [
        ("p1", "wf-1", []), ("p1", "wf-1", [("1", "1", "executed")]), ("p1", "wf-1", [("2", "2", "executed")]),
        ("p2", "wf-1", [("1", "1", "cached"), ("2", "2", "cached")]), ("p2", "wf-1", [("2", "2", "executed")])]
    assert all(isinstance(s, float) and s >= 0 for t in (times[1], times[2], times[4]) for *_, s in t[2])
    assert [s for *_, s in times[3][2]] == [None, None]  # served from the cache: no time
    assert not (tmp_path / "runs").exists()  # nothing logged


def test_node_times_of_cached_failed_pending_and_expanded_nodes(mon, hk, tmp_path):
    """A node served from the cache tells `cached` with no time (its call only fetched the outputs); a node that runs
    again (PENDING: lazy inputs, an expansion, an async node) tells the sum of its calls once, at its last; a node
    another node expanded into tells its time on that node (its display id); a node that failed, or whose call raised,
    tells `failed` with its time."""
    m = make_monitor(mon, tmp_path)
    m.update_settings({"black_box": False})
    dynprompt = DynamicPrompt(PROMPT)
    dynprompt.add_ephemeral_node("2.0.0.1", {"class_type": "Grow", "inputs": {}}, "2", "2")
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    extra = {"extra_pnginfo": {"workflow": {"id": "wf-1"}}}

    def node(uid, result, seconds, prompt_id="p1"):
        m.probe.prompt = prompt_id
        call = hk.Call(dynprompt, caches, uid, extra, executed, prompt_id, el)
        m.node_end(m.node_start(call), call, None if result is None else (result, None, None), seconds)

    node("1", Result.SUCCESS, 0.001)  # not in executed: from the cache
    node("2", Result.PENDING, 1.25)  # expands into 2.0.0.1, then runs again
    executed.add("2.0.0.1")
    node("2.0.0.1", Result.SUCCESS, 0.5)
    executed.add("2")
    node("2", Result.SUCCESS, 0.25)
    node("1", Result.FAILURE, 2.0, "p2")
    node("2", None, 0.75, "p3")
    assert [n for _, _, nodes in told(m) for n in nodes] == [
        ("1", "1", "cached", None), ("2.0.0.1", "2", "executed", 0.5), ("2", "2", "executed", 1.5),
        ("1", "1", "failed", 2.0), ("2", "2", "failed", 0.75)]
    assert [p for p, _, nodes in told(m) if not nodes] == ["p1", "p2", "p3"]  # each run told at its first node start


def test_performance_lists_the_nodes_that_ended_before_it(mon, hk, tmp_path, monkeypatch):
    """performance()'s nodes (bc_performance): every node of the running prompt that ended before the call, in the
    order they ended, as told to the browsers, with its class and title (the UI's, _meta; its class without one); a
    node served from the cache with no time. A new prompt starts the list again."""
    m = make_monitor(mon, tmp_path)
    m.update_settings({"black_box": False})
    monkeypatch.setattr(mon.Monitor, "enabled", property(lambda self: True))
    dynprompt = DynamicPrompt({"1": {**PROMPT["1"], "_meta": {"title": "Source"}}, "2": PROMPT["2"]})
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    extra = {"extra_pnginfo": {"workflow": {"id": "wf-1"}}}
    m.probe.prompt = "p1"
    for uid, seconds in (("1", 0.001), ("2", 1.5)):
        if uid == "2":
            executed.add(uid)  # node 1 was not: served from the cache
        call = hk.Call(dynprompt, caches, uid, extra, executed, "p1", el)
        m.node_end(m.node_start(call), call, (Result.SUCCESS, None, None), seconds)
    assert m.performance()["nodes"] == [
        {"id": "1", "node": "1", "class_type": "Load", "title": "Source", "state": "cached", "seconds": None},
        {"id": "2", "node": "2", "class_type": "Grow", "title": "Grow", "state": "executed", "seconds": 1.5}]
    m.probe.prompt = "p2"
    assert m.performance()["nodes"] == []


def test_no_node_time_is_told_while_the_monitor_is_off(mon, tmp_path, monkeypatch):
    module = fake_execution(produce)
    monkeypatch.setattr(mon, "find", lambda: (module, None))
    m = mon.Monitor(str(tmp_path / "pm"), Probe())
    m.probe.prompt = "p1"
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    call_execute(module, "1", caches, executed, el)  # never started
    m.set_enabled(True)
    try:
        call_execute(module, "2", caches, executed, el)
    finally:
        m.set_enabled(False)
    m.probe.prompt = "p2"
    call_execute(module, "2", caches, set(), el, prompt_id="p2")  # turned off
    assert [(p, [(i, s) for i, _, s, _ in nodes]) for p, _, nodes in told(m)] == [
        ("p1", [("1", "cached")]), ("p1", [("2", "executed")])]


def test_sampler_runs_and_threshold_snapshot(mon, bcnodes, tmp_path, monkeypatch):
    """Without the hook the sampler writes the threshold's stack record only: the census of the live
    tensors is the execution thread's, at a node boundary, which only the hook reaches."""
    import comfy.model_management as mm

    stopped = []
    monkeypatch.setattr(mm, "interrupt_current_processing", lambda value=True: stopped.append(value))
    m = make_monitor(mon, tmp_path)
    m.update_settings({"threshold": 0.85, "stop_at_threshold": True})
    m.probe.prompt = "p1"
    m._tick(live=True)  # starts the run, logs a sample, pushes the live bars
    m.ram.value = 900  # crosses 85 % of 1000
    m._tick(live=False)
    m._tick(live=False)  # once per run
    m.probe.prompt = None
    m._tick(live=False)  # the queue is empty: the run ends with the queue's status
    recs = records(bcnodes, tmp_path)
    assert [r["type"] for r in recs] == ["start", "sample", "sample", "snapshot", "sample", "end"]
    stack = recs[3]
    assert "census" not in stack and stack["ram"] == 900 and stack["stopped"] and stopped == [True]
    assert recs[0]["models_loaded"] is None  # the sampler started the run: it never lists ComfyUI's models
    assert recs[-1]["status"] == "success" and m.run is None
    assert m.probe.pushed[0]["run"]["prompt_id"] == "p1" and m.probe.pushed[0]["ram"] == 100


def test_samples_carry_the_execution_threads_line(mon, tmp_path):
    m = make_monitor(mon, tmp_path)
    ready, done = threading.Event(), threading.Event()

    def node_code():  # stands in for a node's function: this file is not in site-packages
        ready.set()
        done.wait(5)

    t = threading.Thread(target=node_code)
    t.start()
    ready.wait(5)
    m.probe.prompt = "p1"
    with m._lock:
        m._start_run("p1", {})
    m.exec_thread = t.ident  # what the hook records at node start
    sample = m._sample(m.run)
    done.set()
    t.join()
    assert "test_pipe_process_monitor_monitor.py" in sample["line"] and sample["line"].endswith("node_code")
    assert "threading.py" in sample["top"]  # the innermost frame is the stdlib's Event.wait


def test_snapshot_keeps_no_local_of_the_execution_thread_alive(mon, bcnodes, tmp_path):
    """Reading a running frame's locals from another thread leaves a copy of them on the frame: a
    tensor the node then deletes would stay alive until its function returns. The snapshot reads the
    stack as file names, line numbers and function names only."""
    m = make_monitor(mon, tmp_path)
    ready, snapped, freed = threading.Event(), threading.Event(), []

    def node_code():
        stacked = torch.zeros(16, 1024, 1024, dtype=torch.uint8)  # 16 MiB
        ref = weakref.ref(stacked)
        ready.set()
        snapped.wait(5)
        del stacked
        freed.append(ref() is None)

    t = threading.Thread(target=node_code)
    t.start()
    ready.wait(5)
    try:
        m.probe.prompt = "p1"
        with m._lock:
            m._start_run("p1", {})
        m.exec_thread = t.ident  # what the hook records at node start
        m.update_settings({"threshold": 0.5})
        m.ram.value = 600
        m._tick(live=False)
    finally:
        snapped.set()
        t.join()
    assert freed == [True]
    (stack,) = [r for r in records(bcnodes, tmp_path) if r["type"] == "snapshot"]
    assert "census" not in stack and stack["line"].endswith("node_code") and any("in node_code" in line for line in stack["stack"])


class TickingProbe(Probe):
    """Counts the sampler's ticks: each one calls running() first."""

    def __init__(self):
        super().__init__()
        self.ticks = 0

    def running(self):
        self.ticks += 1
        return super().running()

    def sampled(self, timeout=5.0):
        """Returns once a whole tick ran after this call: the sampler read the caller's stack."""
        end, deadline = self.ticks + 2, time.monotonic() + timeout
        while self.ticks < end:
            if time.monotonic() > deadline:
                raise TimeoutError("the monitor's sampler did not tick")
            time.sleep(0.0005)


def run_under_the_monitor(mon, bcnodes, tmp_path, monkeypatch, node, ram, hooked=True, armed=True):
    """Runs node(probe) as ComfyUI runs a node, under the whole monitor: inside execute through the
    hook, the run armed (hooked and armed; else as on a ComfyUI without the hook point: the sampler looks for the
    execution thread on every thread's stack at every tick), the black box on, the sampler thread
    ticking every millisecond. The garbage collector is paused, as it practically is in a GPU loop that
    allocates as much as it frees: only reference counting frees. ram is a FakeRam or its value. Returns
    the run's records."""
    def behaviour(uid, caches, executed, execution_list):
        node(probe)
        executed.add(uid)
        return Result.SUCCESS

    module, probe = fake_execution(behaviour), TickingProbe()
    monkeypatch.setattr(mon, "PERIOD", 0.001)
    monkeypatch.setattr(mon, "find", lambda: (module, None) if hooked else (None, "no hook point"))
    ram = ram if isinstance(ram, FakeRam) else FakeRam(ram)
    monkeypatch.setattr(mon.memory_sources, "ram_source", lambda: ram)
    monkeypatch.setattr(mon.memory_sources, "gpu_source", lambda: None)
    m = mon.Monitor(str(tmp_path), probe, platform="linux")
    m.start()
    gc.disable()
    try:
        if hooked and armed:
            m.arm(True)
        probe.prompt = "p1"
        caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
        assert call_execute(module, "2", caches, executed, el)[0] is Result.SUCCESS
        probe.prompt = None
        probe.sampled()  # the sampler ends the run
    finally:
        gc.enable()
        m.stop()
    return records(bcnodes, tmp_path)


def slice_loop(survived, slices=20, ram=None):
    """A node's loop over time slices, as SeedVR2's encode: each iteration makes its tensors in a call of
    its own (the model's encode) while the monitor's sampler reads the stack, then appends to survived
    how many of them are still alive when the iteration ends. With ram (a FakeRam), the first encode
    raises it past the threshold before the sampler reads the stack: the snapshot is taken inside encode."""
    def encode(x, refs, probe):  # the model call: its activations live in this frame
        h = x * 2
        refs.append(weakref.ref(h))
        if ram is not None:
            ram.value = 900
        probe.sampled()  # the sampler reads the stack while h is alive
        return h.sum(dim=0)

    def node(probe):
        for i in range(slices):
            refs = []
            x = torch.full((64, 64), float(i))  # the slice
            latent = encode(x, refs, probe)
            refs += [weakref.ref(x), weakref.ref(latent)]
            del x, latent
            survived.append(sum(r() is not None for r in refs))
    return node


def test_a_node_loop_frees_every_iteration_under_the_monitor(mon, bcnodes, tmp_path, monkeypatch):
    """A SeedVR2 encode loop (one time slice per iteration) held flat VRAM without the monitor and grew
    slice after slice with it on, to an OOM: the sampler's stack reads kept the frames it saw in a
    reference cycle, and every call of the node that ended while kept kept its locals until the garbage
    collector ran. Under the whole monitor, with the RAM threshold's snapshot taken during the loop,
    every tensor of an iteration is freed when the iteration ends, as without the monitor; the records
    are all there. RAM crosses the threshold inside the first encode: a RAM over it from the start would
    take the snapshot at the run's first sample, wherever the execution thread is then (the hook's node
    start, the loop between two encodes), and the stack would miss encode. A sample can also land before
    the node's start and between its end and the run's end (all three made this test flaky)."""
    survived, ram = [], FakeRam(100)
    recs = run_under_the_monitor(mon, bcnodes, tmp_path, monkeypatch, slice_loop(survived, ram=ram), ram=ram)
    assert survived == [0] * 20, f"tensors alive after each iteration: {survived}"
    # the sampler may log a sample between the node's end and the run's end (the queue still runs it)
    assert [r["type"] for r in recs if r["type"] not in ("sample", "snapshot")] == ["start", "cached", "node", "node_end", "end"]
    end = [r for r in recs if r["type"] == "node_end"][0]
    assert end["state"] == "executed" and end["node"] == "2"
    # the sampler may start the run from the queue before the hook's node start: those samples name no node
    node_t = [r for r in recs if r["type"] == "node"][0]["t"]
    samples = [r for r in recs if r["type"] == "sample" and r["t"] >= node_t]
    assert len(samples) >= 40 and all(s["node"] == "2" and s["class_type"] == "Grow" for s in samples)
    assert any(s.get("line", "").endswith(" sampled") and "test_pipe_process_monitor_monitor.py" in s["line"] for s in samples)
    stack, full = [r for r in recs if r["type"] == "snapshot"]
    assert any("in encode" in line for line in stack["stack"]) and any("in node" in line for line in stack["stack"])
    assert stack["stack"] == full["stack"] and isinstance(full["census"]["groups"], list)
    assert full["scope"] == "whole process, when node 2 ended"


def test_the_execution_thread_search_frees_every_iteration(mon, bcnodes, tmp_path, monkeypatch):
    """Without the hook the sampler reads every thread's stack at every tick to find the execution
    thread: that read keeps no frame either."""
    survived = []
    recs = run_under_the_monitor(mon, bcnodes, tmp_path, monkeypatch, slice_loop(survived), ram=100, hooked=False)
    assert survived == [0] * 20, f"tensors alive after each iteration: {survived}"
    assert [r["type"] for r in recs if r["type"] != "sample"] == ["start", "end"] and len(recs) > 40


def test_a_long_call_frees_every_step_under_the_monitor(mon, bcnodes, tmp_path, monkeypatch):
    """KSampler's case: one long call (the sampler) runs the steps, and each step's tensors are made in
    the calls below it while the monitor's sampler reads the stack. Each step's tensors, its input
    among them, are freed when the step ends."""
    survived = []

    def model(x, refs, probe):
        h = x + 1
        refs.append(weakref.ref(h))
        probe.sampled()
        return h * 0.5

    def step(x, refs, probe):
        noise = model(x, refs, probe)
        refs.append(weakref.ref(noise))
        return x - 0.1 * noise

    def sample(x, steps, probe):  # the long call
        for _ in range(steps):
            refs = [weakref.ref(x)]  # the step's input, replaced by its output
            x = step(x, refs, probe)
            survived.append(sum(r() is not None for r in refs))
        return x

    def node(probe):
        sample(torch.zeros(64, 64), 20, probe)

    recs = run_under_the_monitor(mon, bcnodes, tmp_path, monkeypatch, node, ram=100)
    assert survived == [0] * 20, f"tensors alive after each iteration: {survived}"
    assert [r["type"] for r in recs if r["type"] != "sample"] == ["start", "cached", "node", "node_end", "end"]


def fill_tuples(stop, errors):
    """tuple(genexpr) whose items release the GIL, as ComfyUI's LoRA weight prefetch does around a copy."""
    def item(i):
        time.sleep(0)
        return i
    while not stop.is_set():
        try:
            tuple(item(i) for i in range(20))
        except SystemError as e:
            errors.append(e)


def test_threshold_snapshot_races_no_tuple_builder(mon, bcnodes, tmp_path):
    """A sampler died of the snapshot: its pass over all objects held a reference to a tuple the
    execution thread was still filling, and the tuple's resize failed (SystemError: bad argument to
    internal function). The snapshot and its census run on a thread of their own while two other
    threads fill tuples from generators (the census runs on ComfyUI's execution thread now, and any
    other thread may be filling a tuple then)."""
    m = make_monitor(mon, tmp_path)
    m.probe.prompt = "p1"
    with m._lock:
        run = m._start_run("p1", {})
    held = [torch.zeros(16, 1024, 257) for _ in range(3)]  # a shape of its own, 16 MiB each
    stop, errors = threading.Event(), []
    builders = [threading.Thread(target=fill_tuples, args=(stop, errors)) for _ in range(2)]
    for t in builders:
        t.start()
    m.exec_thread = builders[0].ident
    sample = {"ram": 900, "ram_limit": 1000, "node": "1", "class_type": "Grow", "line": None}

    def snapshots():  # the sampler's stack record, then the census as the execution thread takes it
        for _ in range(8):
            run.snapshot_done = False
            m._snapshot(run, sample)
            m._census(run, "when node 1 ended")
    monitor = threading.Thread(target=snapshots)
    try:
        monitor.start()
        monitor.join()
    finally:
        stop.set()
        for t in builders:
            t.join()
    assert errors == []
    full = [r for r in records(bcnodes, tmp_path) if r["type"] == "snapshot"][-1]
    assert [g["count"] for g in full["census"]["groups"] if g["shape"] == [16, 1024, 257]] == [3]
    del held


def test_crash_after_restart(mon, bcnodes, tmp_path):
    first = make_monitor(mon, tmp_path, FakeRam(kills=0))
    first.probe.prompt = "p-dead"
    first._tick(live=False)
    first.ram.value = 950
    first._tick(live=False)  # killed here: no end record
    assert first.crash_flag() is None  # its own running run is no crash
    second = make_monitor(mon, tmp_path, FakeRam(kills=1))  # a new process: another session
    assert second.crash_flag() == "p-dead"
    report = second.crash()
    assert report["cause"]["kind"] == "oom_kill" and report["ram_last"] == 950 and report["snapshot"]["ram"] == 950
    assert second.last_run() is None
    recreated = make_monitor(mon, tmp_path, FakeRam(kills=0, container="boot:2"))  # a new container: counter at 0 again
    assert recreated.crash()["cause"]["kind"] == "recreated"


def test_toggle_installs_and_removes_everything(mon, hk, tmp_path, monkeypatch):
    module = fake_execution(produce)
    original = module.execute
    monkeypatch.setattr(mon, "find", lambda: (module, None))
    m = mon.Monitor(str(tmp_path / "pm"), Probe())
    assert m.settings.enabled and not m.enabled  # on by default, but only start() starts it
    assert not (tmp_path / "pm").exists()  # not started: nothing written
    m.set_enabled(True)
    try:
        assert m.enabled and module.execute is m.hook.wrapper and m._thread.is_alive()
        assert m.status()["hook"]["available"] and m.status()["settings"]["enabled"]
    finally:
        m.set_enabled(False)
    assert not m.enabled and module.execute is original and m._thread is None
    assert mon.Monitor(str(tmp_path / "pm"), Probe()).settings.enabled is False  # persisted


def test_no_hook_point_disables_per_node_measurement_with_a_message(mon, tmp_path, monkeypatch):
    monkeypatch.setattr(mon, "find", lambda: (None, "execution.execute is missing or not a coroutine"))
    m = mon.Monitor(str(tmp_path), Probe())
    m.set_enabled(True)
    try:
        with pytest.raises(RuntimeError, match="needs ComfyUI 0.17.0 or newer: execution.execute is missing"):
            m.arm(True)
        assert m.status()["hook"]["available"] is False
    finally:
        m.set_enabled(False)


# -- the sampler thread frees nothing of another thread --------------------------------------------
# The crash on a 3090 (LM generate with CUDA graphs, monitor on): the sampler walked the execution
# thread's frames (frame = frame.f_back) and held one when its function returned. The frame then held
# that function's locals, the sampler's reference was the last one, and the locals' CUDA tensors were
# freed on the sampler thread while the execution thread captured a CUDA graph: the allocator's free
# failed inside the capture and the process aborted. Whatever the sampler thread holds of another
# thread's objects can become the last reference the moment that thread drops its own, so these tests
# give the sampler as many chances as possible: the interpreter switches threads every microsecond
# instead of every 5 ms, and each object records the thread that frees it.


class Freed:
    """Appends the id of the thread that frees it to `threads`."""

    def __init__(self, threads):
        self.threads = threads

    def __del__(self):
        self.threads.append(threading.get_ident())


@contextlib.contextmanager
def preempting():
    """Threads switch every microsecond, so a Python loop on the sampler is interrupted anywhere."""
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        yield
    finally:
        sys.setswitchinterval(old)


def race(work, sample, seconds=1.0):
    """Runs work(stop) as the execution thread and sample(stop, ident of the execution thread) as the
    sampler thread, under preempting(), until `seconds` pass or sample returns True (it saw what it
    looks for); returns the sampler thread's id."""
    stop = threading.Event()
    worker = threading.Thread(target=work, args=(stop,))
    out = {}

    def sampler():
        out["ident"] = threading.get_ident()
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not sample(stop, worker.ident):
            pass
        stop.set()

    with preempting():
        worker.start()
        thread = threading.Thread(target=sampler)
        thread.start()
        thread.join(seconds + 30)
        stop.set()
        worker.join(30)
    return out["ident"]


def test_reading_the_stacks_frees_nothing_of_the_execution_thread(mon, tmp_path):
    """Calls that make an object, go deeper and return, over and over (a model's forward, layer by layer),
    while the sampler reads that thread's stack, every thread's stack, and searches for the execution
    thread. No object of those calls is ever freed on the sampler thread; the stacks are read. With a
    Python audit hook, as filelock installs in every ComfyUI process: reading frame.f_code calls it, and
    a hook is bytecode, during which other threads run (audit hooks cannot be removed: it stays for the
    session, a no-op)."""
    sys.addaudithook(lambda event, args: None)
    freed, seen = [], set()

    def layer(n):
        held = Freed(freed)
        return layer(n - 1) if n else held

    def work(stop):
        while not stop.is_set():
            layer(24)

    m = make_monitor(mon, tmp_path)

    def sample(stop, ident):
        seen.update(entry[-1] for entry in mon.thread_stack(ident))  # (file, line, name); old: (code, line)
        seen.update(len(stack) > 0 for stack in mon.thread_stacks().values())
        m.exec_thread = None
        m._execution_stack()  # no thread runs execution.py here: every thread's stack is searched
        return threading.get_ident() in freed

    sampler = race(work, sample)
    assert sampler not in freed, f"{freed.count(sampler)} object(s) of the execution thread freed on the sampler thread"
    assert {"layer", True} <= seen and len(freed) > 1000


def test_the_threshold_snapshot_frees_no_tensor_on_the_sampler_thread(mon, tmp_path):
    """A node that makes and drops tensors while RAM is over the threshold and the sampler takes the
    snapshot again and again: the census of the live tensors (which holds each tensor while it describes
    it) is not taken on the sampler thread, so no tensor is freed there."""
    freed = []

    def note():  # weakref.finalize calls it on the thread that frees the tensor
        freed.append(threading.get_ident())

    def work(stop):  # the node's last 64 tensors alive, the oldest dropped as each new one comes
        alive = collections.deque()
        while not stop.is_set():
            t = torch.empty(16)
            weakref.finalize(t, note)
            alive.append(t)
            del t
            if len(alive) > 64:
                alive.popleft()

    m = make_monitor(mon, tmp_path)
    m.update_settings({"threshold": 0.5})
    with m._lock:
        run = m._start_run("p1", {})
    sample = {"ram": 900, "ram_limit": 1000, "node": "1", "class_type": "Grow", "line": None}

    def snapshot(stop, ident):
        run.snapshot_done = False
        m._snapshot(run, sample)
        return threading.get_ident() in freed

    sampler = race(work, snapshot, seconds=3.0)
    assert sampler not in freed, f"{freed.count(sampler)} tensor(s) of the execution thread freed on the sampler thread"
    assert len(freed) > 1000


def loaded(model_patcher, freed):
    """Core's ModelPatcher of an Identity, 1 byte of it loaded; the thread that frees it is appended to `freed`."""
    patcher = model_patcher(torch.nn.Identity(), model_loaded_weight_memory=1)
    weakref.finalize(patcher, lambda: freed.append(threading.get_ident()))
    return patcher


def test_a_run_start_on_the_sampler_frees_no_model_of_the_execution_thread(mon, tmp_path, monkeypatch, model_patcher):
    """The start record lists ComfyUI's loaded models; reading them takes a strong reference to each
    patcher (core's LoadedModel holds a weak one). The sampler starts runs (one per tick here) while the
    execution thread loads patchers and drops them: none is freed on the sampler thread."""
    import comfy.model_management as mm

    loaded_models = []  # core's current_loaded_models for the test, holding the test's LoadedModels
    monkeypatch.setattr(mm, "current_loaded_models", loaded_models)
    freed = []

    def work(stop):
        while not stop.is_set():
            patcher = loaded(model_patcher, freed)
            loaded_model = LoadedModel(patcher)
            loaded_models.append(loaded_model)
            del patcher  # the node's output dropped: only the weak reference is left
            loaded_models.remove(loaded_model)

    m = make_monitor(mon, tmp_path)
    n = iter(range(10 ** 9))

    def tick(stop, ident):
        m.probe.prompt = f"p{next(n)}"  # another prompt each tick: the run ends and a new one starts
        m._tick(live=False)
        return threading.get_ident() in freed

    sampler = race(work, tick)
    assert sampler not in freed, f"{freed.count(sampler)} patcher(s) freed on the sampler thread"
    assert len(freed) > 100


def test_turning_the_monitor_off_reads_the_gpu_on_the_sampler_thread_only(mon, bcnodes, tmp_path, monkeypatch):
    """The run's end record reads torch's VRAM peak (cudaMemPoolGetAttribute under cudaMallocAsync). Only
    the sampler thread may make that call during a run: it alone is in the relaxed capture mode. Turning
    the monitor off during a run (a route's thread) ends the run on the sampler thread."""
    gpu = FakeGpu()
    monkeypatch.setattr(mon, "PERIOD", 0.001)
    monkeypatch.setattr(mon, "find", lambda: (None, "no hook in this test"))
    monkeypatch.setattr(mon.memory_sources, "ram_source", lambda: FakeRam())
    monkeypatch.setattr(mon.memory_sources, "gpu_source", lambda: gpu)
    m = mon.Monitor(str(tmp_path), TickingProbe(), platform="linux")
    m.start()
    sampler = m._thread.ident
    try:
        m.probe.prompt = "p1"
        m.probe.sampled()
        assert m.run is not None
    finally:
        m.stop()  # from this thread, as the /enable route's
    end = records(bcnodes, tmp_path)[-1]
    assert end["type"] == "end" and end["status"] == "monitor turned off during the run" and "vram_peak" in end
    assert gpu.readers == {sampler}


def test_the_census_is_taken_by_the_execution_thread_when_the_node_ends(mon, bcnodes, tmp_path, monkeypatch):
    """RAM crosses the threshold during a node of a run that is not armed (the black box only): the
    sampler writes the stack at once; the census of the live tensors comes from the execution thread
    when the node ends, through the hook, with what is alive then. Its time is the snapshot's, not the
    hook's."""
    threads, kept, ram = [], [], FakeRam(100)
    real = mon.census
    monkeypatch.setattr(mon, "census", lambda: threads.append(threading.get_ident()) or real())

    def node(probe):
        kept.append(torch.zeros(16, 1024, 333, dtype=torch.uint8))  # a shape of its own, alive after the node
        ram.value = 900
        probe.sampled()  # the sampler crosses the threshold meanwhile
        assert threads == []

    recs = run_under_the_monitor(mon, bcnodes, tmp_path, monkeypatch, node, ram=ram, armed=False)
    stack, full = [r for r in recs if r["type"] == "snapshot"]
    assert "census" not in stack and stack["node"] == "2" and full["scope"] == "whole process, when node 2 ended"
    assert threads == [threading.get_ident()]  # call_execute runs the node on this thread
    assert [g["count"] for g in full["census"]["groups"] if g["shape"] == [16, 1024, 333]] == [1]
    monitor = recs[-1]["monitor"]
    assert full["seconds"] > 0 and monitor["snapshot_s"] == pytest.approx(full["seconds"], abs=1e-3) and monitor["hook_s"] >= 0
    assert monitor["total_s"] == pytest.approx(monitor["hook_s"] + monitor["sampler_s"] + monitor["snapshot_s"], abs=1e-3)


def test_a_run_the_sampler_started_lists_the_models_at_its_first_node(mon, hk, bcnodes, tmp_path, monkeypatch, model_patcher):
    """The sampler starts a run as soon as the queue runs a prompt and never lists ComfyUI's loaded
    models; the run's first node start lists them on the execution thread, and the report reads them."""
    import comfy.model_management as mm

    patcher = loaded(model_patcher, [])
    monkeypatch.setattr(mm, "current_loaded_models", [LoadedModel(patcher)])
    m = make_monitor(mon, tmp_path)
    module = fake_execution(produce)
    m.hook = hk.Hook(module, m)
    m.hook.install()
    m.probe.prompt = "p1"
    m._tick(live=False)  # the sampler starts the run
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    call_execute(module, "1", caches, executed, el)
    call_execute(module, "2", caches, executed, el)
    with m._lock:
        m._end_run("success")
    recs = records(bcnodes, tmp_path)
    nodes = [r for r in recs if r["type"] == "node"]
    assert recs[0]["models_loaded"] is None
    assert nodes[0]["models_at_start"] == [{"name": "Identity", "bytes": 1}] and "models_at_start" not in nodes[1]
    report = bcnodes["pipelines.process_monitor.blackbox"].run_report(recs)
    assert report["profile"].startswith("repeat run: 1 model(s) were already loaded at the start (Identity)")


# -- switching, the crash check and the monitor's own time -------------------------------------------


def started(mon, tmp_path, monkeypatch, module=None, ram=None, probe=None):
    """A Monitor in tmp_path started for real: its sampler thread ticking every millisecond on `probe` (a
    TickingProbe), `ram` (a FakeRam) its RAM source, no GPU, `module` its hook point (None: no hook point)."""
    monkeypatch.setattr(mon, "PERIOD", 0.001)
    monkeypatch.setattr(mon, "find", lambda: (module, None) if module is not None else (None, "no hook in this test"))
    monkeypatch.setattr(mon.memory_sources, "ram_source", lambda: ram or FakeRam())
    monkeypatch.setattr(mon.memory_sources, "gpu_source", lambda: None)
    m = mon.Monitor(str(tmp_path), probe or TickingProbe(), platform="linux")
    m.start()
    return m


def killed_run(mon, tmp_path, prompt="p-dead"):
    """The run log an earlier process left when it was killed during `prompt`: no end record."""
    earlier = make_monitor(mon, tmp_path)
    earlier.probe.prompt = prompt
    earlier._tick(live=False)
    earlier._tick(live=False)
    return earlier.run.log.path


def test_the_status_reads_no_run_file(mon, tmp_path, monkeypatch):
    """The frontend asks for the status after every prompt, in every open tab: the crash flag is read once, when the
    monitor is made (the runs of an earlier process do not change while this one runs), never from the files again."""
    killed_run(mon, tmp_path)
    m = make_monitor(mon, tmp_path)  # the next process
    opened, real = [], builtins.open
    monkeypatch.setattr(builtins, "open", lambda file, *a, **k: opened.append(str(file)) or real(file, *a, **k))
    crashes = [m.status()["crash"] for _ in range(3)]
    monkeypatch.setattr(builtins, "open", real)
    assert crashes == ["p-dead"] * 3 and [p for p in opened if p.startswith(m.runs_dir)] == []


def test_the_crash_warning_is_logged_once_per_session(mon, tmp_path, monkeypatch, caplog):
    killed_run(mon, tmp_path)
    m = started(mon, tmp_path, monkeypatch)
    m.stop()
    m.start()  # turned off and on again
    m.stop()
    warned = [r for r in caplog.records if "ended without an end record" in r.getMessage()]
    assert len(warned) == 1 and "p-dead" in warned[0].getMessage()


def test_a_damaged_run_log_stops_neither_the_start_nor_the_reports(mon, tmp_path, monkeypatch):
    """The crash check runs at the pack's import (start()): a damaged line in an earlier run's log is skipped and
    counted in the report, never raised on."""
    path = killed_run(mon, tmp_path)
    with open(path, "a", encoding="utf-8") as f:
        f.write('not json\n{"type":"sample","t":1e10,"ram":1}\n')
    finished = os.path.join(os.path.dirname(path), "20000101-000000-000-older.jsonl")
    with open(finished, "w", encoding="utf-8") as f:
        f.write('{"type":"start","session":"x","prompt_id":"older","t":1}\n{"type":"samp\n'
                '{"type":"end","t":2,"status":"success","seconds":1,"monitor":{}}\n')
    m = started(mon, tmp_path, monkeypatch)
    try:
        assert m.crash_flag() == "p-dead" and m.crash()["bad_lines"] == 1
        assert m.last_run()["prompt_id"] == "older" and m.last_run()["bad_lines"] == 1
    finally:
        m.stop()


@pytest.mark.parametrize("off_first", [False, True])
def test_a_dead_sampler_reports_the_monitor_off_and_turning_it_on_starts_a_new_one(mon, tmp_path, monkeypatch, off_first):
    """A sampler that died of an error serves no sample: the monitor is off (the live route then serves none) until
    it is turned on again, with its hook, whether it was turned off first or not."""
    ram, module = FakeRam(), fake_execution(produce)
    m = started(mon, tmp_path, monkeypatch, module=module, ram=ram)
    good = ram.read

    def broken():
        raise OSError("cgroup file gone")
    ram.read = broken
    m._thread.join(5)
    try:
        assert "cgroup file gone" in m.error and not m.enabled and m.status()["enabled"] is False
        assert module.execute is not m.hook.wrapper  # no run starts without the sampler that ends it
        ram.read = good
        if off_first:
            m.set_enabled(False)
        m.set_enabled(True)
        assert m.enabled and m.error is None and module.execute is m.hook.wrapper
    finally:
        m.stop()


def test_a_sampler_that_outlives_stop_is_not_brought_back_by_the_next_start(mon, tmp_path, monkeypatch):
    """stop() waits a while for the sampler; one still inside a slow read stops after it, and a start() meanwhile
    does not bring it back: one sampler runs, never two."""
    monkeypatch.setattr(mon, "STOP_TIMEOUT_S", 0.05, raising=False)
    m = started(mon, tmp_path, monkeypatch)
    inside, gate, tick = threading.Event(), threading.Event(), m.probe.running

    def slow_read():
        inside.set()
        gate.wait(30)
        return tick()
    m.probe.running = slow_read
    assert inside.wait(5)
    old = m._thread
    m.stop()  # gives up waiting: the old sampler is inside its read
    assert old.is_alive()
    m.probe.running = tick
    m.start()
    try:
        gate.set()
        old.join(5)
        assert not old.is_alive() and m._thread.is_alive() and m.enabled
    finally:
        m.stop()


def test_two_starts_at_once_start_one_sampler(mon, tmp_path, monkeypatch):
    """The /enable route runs on a pool thread: two requests at once start the monitor once."""
    entered, go = threading.Event(), threading.Event()

    def slow_ram_source():
        entered.set()
        go.wait(5)
        return FakeRam()

    class Samplers(TickingProbe):
        """Records the threads that tick."""
        def __init__(self):
            super().__init__()
            self.threads = set()

        def running(self):
            self.threads.add(threading.get_ident())
            return super().running()

    monkeypatch.setattr(mon, "PERIOD", 0.001)
    monkeypatch.setattr(mon, "find", lambda: (None, "no hook in this test"))
    monkeypatch.setattr(mon.memory_sources, "ram_source", slow_ram_source)
    monkeypatch.setattr(mon.memory_sources, "gpu_source", lambda: None)
    m = mon.Monitor(str(tmp_path), Samplers(), platform="linux")
    first = threading.Thread(target=m.start)
    first.start()
    assert entered.wait(5)
    second = threading.Thread(target=m.start)
    second.start()
    second.join(0.2)  # inside start() too, or waiting for the first
    go.set()
    first.join(5)
    second.join(5)
    try:
        for _ in range(5):
            m.probe.sampled()
        assert len(m.probe.threads) == 1
    finally:
        m.stop()


def test_a_reading_taken_before_a_node_starts_is_not_that_nodes_peak(mon, hk, bcnodes, tmp_path):
    """The sampler reads RAM during one node, and the next node starts before the sampler folds that reading into the
    node's peak: the next node's peak does not get it."""
    class HeldReading(FakeRam):
        """The next read returns the RAM of the moment it is taken, while `meanwhile` (the next node's start) runs before
        it returns; RAM is back at 100 by then."""
        meanwhile = None

        def read(self):
            if self.meanwhile is None:
                return super().read()
            meanwhile, self.meanwhile = self.meanwhile, None
            held, self.value = self.value, 100
            meanwhile()
            return {"ram": held, "ram_limit": self.limit}

    ram = HeldReading(100)
    m = make_monitor(mon, tmp_path, ram)
    module = fake_execution(produce)
    m.hook = hk.Hook(module, m)
    m.hook.install()
    m.arm(True)
    m.probe.prompt = "p1"
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    call_execute(module, "1", caches, executed, el)
    second = hk.Call(DynamicPrompt(PROMPT), caches, "2", {}, executed, "p1", el)
    tokens = []
    ram.value, ram.meanwhile = 800, lambda: tokens.append(m.node_start(second))  # node 1's RAM; node 2 starts meanwhile
    m._tick(live=False)
    ram.value = 150
    m.node_end(tokens[0], second, (produce("2", caches, executed, el), None, None), 0.01)
    with m._lock:
        m._end_run("success")
    end = [r for r in records(bcnodes, tmp_path) if r["type"] == "node_end"][1]
    assert (end["node"], end["ram_start"], end["ram_peak"]) == ("2", 100, 150)


def test_the_ram_bar_stays_when_page_cache_grows(mon, tmp_path):
    """The bar shows the RAM the kernel cannot take back, as the threshold and Emulate read it: a container's page
    cache growing (model weights read or mapped, active file pages) does not move it."""
    cg = tmp_path / "cgroup"
    cg.mkdir()
    m = make_monitor(mon, tmp_path, mon.memory_sources.CgroupMemory(str(cg), 2, 4 << 30))

    def bar(page_cache):  # anon 1000, kernel 200, shmem 50 (counted in file too), the page cache all active
        (cg / "memory.current").write_text(f"{1250 + page_cache}\n")
        (cg / "memory.stat").write_text(f"anon 1000\nfile {50 + page_cache}\nkernel 200\nshmem 50\n"
                                        f"active_file {page_cache}\ninactive_file 0\n")
        m._tick(live=True)
        return m.probe.pushed[-1]["ram"]

    assert bar(0) == bar(3 << 30) == 1250


def _keep_measurement_taking(mon, monkeypatch, spend):
    """Monitor._keep_measurement made to take `spend()` first: the end work of an armed run, made long."""
    keep = mon.Monitor._keep_measurement
    monkeypatch.setattr(mon.Monitor, "_keep_measurement", lambda self, *a: spend() or keep(self, *a))


def test_the_end_work_of_a_run_the_sampler_ends_is_that_runs_time(mon, hk, bcnodes, tmp_path, monkeypatch):
    """The sampler ends an armed run and keeps its measurement for Emulate: that is the run's sampler time, in its
    end record, not the idle sampler's."""
    def burn():  # 0.2 s of the calling thread's CPU time, as the sampler counts its own
        t0 = time.thread_time()
        while time.thread_time() - t0 < 0.2:
            pass
    _keep_measurement_taking(mon, monkeypatch, burn)
    module = fake_execution(produce)
    m = started(mon, tmp_path, monkeypatch, module=module)
    try:
        m.arm(True)
        m.probe.prompt = "p1"
        caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
        call_execute(module, "1", caches, executed, el)
        m.probe.prompt = None
        m.probe.sampled()  # the sampler ends the run
    finally:
        m.stop()
    end = records(bcnodes, tmp_path)[-1]
    assert end["type"] == "end" and end["monitor"]["sampler_s"] >= 0.2 and m.idle_sampler_s < 0.2


def test_a_run_ended_at_the_next_runs_first_node_is_not_the_next_runs_time(mon, hk, bcnodes, tmp_path, monkeypatch):
    """The next prompt's first node can start before the sampler saw the run before it end: the hook ends that run
    there, and that work is the ended run's hook time, not the next run's."""
    _keep_measurement_taking(mon, monkeypatch, lambda: time.sleep(0.2))
    m = make_monitor(mon, tmp_path)
    module = fake_execution(produce)
    m.hook = hk.Hook(module, m)
    m.hook.install()
    m.arm(True)
    caches, executed, el = types.SimpleNamespace(outputs=Cache()), set(), types.SimpleNamespace(execution_cache={})
    call_execute(module, "1", caches, executed, el, prompt_id="p1")
    call_execute(module, "2", caches, executed, el, prompt_id="p2")  # ends p1 first
    with m._lock:
        m._end_run("success")
    bb = bcnodes["pipelines.process_monitor.blackbox"]
    hook_s = {recs[0]["prompt_id"]: recs[-1]["monitor"]["hook_s"] for recs in map(bb.read_records, bb.run_files(m.runs_dir))}
    assert hook_s["p1"] >= 0.2 and hook_s["p2"] < 0.2


@pytest.mark.parametrize("black_box", [True, False])
def test_performance_is_the_running_prompts_peaks_so_far(mon, tmp_path, monkeypatch, black_box):
    """performance() (Save Image's bc_performance, the bc_performance_metadata contract): None with the monitor off or
    no prompt running; during a run the RAM peak of every reading (each tick, logged or not, and its own), the RAM
    limit, torch's allocated peak and the elapsed time."""
    m = make_monitor(mon, tmp_path)
    m.update_settings({"black_box": black_box})
    m.gpu = gpu = FakeGpu()
    assert m.performance() is None  # off
    monkeypatch.setattr(mon.Monitor, "enabled", property(lambda self: True))
    assert m.performance() is None  # no prompt
    m.probe.prompt = "p1"
    m._tick(live=False)  # starts the run
    m.ram.value = 600
    m._tick(live=False)
    m.ram.value = 200
    gpu.alloc(700)
    gpu.alloc(50)
    out = m.performance()
    assert out == {"elapsed_s": out["elapsed_s"], "ram_peak_bytes": 600, "ram_limit_bytes": 1000,
                   "vram_device_peak_bytes": None, "vram_allocated_peak_bytes": 700, "source": "BCNodes Process Monitor",
                   "nodes": []}  # no node ended: the sampler started the run
    assert 0 <= out["elapsed_s"] < 60


def test_performance_without_a_torch_peak_takes_the_readings_maximum(mon, tmp_path, monkeypatch):
    """A device that keeps no peak (MPS): the allocated peak is the largest reading; the device's use where it is read."""
    m = make_monitor(mon, tmp_path)
    monkeypatch.setattr(mon.Monitor, "enabled", property(lambda self: True))
    readings = iter([{"vram": 300, "vram_device": 900}, {"vram": 100, "vram_device": 400}])
    m.gpu = types.SimpleNamespace(read=lambda: next(readings), peak=lambda: {}, reset_peak=lambda: None)
    m.probe.prompt = "p1"
    out = m.performance()  # the execution thread starts the run the sampler has not seen yet
    assert (out["vram_allocated_peak_bytes"], out["vram_device_peak_bytes"]) == (300, 900)
    out = m.performance()
    assert (out["vram_allocated_peak_bytes"], out["vram_device_peak_bytes"]) == (300, 900)
