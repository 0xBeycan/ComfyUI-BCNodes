"""The Process Monitor's server half (nodes/process_monitor.py) in this process on the real ComfyUI (the comfy_runtime
fixture): the module imported as ComfyUI's loader imports it, the PromptServer there, its routes on a route table of their
own and its user folder a temporary one (no saved setting):
  - the pack's MONITOR is on by default: started at load with its sampler thread and its executor hook; stopped,
    ComfyUI's executor is back; a damaged line in an earlier run's log does not stop the load;
  - POST /bcnodes/monitor/clear on the real prompt queue: refused while a prompt runs (409); an error without ComfyUI's
    prompt worker (500); with a thread standing in for main.py's prompt worker (waiting in the real PromptQueue.get, on
    its free flags ComfyUI's own unload and executor reset), ComfyUI's own free runs on it and the pack's full-clear hook
    has its row in the report.
  - POST /bcnodes/monitor/restart on the real prompt queue: refused (409) while a prompt runs, while one waits and
    while a full clear runs; free, it answers 200 and replaces the process with os.execv(sys.executable,
    sys.orig_argv) (os.execv replaced by a recorder: the test process is never replaced).
What a client sees of the clear and the monitor's routes on the real server: tests/execution/test_process_monitor.py.
The module's import here is the pack_monitor fixture (tests/unit/nodes/conftest.py)."""

import copy
import json
import os
import threading
import time
import types

import pytest

from _prompt import N

PROMPT = {"1": N("EmptyImage", width=64, height=48, batch_size=2, color=0), "2": N("ImageInvert", image=["1", 0]),
          "3": N("PreviewImage", images=["2", 0])}


def test_the_monitor_is_on_by_default_started_at_load_with_its_hook_installed(bcnodes, pack_monitor):
    """No saved setting."""
    module, _ = pack_monitor
    monitor = module.MONITOR
    execution, reason = bcnodes["pipelines.process_monitor.hook"].find()
    assert monitor is not None and monitor.settings.enabled and monitor.enabled and execution is not None \
        and execution.execute is monitor.hook.wrapper, (monitor and monitor.status(), reason)


@pytest.fixture
def damaged_run_log(comfy_folders):
    """The log of a run an earlier process was killed in, with a damaged line, in the user folder the pack's monitor
    reads at its load (request it before pack_monitor)."""
    import folder_paths

    runs = os.path.join(folder_paths.get_user_directory(), "BCNodes", "process_monitor", "runs")
    os.makedirs(runs)
    with open(os.path.join(runs, "20260101-000000-000-killed.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "start", "v": 1, "session": "earlier", "prompt_id": "killed", "t": 1.0}) + "\nnot json\n"
                + json.dumps({"type": "sample", "t": 1.1, "ram": 1}) + "\n")


def test_a_damaged_run_log_does_not_stop_the_packs_load(damaged_run_log, pack_monitor):
    module, _ = pack_monitor
    assert module.MONITOR is not None and module.MONITOR.enabled and module.MONITOR.status()["crash"] == "killed"


def test_stopped_comfyuis_executor_is_back(bcnodes, pack_monitor):
    module, _ = pack_monitor
    monitor = module.MONITOR
    execution, _ = bcnodes["pipelines.process_monitor.hook"].find()
    monitor.stop()
    assert not monitor.enabled and execution is not None and execution.execute is monitor.hook.original


def post_clear(runtime, handlers):
    """POST /bcnodes/monitor/clear through its handler -> (the status, the JSON answer)."""
    from aiohttp.test_utils import make_mocked_request

    response = runtime.loop.run_until_complete(handlers[("POST", "/bcnodes/monitor/clear")](
        make_mocked_request("POST", "/bcnodes/monitor/clear")))
    return response.status, json.loads(response.text)


def test_the_clear_is_refused_while_a_prompt_runs_saying_to_wait(comfy_runtime, pack_monitor, monkeypatch):
    _, handlers = pack_monitor
    monkeypatch.setitem(comfy_runtime.server.prompt_queue.currently_running, 99, (0, "running-prompt", {}, {}, []))
    status, body = post_clear(comfy_runtime, handlers)
    assert status == 409 and "wait until the queue is empty" in body.get("error", ""), (status, body)


def test_the_clear_without_comfyuis_prompt_worker_is_an_error_that_says_so(comfy_runtime, pack_monitor):
    _, handlers = pack_monitor
    status, body = post_clear(comfy_runtime, handlers)
    assert status == 500 and "prompt worker thread was not found" in body.get("error", ""), (status, body)


def prompt_worker(queue, ex, stop, seen, free_waits=None):
    """main.py's prompt worker as far as the full clear meets it: a thread of this name waiting in the real
    PromptQueue.get, and on its free flags ComfyUI's own unload and executor reset (after `free_waits` is set, when
    given: a clear under way meanwhile)."""
    import comfy.model_management

    while not stop.is_set():
        queue.get(timeout=0.05)
        flags = queue.get_flags()
        if flags:
            seen.append(sorted(flags))
            if free_waits is not None:
                free_waits.wait(10)
        if flags.get("unload_models", flags.get("free_memory", False)):
            comfy.model_management.unload_all_models()
        if flags.get("free_memory", False):
            ex.reset()


@pytest.fixture
def cleared(comfy_runtime, pack_monitor):
    """A prompt run on an executor, then the clear with the prompt worker running: (the clear's status and report, the
    flags the worker took, the executor, its caches before the clear)."""
    _, handlers = pack_monitor
    executor, valid = comfy_runtime.run(copy.deepcopy(PROMPT), extra_data={"client_id": "test"})
    assert valid[0] and executor.success
    caches = executor.caches
    stop, seen = threading.Event(), []
    worker = threading.Thread(target=prompt_worker, args=(comfy_runtime.server.prompt_queue, executor, stop, seen), daemon=True)
    worker.start()
    try:
        status, report = post_clear(comfy_runtime, handlers)
    finally:
        stop.set()
        worker.join(5)
    return status, report, seen, executor, caches


def test_comfyuis_own_free_runs_on_its_worker_both_flags_the_executors_caches_replaced(cleared):
    status, _, seen, executor, caches = cleared
    assert status == 200 and seen == [["free_memory", "unload_models"]] and executor.caches is not caches, seen


def test_the_packs_hook_is_in_the_servers_full_clear_hooks_and_the_report_has_its_row(comfy_runtime, cleared):
    _, report, _, _, _ = cleared
    hooks = getattr(comfy_runtime.server, "bc_full_clear_hooks", None) or []
    detail = next((s["detail"] for s in report.get("steps", []) if s["name"] == "pack_models"), None)
    assert [h.__qualname__ for h in hooks] == ["release_pack_models"] and detail is not None \
        and [r["hook"].split()[-1] for r in detail] == ["release_pack_models"] and detail[0]["error"] is None, (hooks, detail)


def test_the_performance_contract_is_on_the_server(pack_monitor, comfy_runtime, monkeypatch, caplog):
    """bc_performance_metadata (nodes/process_monitor.py PERFORMANCE_METADATA): a no-argument callable on the
    PromptServer, None while no prompt runs, None (logged) when the monitor's reading raises."""
    module, _ = pack_monitor
    read = getattr(comfy_runtime.server, module.PERFORMANCE_METADATA)
    assert module.PERFORMANCE_METADATA == "bc_performance_metadata" and read() is None

    def broken():
        raise RuntimeError("no counters")

    monkeypatch.setattr(module.MONITOR, "performance", broken)
    assert read() is None and "performance could not be read" in caplog.text


def post_restart(runtime, handlers):
    """POST /bcnodes/monitor/restart through its handler -> (the status, the JSON answer)."""
    from aiohttp.test_utils import make_mocked_request

    response = runtime.loop.run_until_complete(handlers[("POST", "/bcnodes/monitor/restart")](
        make_mocked_request("POST", "/bcnodes/monitor/restart")))
    return response.status, json.loads(response.text)


@pytest.fixture
def execs(monkeypatch):
    """os.execv replaced by a recorder: the (path, args) of each call, in order, and `called`, set at the first;
    sys.orig_argv a command line of the test's own; no comfy-cli session."""
    import sys

    calls, called = [], threading.Event()

    def execv(path, args):
        calls.append((path, list(args)))
        called.set()

    monkeypatch.setattr(os, "execv", execv)
    monkeypatch.setattr(sys, "orig_argv", ["python3", "-s", "main.py", "--listen", "0.0.0.0", "--port", "8188"])
    monkeypatch.delenv("__COMFY_CLI_SESSION__", raising=False)
    return types.SimpleNamespace(calls=calls, called=called)


def test_the_restart_is_refused_while_a_prompt_runs(comfy_runtime, pack_monitor, monkeypatch, execs):
    _, handlers = pack_monitor
    monkeypatch.setitem(comfy_runtime.server.prompt_queue.currently_running, 99, (0, "running-prompt", {}, {}, []))
    status, body = post_restart(comfy_runtime, handlers)
    assert status == 409 and "then restart again" in body.get("error", "") and not execs.called.wait(0.5), (status, body)


def test_the_restart_is_refused_while_a_prompt_waits(comfy_runtime, pack_monitor, monkeypatch, execs):
    _, handlers = pack_monitor
    monkeypatch.setattr(comfy_runtime.server.prompt_queue, "queue", [(0, "waiting-prompt", {}, {}, [])])
    status, body = post_restart(comfy_runtime, handlers)
    assert status == 409 and "1 queued" in body.get("error", "") and not execs.called.wait(0.5), (status, body)


def test_the_restart_is_refused_while_a_full_clear_runs(comfy_runtime, pack_monitor, execs):
    """The clear waits for ComfyUI's free on the prompt worker, which is held back until the restart was asked."""
    _, handlers = pack_monitor
    queue = comfy_runtime.server.prompt_queue
    stop, seen, free_waits = threading.Event(), [], threading.Event()
    worker = threading.Thread(target=prompt_worker, args=(queue, types.SimpleNamespace(reset=lambda: None), stop, seen, free_waits), daemon=True)
    worker.start()
    clear = {}
    clearing = threading.Thread(target=lambda: clear.update(answer=post_clear_in_its_loop(handlers)), daemon=True)
    try:
        clearing.start()
        deadline = time.monotonic() + 60  # the clear has asked for ComfyUI's free (slow on a loaded machine)
        while not seen and clearing.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        status, body = post_restart(comfy_runtime, handlers)
    finally:
        free_waits.set()
        clearing.join(10)
        stop.set()
        worker.join(5)
    assert seen and status == 409 and "full clear is already running" in body.get("error", "") \
        and not execs.called.wait(0.5) and clear.get("answer", (None,))[0] == 200, (seen, status, body, clear)


def post_clear_in_its_loop(handlers):
    """POST /bcnodes/monitor/clear on an event loop of this thread's own -> (the status, the JSON answer)."""
    import asyncio

    from aiohttp.test_utils import make_mocked_request

    loop = asyncio.new_event_loop()
    try:
        response = loop.run_until_complete(handlers[("POST", "/bcnodes/monitor/clear")](
            make_mocked_request("POST", "/bcnodes/monitor/clear")))
    finally:
        loop.close()
    return response.status, json.loads(response.text)


def test_the_restart_when_free_answers_then_execs_the_command_line_it_was_started_with(comfy_runtime, pack_monitor,
                                                                                       execs):
    import sys

    _, handlers = pack_monitor
    status, body = post_restart(comfy_runtime, handlers)
    assert status == 200 and body == {"restarting": True} and execs.called.wait(5), (status, body)
    assert execs.calls == [(sys.executable, ["python3", "-s", "main.py", "--listen", "0.0.0.0", "--port", "8188"])]
