"""The Process Monitor's server half (nodes/process_monitor.py) in this process on the real ComfyUI (the comfy_runtime
fixture): the module imported as ComfyUI's loader imports it, the PromptServer there, its routes on a route table of their
own and its user folder a temporary one (no saved setting):
  - the pack's MONITOR is on by default: started at load with its sampler thread and its executor hook; stopped,
    ComfyUI's executor is back;
  - POST /bcnodes/monitor/clear on the real prompt queue: refused while a prompt runs (409); an error without ComfyUI's
    prompt worker (500); with a thread standing in for main.py's prompt worker (waiting in the real PromptQueue.get, on
    its free flags ComfyUI's own unload and executor reset), ComfyUI's own free runs on it and the pack's full-clear hook
    has its row in the report.
What a client sees of the clear and the monitor's routes on the real server: tests/execution/test_process_monitor.py."""

import copy
import importlib
import json
import sys
import threading

import pytest

import _harness
from _prompt import N

PROMPT = {"1": N("EmptyImage", width=64, height=48, batch_size=2, color=0), "2": N("ImageInvert", image=["1", 0]),
          "3": N("PreviewImage", images=["2", 0])}


@pytest.fixture
def pack_monitor(bcnodes, comfy_runtime, comfy_folders, monkeypatch):
    """nodes/process_monitor.py imported anew with the server here, as the pack's load imports it: on a route table, an
    app and a full-clear hook list of its own, in a user folder with no saved setting. -> (the module, its routes by
    (method, path)); its monitor stopped and the module dropped after the test."""
    from aiohttp import web

    server = comfy_runtime.server
    name = f"{_harness.PKG_NAME}.nodes.process_monitor"
    parent = sys.modules[f"{_harness.PKG_NAME}.nodes"]
    routes = web.RouteTableDef()
    monkeypatch.setattr(server, "routes", routes)
    monkeypatch.setattr(server, "app", web.Application())
    monkeypatch.setattr(server, "bc_full_clear_hooks", None, raising=False)  # the pack creates the list
    # an import of the module before (without a server) holds its MONITOR None: this test imports it again
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delattr(parent, "process_monitor", raising=False)
    module = importlib.import_module(name)
    try:
        yield module, {(route.method, route.path): route.handler for route in routes}
    finally:
        if module.MONITOR is not None:
            module.MONITOR.stop()
        sys.modules.pop(name, None)
        parent.__dict__.pop("process_monitor", None)


def test_the_monitor_is_on_by_default_started_at_load_with_its_hook_installed(bcnodes, pack_monitor):
    """No saved setting."""
    module, _ = pack_monitor
    monitor = module.MONITOR
    execution, reason = bcnodes["pipelines.process_monitor.hook"].find()
    assert monitor is not None and monitor.settings.enabled and monitor.enabled and execution is not None \
        and execution.execute is monitor.hook.wrapper, (monitor and monitor.status(), reason)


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


def prompt_worker(queue, ex, stop, seen):
    """main.py's prompt worker as far as the full clear meets it: a thread of this name waiting in the real
    PromptQueue.get, and on its free flags ComfyUI's own unload and executor reset."""
    import comfy.model_management

    while not stop.is_set():
        queue.get(timeout=0.05)
        flags = queue.get_flags()
        if flags:
            seen.append(sorted(flags))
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
