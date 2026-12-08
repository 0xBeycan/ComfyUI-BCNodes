"""The Process Monitor's ServerProbe (nodes/process_monitor.py) on the real PromptServer (comfy_runtime's) with a
prompt queue of its own for the test, ComfyUI's PromptQueue (execution.py: an RLock, a Condition on it, flags), and a
prompt worker thread shaped like main.py's: ComfyUI's free asked for and waited for, and the queue held; the live
push, sent only to a connected browser."""

import threading
import time
import types

import pytest


def prompt_worker(queue, stop, between, reached, freed, taken):
    """main.py's loop: q.get, then its flags; the first round stops between get_flags() and q.get(),
    where main.py runs gc.collect and empty_cache after a prompt."""
    first = True
    while not stop.is_set():
        flags = queue.get_flags()
        if flags:
            freed.append(sorted(flags))
        if first:
            reached.set()
            between.wait(5)
            first = False
        queue_item = queue.get(timeout=30)
        if queue_item is not None:
            item, item_id = queue_item
            taken.append(item)


@pytest.fixture
def worker(process_monitor, comfy_runtime, monkeypatch):
    import execution

    queue = execution.PromptQueue(comfy_runtime.server)
    monkeypatch.setattr(comfy_runtime.server, "prompt_queue", queue)
    stop, between, reached = threading.Event(), threading.Event(), threading.Event()
    freed, taken = [], []
    thread = threading.Thread(target=prompt_worker, args=(queue, stop, between, reached, freed, taken), daemon=True)
    thread.start()
    probe = process_monitor.ServerProbe(comfy_runtime.server)
    yield types.SimpleNamespace(queue=queue, probe=probe, between=between, reached=reached, freed=freed, taken=taken)
    stop.set()
    between.set()
    queue.set_flag("stop", True)  # wakes q.get
    thread.join(5)


def wait_for(cond, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not cond():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def test_the_free_happens_when_the_wake_up_came_between_get_flags_and_q_get(worker):
    """set_flag's notify finds no waiter while the worker is between get_flags() and q.get(); the probe
    wakes it again while the flags wait, so the free runs at once, not after q.get's timeout."""
    assert worker.reached.wait(5)
    worker.probe.request_free()  # its notify is lost: nobody waits on the condition yet
    worker.between.set()  # the worker goes to sleep in q.get(timeout=30) with the flags set
    assert wait_for(worker.probe.free_done)
    assert worker.freed == [["free_memory", "unload_models"]]


def test_no_prompt_starts_while_the_queue_is_held(worker):
    worker.between.set()
    assert wait_for(worker.probe.free_done)  # no flags wait: the worker waits in q.get
    with worker.probe.hold():
        assert worker.probe.busy() is None  # re-entrant: the queue is read under the hold
        putter = threading.Thread(target=worker.queue.put, args=((0, "prompt"),), daemon=True)
        putter.start()  # a POST /prompt waits for the lock
        time.sleep(0.3)
        assert putter.is_alive() and worker.taken == []
    putter.join(5)
    assert wait_for(lambda: worker.taken == [(0, "prompt")])


def test_the_live_push_goes_out_only_to_a_connected_browser(process_monitor, comfy_runtime, monkeypatch):
    """The sampler pushes the live sample once a second, idle too, and the hook each node's time: with no browser on
    ComfyUI's websocket, nothing is sent."""
    sent = []
    monkeypatch.setattr(comfy_runtime.server, "send_sync", lambda event, data, sid=None: sent.append((event, data)))
    monkeypatch.setattr(comfy_runtime.server, "sockets", {})
    probe = process_monitor.ServerProbe(comfy_runtime.server)
    probe.push({"ram": 1})
    probe.push_times({"prompt_id": "p1", "nodes": []})
    comfy_runtime.server.sockets["a-browser"] = object()
    probe.push({"ram": 2})
    probe.push_times({"prompt_id": "p2", "nodes": []})
    assert sent == [("bcnodes.monitor", {"ram": 2}), ("bcnodes.monitor.times", {"prompt_id": "p2", "nodes": []})]
