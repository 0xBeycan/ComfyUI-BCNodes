"""The Process Monitor (nodes/process_monitor.py) on the real server, as a client calls it: POST /bcnodes/monitor/clear
with ComfyUI's own prompt worker, its report (the baseline read at the server's startup, before, after, each step and
what remains), the status route carrying the same baseline, the prompt queued again afterwards running from scratch;
with the monitor turned off over its route, arming is refused and the live route has no sample. The clear's refusals and
ComfyUI's free on the worker, read inside: tests/unit/nodes/test_node_process_monitor_runtime.py."""

import pytest

from _prompt import N

# inputs no other test uses: the server's cache lives for the session
PROMPT = {"1": N("EmptyImage", width=64, height=48, batch_size=2, color=0x2B1D0E), "2": N("ImageInvert", image=["1", 0]),
          "3": N("PreviewImage", images=["2", 0])}


@pytest.fixture(scope="module")
def cleared(comfy_server, post):
    """The prompt run, the clear, the status route, the prompt run again: (the first run, the clear's status and
    report, the status route's answer, the second run)."""
    first = comfy_server.run(PROMPT)
    status, report = post("/bcnodes/monitor/clear", {})
    return first, status, report, comfy_server.get("/bcnodes/monitor/status"), comfy_server.run(PROMPT)


def test_the_clear_reports_the_baseline_before_after_each_step_and_what_remains(cleared):
    _, status, report, _, _ = cleared
    steps = [s["name"] for s in report.get("steps", [])]
    assert status == 200 and set(report) == {"baseline", "before", "after", "steps", "remaining"} \
        and steps == ["comfyui_free", "pack_models", "garbage", "torch_caches", "malloc_trim"] \
        and all("ram" in s["freed"] and s["found"] for s in report["steps"]), (status, report)


def test_the_baseline_was_read_at_the_servers_startup(cleared):
    report = cleared[2]
    assert (report.get("baseline") or {}).get("ram") is not None, report.get("baseline")


def test_the_next_prompt_runs_normally_every_node_again(cleared):
    """Nothing cached."""
    first, _, _, _, again = cleared
    assert first.error is None and again.error is None and sorted(first.executed) == sorted(again.executed) == ["1", "2", "3"] \
        and again.cached == [], (first.executed, again.executed, again.cached)


def test_the_status_route_carries_the_baseline(cleared):
    _, _, report, status, _ = cleared
    assert status.get("baseline") == report.get("baseline"), (status.get("baseline"), report.get("baseline"))


@pytest.fixture
def monitor_off(comfy_server, post):
    """The monitor turned off over its route for the test, on again after."""
    status, body = post("/bcnodes/monitor/enable", {"enabled": False})
    assert status == 200 and body.get("enabled") is False, body
    yield
    post("/bcnodes/monitor/enable", {"enabled": True})


def test_arming_is_refused_while_the_monitor_is_off_saying_to_turn_it_on(comfy_server, post, monitor_off):
    status, body = post("/bcnodes/monitor/arm", {"armed": True})
    assert status == 409 and "The monitor is off" in body.get("error", "") \
        and comfy_server.get("/bcnodes/monitor/status").get("armed") is False, (status, body)


def test_the_live_route_has_no_sample_while_the_monitor_is_off(comfy_server, monitor_off):
    body = comfy_server.get("/bcnodes/monitor/live")
    assert body == {"enabled": False, "sample": None}, body
