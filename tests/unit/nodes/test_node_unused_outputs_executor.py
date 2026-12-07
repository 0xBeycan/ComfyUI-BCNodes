"""Unused heavy outputs (nodes/common.py) through ComfyUI's executor, in this process (the comfy_runtime fixture): what
the executor's cache holds for Image Resize's IMAGE (heavy; width linked to an output node) as the link state changes
from prompt to prompt, under each cache kind. The pack's LinkStamp is on the real PromptServer's on_prompt handlers,
and each prompt goes through them as POST /prompt runs it."""

import copy

import pytest

STAMP = "bc_linked_heavy"
FULL, EMPTY = (4, 24, 32, 3), (0, 24, 32, 3)


def N(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


UNUSED_A = {"1": N("EmptyImage", width=64, height=48, batch_size=4, color=0),
            "2": N("BC_ImageResize", image=["1", 0], width=32, height=24, upscale_method="bilinear",
                   keep_proportion="stretch", pad_color="0, 0, 0", crop_position="center", divisible_by=2),
            "3": N("BC_MathExpression", expression="a", a=["2", 1])}
# + IMAGE's frame count shown
UNUSED_AB = {**UNUSED_A, "4": N("GetImageSize", image=["2", 0]), "5": N("PreviewAny", source=["4", 2])}


@pytest.fixture
def link_stamp(bcnodes, comfy_runtime):
    """The pack's LinkStamp on the server's on_prompt handlers for the test, as the root __init__ adds it."""
    import nodes

    stamp = bcnodes["nodes.common"].LinkStamp(nodes.NODE_CLASS_MAPPINGS, comfy_runtime.server)
    comfy_runtime.server.add_on_prompt_handler(stamp)
    yield stamp
    comfy_runtime.server.on_prompt_handlers.remove(stamp)


def submit(runtime, executor, prompt, via_server=True, edit_after=None):
    """-> (the stamp, runs of node 2, the frame count node 5 shows or None, IMAGE's shape in the cache or
    "evicted"). `via_server`: through the server's on_prompt handlers first, as POST /prompt runs it; `edit_after`
    changes the prompt after them."""
    run = copy.deepcopy(prompt)
    if via_server:
        run = runtime.server.trigger_on_prompt({"prompt": run, "client_id": "test"})["prompt"]
    if edit_after:
        edit_after(run)
    executor, valid = runtime.run(run, executor, {"client_id": "test"})
    assert valid[0], valid[1]
    assert executor.success, [m for m in executor.status_messages if m[0] == "execution_error"]
    entry = executor.caches.outputs.get_local("2")
    shown = executor.history_result["outputs"].get("5", {}).get("text")
    return (run["2"]["inputs"].get(STAMP), executor.server.executed().count("2"), int(shown[0]) if shown else None,
            "evicted" if entry is None else tuple(entry.outputs[0][0].shape))


@pytest.mark.parametrize("kind", ["CLASSIC", "LRU", "RAM_PRESSURE"])
def test_an_unlinked_output_is_cached_empty_and_a_new_link_runs_the_node_again(comfy_runtime, link_stamp, kind):
    import comfy.model_management as mm

    executor = comfy_runtime.executor(kind, lru=10 if kind == "LRU" else 0,
                                      ram_inactive=min(128.0, mm.total_ram / 1024.0) if kind == "RAM_PRESSURE" else 0.0)
    # IMAGE unlinked: runs, empty in the cache
    assert submit(comfy_runtime, executor, UNUSED_A) == ("", 1, None, EMPTY)
    # IMAGE linked later: runs again, the consumer gets 4 frames
    assert submit(comfy_runtime, executor, UNUSED_AB) == ("IMAGE", 1, 4, FULL)
    # the same again: a cache hit
    assert submit(comfy_runtime, executor, UNUSED_AB) == ("IMAGE", 0, 4, FULL)
    # unlinked again: empty (run again, or the first prompt's entry in LRU)
    stamp, runs, shown, image = submit(comfy_runtime, executor, UNUSED_A)
    assert (image, runs) == (EMPTY, 0 if kind == "LRU" else 1)
    # the same again: nothing runs
    stamp, runs, shown, image = submit(comfy_runtime, executor, UNUSED_A)
    assert (runs, image) == (0, EMPTY)


def test_no_stamp_returns_image_full(comfy_runtime):
    assert submit(comfy_runtime, None, UNUSED_A, via_server=False) == (None, 1, None, FULL)


def test_a_stale_stamp_is_overwritten(comfy_runtime, link_stamp):
    stale = copy.deepcopy(UNUSED_A)
    stale["2"]["inputs"][STAMP] = "IMAGE"
    assert submit(comfy_runtime, None, stale) == ("", 1, None, EMPTY)


def test_a_link_the_stamp_missed_returns_image_full_with_a_warning(comfy_runtime, link_stamp, log_lines):
    def link_after(prompt):
        prompt.update({"4": N("GetImageSize", image=["2", 0]), "5": N("PreviewAny", source=["4", 2])})

    with log_lines() as lines:
        out = submit(comfy_runtime, None, UNUSED_A, edit_after=link_after)
    assert out == ("", 1, 4, FULL)
    assert any("the prompt links IMAGE, which its link stamp does not list" in line for line in lines), lines


def another_pack(json_data):
    """An on_prompt handler of another pack (this module, as the pack names it)."""
    return json_data


class BCVideoNodesStamp:
    """ComfyUI-BCVideoNodes' stamping handler, marked as it is there."""
    bc_link_stamp = True

    def __call__(self, json_data):
        return json_data


@pytest.fixture
def startup(bcnodes, comfy_runtime, monkeypatch):
    """The link stamp registered as the root __init__ registers it (register_link_stamp: the handler, and stamps_last on
    the server's startup), on a fresh on_prompt handler list and a fresh aiohttp app (the session's server keeps its
    own), then another pack's handler added after it; -> (the stamp, an async function that starts the server as
    ComfyUI's main.py does: aiohttp's AppRunner.setup runs the app's on_startup, no socket)."""
    import nodes
    from aiohttp import web

    server = comfy_runtime.server
    monkeypatch.setattr(server, "on_prompt_handlers", [])
    monkeypatch.setattr(server, "app", web.Application())
    stamp = bcnodes["nodes.common"].register_link_stamp(nodes.NODE_CLASS_MAPPINGS)
    server.add_on_prompt_handler(another_pack)
    runner = web.AppRunner(server.app)
    yield stamp, runner.setup
    comfy_runtime.loop.run_until_complete(runner.cleanup())


def test_at_startup_the_link_stamp_moves_after_a_handler_registered_after_it_and_the_saving_stays_on(comfy_runtime,
                                                                                                     startup,
                                                                                                     log_lines):
    stamp, start = startup
    comfy_runtime.loop.run_until_complete(start())
    assert comfy_runtime.server.on_prompt_handlers == [another_pack, stamp]
    # ... and the saving stays on, no warning
    with log_lines() as lines:
        out = submit(comfy_runtime, None, UNUSED_A)
    assert out == ("", 1, None, EMPTY) and not any("RAM saving" in line for line in lines), lines


def test_a_handler_appended_after_startup_turns_the_saving_off_for_its_prompts_with_a_console_line(comfy_runtime,
                                                                                                   startup, log_lines):
    # a handler appended after startup still runs after ours: the fallback
    stamp, start = startup
    comfy_runtime.loop.run_until_complete(start())
    comfy_runtime.server.add_on_prompt_handler(another_pack)
    with log_lines() as lines:
        out = submit(comfy_runtime, None, UNUSED_A)
    assert out == (None, 1, None, FULL)
    message = ("RAM saving of unused outputs is off for this run: test_node_unused_outputs_executor changes the prompt "
               "after it.")
    assert any(message in line for line in lines), lines


def test_a_stamping_handler_after_ours_keeps_the_saving_on(comfy_runtime, link_stamp):
    # ComfyUI-BCVideoNodes' stamp, after ours
    comfy_runtime.server.add_on_prompt_handler(BCVideoNodesStamp())
    try:
        out = submit(comfy_runtime, None, UNUSED_A)
    finally:
        comfy_runtime.server.on_prompt_handlers.pop()
    assert out == ("", 1, None, EMPTY)
