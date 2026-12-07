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


def submit(runtime, executor, prompt):
    """-> (the stamp, runs of node 2, the frame count node 5 shows or None, IMAGE's shape in the cache or
    "evicted")."""
    run = runtime.server.trigger_on_prompt({"prompt": copy.deepcopy(prompt), "client_id": "test"})["prompt"]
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
