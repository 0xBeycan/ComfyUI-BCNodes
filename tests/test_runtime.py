"""Backend nodes through ComfyUI's real prompt validation and executor, headless.

Needs a ComfyUI checkout whose requirements are installed in the current
Python. It is found through $COMFYUI_DIR or ../ComfyUI next to this pack.
No server is started and no browser is needed; only core CPU nodes are used.

    COMFYUI_DIR=/path/to/ComfyUI python tests/test_runtime.py [section ...]

Without a name every section runs; with names, those sections only, in SECTIONS' order (at the end of
this file), after the same setup. An unknown name stops before the setup with the list of sections.
"""

import asyncio
import copy
import gc
import json
import logging
import math
import os
import sys
import tempfile
import types
import unittest.mock
import uuid
from typing import TypedDict

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.environ.get("COMFYUI_DIR") or os.path.join(os.path.dirname(PACK), "ComfyUI")

if not os.path.isfile(os.path.join(COMFY, "execution.py")):
    print(f"SKIP: ComfyUI not found at {COMFY} (set COMFYUI_DIR)")
    sys.exit(0)

SELECTED = sys.argv[1:]  # the sections asked for, read before ComfyUI's arguments replace them
sys.argv = ["comfy", "--cpu", "--disable-metadata"]
os.chdir(COMFY)
sys.path.insert(0, COMFY)

import comfy.options

comfy.options.enable_args_parsing()  # as main.py does: without it ComfyUI ignores sys.argv and --cpu never applies

import execution
import nodes

# ComfyUI's registry of node classes, read and written here as it is at run time: core's classes and every custom
# node's, which load_custom_node adds (the pack's, and this file's test nodes). ty types nodes.NODE_CLASS_MAPPINGS from
# its literal in nodes.py, core's own classes only. The same dict, never rebound by core.
NODE_CLASS_MAPPINGS: dict[str, type] = nodes.NODE_CLASS_MAPPINGS  # ty: ignore[invalid-assignment]  # ty sees core's literal only, not the classes added at load


class Server:
    client_id = None
    last_node_id = None
    sockets_metadata = {}

    def __init__(self):
        self.events = []

    def send_sync(self, event, data, sid=None):
        self.events.append((event, data))

    def queue_updated(self):
        pass


results = {"pass": 0, "fail": 0}


def check(name, cond, detail=""):
    results["pass" if cond else "fail"] += 1
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail and not cond else ""))


def N(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


async def setup():
    import server
    from app.assets.manager import default_asset_manager

    server.PromptServer(asyncio.get_event_loop(), default_asset_manager())
    # Output nodes write files, and the Process Monitor (on by default) its settings and run logs;
    # keep them out of the checkout's output/, temp/ and user/.
    import folder_paths
    scratch = tempfile.mkdtemp(prefix="bcnodes_runtime_")
    folder_paths.set_output_directory(os.path.join(scratch, "output"))
    folder_paths.set_temp_directory(os.path.join(scratch, "temp"))
    folder_paths.set_user_directory(os.path.join(scratch, "user"))
    await nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)
    assert await nodes.load_custom_node(PACK), "pack failed to load"
    print("loaded:", ", ".join(sorted(k for k in NODE_CLASS_MAPPINGS if k.startswith("BC_"))))


def executed_nodes(server):
    """Node ids the executor announced as "executing" (it does so when extra_data has a client_id)."""
    return sorted(data["node"] for event, data in server.events if event == "executing" and data.get("node") is not None)


async def run(prompt, label, extra_data=None, server=None):
    """-> (outputs by node id or None, validation tuple). Pass `server` to read its events after."""
    # The earlier prompts' unreachable models go first. ComfyUI's free_memory (comfy/model_management.py)
    # indexes current_loaded_models while each entry's weakref finalizer (cleanup_models) can shrink that
    # list: a garbage collection inside it that finalizes a model an earlier prompt left in a reference
    # cycle raises IndexError (seen on CUDA in Qwen Image Shift's dynamic runs). Nothing reachable is touched.
    gc.collect()
    prompt_id = str(uuid.uuid4())
    valid = await execution.validate_prompt(prompt_id, prompt, None)
    if not valid[0]:
        return None, valid
    ex = execution.PromptExecutor(server or Server(), cache_type=execution.CacheType.CLASSIC, cache_args={"lru": 0, "ram": 0, "ram_inactive": 0})
    await ex.execute_async(prompt, prompt_id, extra_data or {}, valid[2])
    if not ex.success:
        errors = [m for m in ex.status_messages if m[0] == "execution_error"]
        print(f"  [{label}] execution failed: {json.dumps(errors, default=str)[:600]}")
        return None, valid
    return ex.history_result["outputs"], valid


async def run_twice(prompt, label, extra_data=None):
    """The same prompt queued twice on one executor, a fresh copy each time as
    the server sends it (IS_CHANGED is memoized on the node dict).
    -> (outputs of run 1 or None, node ids executed on run 2 or None)"""
    gc.collect()  # as run(): the earlier prompts' unreachable models go first
    server = Server()
    # With a client id the executor announces every node it runs as "executing".
    extra_data = {**(extra_data or {}), "client_id": "test"}
    ex = execution.PromptExecutor(server, cache_type=execution.CacheType.CLASSIC, cache_args={"lru": 0, "ram": 0, "ram_inactive": 0})
    outputs = None
    for i in range(2):
        prompt_id = str(uuid.uuid4())
        valid = await execution.validate_prompt(prompt_id, prompt, None)
        if not valid[0]:
            print(f"  [{label}] validation failed: {valid[1]}")
            return None, None
        server.events.clear()
        await ex.execute_async(copy.deepcopy(prompt), prompt_id, copy.deepcopy(extra_data), valid[2])
        if not ex.success:
            errors = [m for m in ex.status_messages if m[0] == "execution_error"]
            print(f"  [{label}] run {i + 1} failed: {json.dumps(errors, default=str)[:600]}")
            return None, None
        executed = executed_nodes(server)
        if i == 0:
            outputs = ex.history_result["outputs"]
            if not executed:
                print(f"  [{label}] run 1 executed nothing; the executor is not reporting")
                return None, None
    return outputs, executed


# --- unused heavy outputs return empty (nodes/common.py) ---------------------------------------------
# The pack's on_prompt handler is on the server (the root __init__ registered it when the pack
# loaded); a prompt goes the way POST /prompt runs it: the handlers, validate_prompt, execute. The
# node is Image Resize: IMAGE heavy, width linked to an output node.

UNUSED_A = {"1": N("EmptyImage", width=64, height=48, batch_size=4, color=0),
            "2": N("BC_ImageResize", image=["1", 0], width=32, height=24, upscale_method="bilinear", keep_proportion="stretch",
                   pad_color="0, 0, 0", crop_position="center", divisible_by=2),
            "3": N("BC_MathExpression", expression="a", a=["2", 1])}
# + IMAGE's frame count shown
UNUSED_AB = {**UNUSED_A, "4": N("GetImageSize", image=["2", 0]), "5": N("PreviewAny", source=["4", 2])}
UNUSED_FULL, UNUSED_EMPTY = (4, 24, 32, 3), (0, 24, 32, 3)


def another_pack(json_data):
    """An on_prompt handler of another pack."""
    return json_data


class BCVideoNodesStamp:
    """ComfyUI-BCVideoNodes' stamping handler, marked as it is there."""
    bc_link_stamp = True

    def __call__(self, json_data):
        return json_data


class Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def logged(fn):
    """fn()'s result and the console lines it logged, INFO and up."""
    lines, root_logger = Lines(), logging.getLogger()
    level = root_logger.level
    root_logger.addHandler(lines)
    root_logger.setLevel(logging.INFO)
    try:
        return fn(), lines.lines
    finally:
        root_logger.removeHandler(lines)
        root_logger.setLevel(level)


async def unused_submit(ex, prompt, via_server=True, edit_after=None):
    """-> (the stamp, runs of node 2, the frame count node 5 shows or None, IMAGE's shape in the
    cache or "evicted")."""
    import server

    run = copy.deepcopy(prompt)
    if via_server:
        run = server.PromptServer.instance.trigger_on_prompt({"prompt": run, "client_id": "test"})["prompt"]
    if edit_after:
        edit_after(run)
    prompt_id = str(uuid.uuid4())
    valid = await execution.validate_prompt(prompt_id, run, None)
    assert valid[0], valid[1]
    ex.server.events.clear()
    await ex.execute_async(run, prompt_id, {"client_id": "test"}, valid[2])
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    entry = ex.caches.outputs.get_local("2")
    shown = ex.history_result["outputs"].get("5", {}).get("text")
    return (run["2"]["inputs"].get(pack_common().STAMP), executed_nodes(ex.server).count("2"),
            int(shown[0]) if shown else None, "evicted" if entry is None else tuple(entry.outputs[0][0].shape))


def pack_common():
    """The pack's nodes/common.py, as ComfyUI loaded it."""
    import importlib

    return importlib.import_module(NODE_CLASS_MAPPINGS["BC_ImageResize"].__module__.rsplit(".", 1)[0] + ".common")


def unused_executor(kind):
    args = {"lru": 10 if kind == "LRU" else 0, "ram": 0, "ram_inactive": 0}
    if kind == "RAM_PRESSURE":
        import comfy.model_management as mm

        args["ram_inactive"] = min(128.0, mm.total_ram / 1024.0)
    return execution.PromptExecutor(Server(), cache_type=getattr(execution.CacheType, kind), cache_args=args)


async def unused_outputs():
    import server

    instance = server.PromptServer.instance
    check("unused outputs: the root __init__ registered the link stamp",
          [type(h).__name__ for h in instance.on_prompt_handlers] == ["LinkStamp"], f"{instance.on_prompt_handlers}")
    for kind in ("CLASSIC", "LRU", "RAM_PRESSURE"):
        ex = unused_executor(kind)
        p1 = await unused_submit(ex, UNUSED_A)
        p2 = await unused_submit(ex, UNUSED_AB)
        p3 = await unused_submit(ex, UNUSED_AB)
        p4 = await unused_submit(ex, UNUSED_A)
        p5 = await unused_submit(ex, UNUSED_A)
        check(f"unused outputs {kind} P1: IMAGE unlinked -> runs, empty in the cache", p1 == ("", 1, None, UNUSED_EMPTY), f"{p1}")
        check(f"unused outputs {kind} P2: IMAGE linked later -> runs again, the consumer gets 4 frames",
              p2 == ("IMAGE", 1, 4, UNUSED_FULL), f"{p2}")
        check(f"unused outputs {kind} P3: the same again -> a cache hit", p3 == ("IMAGE", 0, 4, UNUSED_FULL), f"{p3}")
        check(f"unused outputs {kind} P4: unlinked again -> empty (run again, or the P1 entry in LRU)",
              p4[3] == UNUSED_EMPTY and p4[1] == (0 if kind == "LRU" else 1), f"{p4}")
        check(f"unused outputs {kind} P5: the same again -> nothing runs", p5[1] == 0 and p5[3] == UNUSED_EMPTY, f"{p5}")

    out = await unused_submit(unused_executor("CLASSIC"), UNUSED_A, via_server=False)
    check("unused outputs: no stamp -> IMAGE full", out == (None, 1, None, UNUSED_FULL), f"{out}")
    stale = copy.deepcopy(UNUSED_A)
    stale["2"]["inputs"][pack_common().STAMP] = "IMAGE"
    out = await unused_submit(unused_executor("CLASSIC"), stale)
    check("unused outputs: a stale stamp is overwritten", out == ("", 1, None, UNUSED_EMPTY), f"{out}")

    lines = Lines()
    logging.getLogger().addHandler(lines)
    try:
        def link_after(prompt):
            prompt.update({"4": N("GetImageSize", image=["2", 0]), "5": N("PreviewAny", source=["4", 2])})

        out = await unused_submit(unused_executor("CLASSIC"), UNUSED_A, edit_after=link_after)
        check("unused outputs: a link the stamp missed -> full, with a warning",
              out == ("", 1, 4, UNUSED_FULL) and any("the prompt links IMAGE, which its link stamp does not list" in line
                                                      for line in lines.lines), f"{out}")

        # A pack loaded after ours adds its handler, then the server starts the way ComfyUI's
        # main.py starts it (aiohttp's AppRunner.setup runs the app's on_startup, no socket).
        from aiohttp import web

        lines.lines.clear()
        ours = instance.on_prompt_handlers[0]
        instance.add_on_prompt_handler(another_pack)
        runner = web.AppRunner(instance.app)
        await runner.setup()
        try:
            check("unused outputs: at startup the link stamp moves after a handler registered after it",
                  instance.on_prompt_handlers == [another_pack, ours], f"{instance.on_prompt_handlers}")
            out = await unused_submit(unused_executor("CLASSIC"), UNUSED_A)
            check("unused outputs: ... and the saving stays on, no warning",
                  out == ("", 1, None, UNUSED_EMPTY) and not any("RAM saving" in line for line in lines.lines), f"{out}")

            # a handler appended after startup still runs after ours: the fallback
            lines.lines.clear()
            instance.add_on_prompt_handler(another_pack)
            out = await unused_submit(unused_executor("CLASSIC"), UNUSED_A)
            instance.on_prompt_handlers.pop()
            message = "RAM saving of unused outputs is off for this run: test_runtime changes the prompt after it."
            check("unused outputs: a handler appended after startup -> off for its prompts, IMAGE full",
                  out == (None, 1, None, UNUSED_FULL), f"{out}")
            check("unused outputs: ... with a console line", any(message in line for line in lines.lines), f"{lines.lines}")
        finally:
            instance.on_prompt_handlers.remove(another_pack)
            await runner.cleanup()

        stamp = BCVideoNodesStamp()
        instance.add_on_prompt_handler(stamp)
        try:
            out = await unused_submit(unused_executor("CLASSIC"), UNUSED_A)
        finally:
            instance.on_prompt_handlers.remove(stamp)
        check("unused outputs: a stamping handler after ours (BCVideoNodes') -> still on", out == ("", 1, None, UNUSED_EMPTY), f"{out}")
    finally:
        logging.getLogger().removeHandler(lines)


async def main():
    names = [section.__name__ for section in SECTIONS]
    unknown = [name for name in SELECTED if name not in names]
    if unknown:
        print(f"unknown section {', '.join(unknown)}; the sections: {', '.join(names)}")
        sys.exit(2)
    await setup()
    process_monitor_default()
    for section in SECTIONS:
        if not SELECTED or section.__name__ in SELECTED:
            done = section()
            if asyncio.iscoroutine(done):
                await done

    print(f"\n{results['pass']} passed, {results['fail']} failed")
    sys.exit(1 if results["fail"] else 0)


async def basic_nodes():
    """The pack's lighter nodes through validate_prompt + PromptExecutor: lists, switches, Math Expression, logic and
    mask nodes, images, seeds, Show Text, the comparer, PostFx, Caption Audit, the savers, the quality gate, Skin
    Texture, Frequency Merge, the SeedVR2 helpers, and which of them the cache serves on a second queue."""
    # Join Image Lists: In3 exists only on the canvas; list outputs fan out downstream.
    out, _ = await run({
        "1": N("EmptyImage", width=64, height=48, batch_size=2, color=0),
        "2": N("EmptyImage", width=32, height=16, batch_size=1, color=0),
        "3": N("EmptyImage", width=8, height=8, batch_size=3, color=0),
        "4": N("BC_JoinImageLists", In1=["1", 0], In2=["2", 0], In3=["3", 0]),
        "5": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["4", 0]),
        "6": N("BC_MathExpression", expression="b", b=["4", 1]),
    }, "join")
    check("JoinImageLists: canvas-only In3 validates and executes", out is not None)
    check("JoinImageLists: Joined keeps slot order", out and out["5"]["value"] == [64048, 32016, 8008])
    check("JoinImageLists: Sizes", out and out["6"]["value"] == [1, 1, 1])

    # Any Switch: wildcard in and out, chained, feeding a typed INT input. Node 2 holds no value (as a switch whose
    # sources are muted): it gives None with a console line, and node 3 falls through to its next input.
    lines, root_logger = Lines(), logging.getLogger()
    level = root_logger.level
    root_logger.addHandler(lines)
    root_logger.setLevel(logging.INFO)
    try:
        out, _ = await run({
            "1": N("BC_MathExpression", expression="7"),
            "2": N("BC_AnySwitch"),
            "3": N("BC_AnySwitch", any_01=["2", 0], any_02=["1", 0]),
            "4": N("EmptyImage", width=8, height=8, batch_size=["3", 0], color=0),
            "5": N("BC_MathExpression", expression="a", a=["3", 0]),
            "6": N("BC_MathExpression", expression="a.width", a=["4", 0]),
        }, "switch")
    finally:
        root_logger.removeHandler(lines)
        root_logger.setLevel(level)
    printed = lines.lines
    check("AnySwitch: wildcard links validate and execute", out is not None)
    check("AnySwitch: an empty switch gives none and the next one falls through to its next input",
          out and out["5"]["value"] == [7])
    check("AnySwitch: '*' output accepted by an INT input", out and out["6"]["value"] == [8])
    check("AnySwitch: the empty switch's one console line names it",
          [line for line in printed if line.startswith("[BCNodes] Any Switch")]
          == ["[BCNodes] Any Switch (node 2): no input holds a value (nothing is connected, or every node connected "
              "gave none): it gives none, and a following Any Switch takes its next input"], f"{printed}")
    # an empty switch feeding a node that needs the value: that node stops with its own message
    server = Server()
    await run({"1": N("BC_AnySwitch"), "2": N("BC_MaskGrow", mask=["1", 0], invert_mask=False, grow=1, blur=1),
               "3": N("PreviewAny", source=["2", 0])}, "switch-empty-mask", {"client_id": "test"}, server)
    errors = [(data.get("node_id"), data.get("exception_message", "").strip()) for event, data in server.events
              if event == "execution_error"]
    check("AnySwitch: an empty switch feeding Mask Grow: Mask Grow stops saying its input got no value",
          errors == [("2", "MaskGrow: the mask input got no MASK: it is not connected, or the node feeding it gave "
                           "none.")], f"{errors}")

    # The nodes whose output is used while the input it needs is missing (nothing connected): each stops with an error
    # naming the input instead of handing the node it feeds None or a made-up value.
    for key, inputs, message in (
            ("BC_MaskFillHoles", {}, "Mask Fill Holes: the masks input got no MASK: it is not connected, or the node feeding it gave none."),
            ("BC_MaskGrow", {"invert_mask": False, "grow": 1, "blur": 1}, "MaskGrow: the mask input got no MASK: it is not connected, or the node feeding it gave none.")):
        server = Server()
        await run({"1": N(key, **inputs), "2": N("PreviewAny", source=["1", 0])}, f"missing-{key}", {"client_id": "test"}, server)
        errors = [(data.get("node_id"), data.get("exception_message", "").strip()) for event, data in server.events
                  if event == "execution_error"]
        check(f"{key}: nothing connected, output used: the node stops naming the input", errors == [("1", message)], f"{errors}")
    # An output that passes on an optional input, or a number from an empty expression, with nothing to give: blocked,
    # so the node it feeds stops with the message (core's ExecutionBlocker) and an unlinked one does nothing.
    scale = dict(aspect_ratio="original", proportional_width=1, proportional_height=1, fit="crop", method="lanczos",
                 round_to_multiple="16", scale_to_side="longest", scale_to_length=64, background_color="#000000")
    for label, maker, slot, message in (
            ("ImageScale", N("BC_ImageScaleByAspectRatio", mask=["9", 0], **scale), 0,
             "Image Scale By Aspect Ratio: no IMAGE on the image input. Connect image, or unlink Image Scale By Aspect "
             "Ratio's image output."),
            ("MathExpression", N("BC_MathExpression", expression=" "), 1,
             "Math Expression: the expression is empty. Write one, or unlink Math Expression's INT and FLOAT outputs.")):
        server = Server()
        await run({"9": N("SolidMask", value=1.0, width=96, height=48), "1": maker,
                   "2": N("BC_MathExpression", expression="1", a=["1", slot]), "3": N("PreviewAny", source=["9", 0])},
                  f"blocked-{label}", {"client_id": "test"}, server)
        errors = [(data.get("node_id"), data.get("exception_message", "")) for event, data in server.events
                  if event == "execution_error"]
        check(f"{label}: nothing to give on a linked output: the node it feeds stops with the message",
              errors == [("2", "Execution Blocked: " + message)], f"{errors}")

    # Select Switch: canvas-only option slots, a selected name no static list holds, and lazy
    # option inputs: only the selected branch (node 3) runs, node 2 never does.
    def select_prompt(selected):
        return {
            "1": N("EmptyImage", width=16, height=8, batch_size=1, color=0),
            "2": N("ImageInvert", image=["1", 0]),
            "3": N("ImageScaleBy", image=["1", 0], upscale_method="nearest-exact", scale_by=2.0),
            "4": N("BC_SelectSwitch", selected=selected, option_a=["2", 0], option_b=["3", 0]),
            "5": N("BC_MathExpression", expression="a.width", a=["4", 0]),
        }
    server = Server()
    out, valid = await run(select_prompt("option_b"), "select", {"client_id": "test"}, server)
    check("SelectSwitch: canvas-only options and selected validate and execute", out is not None, f"{valid[1]}")
    check("SelectSwitch: the selected input comes out", out and out["5"]["value"] == [32])
    # The switch is announced twice: once when it asks for its lazy input, once when it runs.
    check("SelectSwitch: only the selected branch executes", sorted(set(executed_nodes(server))) == ["1", "3", "4", "5"], f"{executed_nodes(server)}")
    server = Server()
    out, _ = await run(select_prompt("option_c"), "select-unconnected", {"client_id": "test"}, server)
    errors = [data.get("exception_message", "") for event, data in server.events if event == "execution_error"]
    check("SelectSwitch: an unconnected selection fails naming the option",
          out is None and any("'option_c' has no input connected" in e for e in errors), f"{errors}")
    check("SelectSwitch: an unconnected selection runs no branch", "2" not in executed_nodes(server) and "3" not in executed_nodes(server), f"{executed_nodes(server)}")
    out, valid = await run(select_prompt(""), "select-empty")
    check("SelectSwitch: an empty selection fails validation", out is None and not valid[0])
    prompt = select_prompt(["6", 0])
    prompt["6"] = N("PrimitiveString", value="option_a")
    out, valid = await run(prompt, "select-driven")
    check("SelectSwitch: `selected` driven by a STRING output", out is not None and out["5"]["value"] == [16], f"{valid[1]}")

    # Math Expression: language coverage.
    out, _ = await run({
        "1": N("BC_MathExpression", expression="2"),
        "2": N("BC_MathExpression", expression="5"),
        "3": N("EmptyLatentImage", width=128, height=64, batch_size=1),
        "4": N("BC_MathExpression", expression="iif(b > a and not (a == 3), max(a, b) ** 2 + floor(7 / 2) + c.width - c.height, -1)", a=["1", 0], b=["2", 0], c=["3", 0]),
        "5": N("BC_MathExpression", expression="round(sqrt(b) * 100) + int(a / 2) + min(1, 2, 3) + abs(-4) + pow(2, 3) + ceil(0.2)", a=["1", 0], b=["2", 0]),
        "6": N("BC_MathExpression", expression=""),
    }, "math")
    check("MathExpression: iif / compare / bool / pow / floor / latent size", out and out["4"]["value"] == [25 + 3 + 128 - 64])
    check("MathExpression: round / sqrt / int / min / abs / pow / ceil", out and out["5"]["value"] == [224 + 1 + 1 + 4 + 8 + 1])
    check("MathExpression: empty expression, nothing linked: runs, no value shown", out and out["6"]["value"] == [])

    # Prompt List: two list outputs fan out, the third is a single string.
    out, _ = await run({
        "1": N("BC_PromptList", prepend_text="[", multiline_text="one\ntwo\nthree\nfour", append_text="]", start_index=1, max_rows=2),
        "2": N("PreviewAny", source=["1", 0]),
        "3": N("PreviewAny", source=["1", 1]),
        "4": N("PreviewAny", source=["1", 2]),
    }, "promptlist")
    check("PromptList: prompt list fans out", out and out["2"]["text"] == ["[two]", "[three]"])
    check("PromptList: body_text list", out and out["3"]["text"] == ["two", "three"])
    check("PromptList: show_help is one string", out and len(out["4"]["text"]) == 1)

    # Aspect Prompt List: width / height lists drive a latent node once per prompt, each at its own size.
    out, _ = await run({
        "1": N("BC_AspectPromptList", prepend_text="[", multiline_text="[64x32]\none\ntwo\n\n[32x48]\nthree", append_text="]"),
        "2": N("PreviewAny", source=["1", 0]),
        "3": N("EmptyLatentImage", width=["1", 2], height=["1", 3], batch_size=1),
        "4": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["3", 0]),
    }, "aspectpromptlist")
    check("AspectPromptList: prompt list fans out", out and out["2"]["text"] == ["[one]", "[two]", "[three]"])
    check("AspectPromptList: one latent per prompt at its section's size", out and out["4"]["value"] == [64032, 64032, 32048])

    # Logic and mask nodes end to end.
    out, _ = await run({
        "1": N("BC_MathExpression", expression="0.7"),
        "2": N("BC_LogicBoolean", boolean=["1", 1]),
        "3": N("SolidMask", value=0.0, width=32, height=32),
        "4": N("BC_IsMaskEmpty", mask=["3", 0]),
        "5": N("BC_MaskFillHoles", masks=["3", 0]),
        "6": N("BC_MaskGrow", invert_mask=True, grow=2, blur=1, mask=["3", 0]),
        "7": N("PreviewAny", source=["2", 0]),
        "8": N("PreviewAny", source=["4", 0]),
        "9": N("BC_MathExpression", expression="a.width", a=["5", 0]),
        "10": N("BC_MathExpression", expression="a.width", a=["6", 0]),
    }, "logic-mask")
    check("LogicBoolean: linked FLOAT 0.7 -> True", out and out["7"]["text"] == ["True"])
    check("IsMaskEmpty: zero mask -> True", out and out["8"]["text"] == ["True"])
    check("MaskFillHoles / MaskGrow: (B, H, W) out", out and out["9"]["value"] == [32] and out["10"]["value"] == [32])

    # Image scale: five outputs in the original order, width / height INTs into math nodes, MASK never None.
    scale = dict(aspect_ratio="original", proportional_width=1, proportional_height=1, fit="crop", method="lanczos",
                 round_to_multiple="16", scale_to_side="longest", scale_to_length=64, background_color="#000000")
    out, _ = await run({
        "1": N("EmptyImage", width=96, height=48, batch_size=1, color=0),
        "2": N("BC_ImageScaleByAspectRatio", image=["1", 0], **scale),
        "3": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["2", 0]),
        "4": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["2", 1]),
        "5": N("BC_MathExpression", expression="a * 1000 + b", a=["2", 3], b=["2", 4]),
        "6": N("PreviewAny", source=["2", 2]),
        "7": N("SolidMask", value=0.0, width=64, height=64),
        "8": N("BC_ImageScaleByAspectRatio", image=["1", 0], mask=["7", 0], **scale),
        "9": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["8", 1]),
    }, "image-scale")
    check("ImageScale: IMAGE 96x48 -> 64x32", out and out["3"]["value"] == [64032])
    check("ImageScale: no mask wired -> zero MASK 64x32, not None", out and out["4"]["value"] == [64032])
    check("ImageScale: width / height INT outputs", out and out["5"]["value"] == [64032])
    check("ImageScale: BOX is [orig_width, orig_height]", out and json.loads(out["6"]["text"][0]) == [96, 48])
    check("ImageScale: 64x64 placeholder mask -> zero MASK 64x32", out and out["9"]["value"] == [64032])

    # Seed: -1 from the API becomes a concrete seed, recorded in prompt and workflow metadata.
    workflow = {"nodes": [{"id": 1, "type": "BC_Seed", "widgets_values": [-1]}, {"id": 2, "type": "PreviewAny", "widgets_values": []}]}
    prompt = {"1": N("BC_Seed", seed=-1), "2": N("PreviewAny", source=["1", 0])}
    out, _ = await run(prompt, "seed-random", {"extra_pnginfo": {"workflow": workflow}})
    drawn = int(out["2"]["text"][0]) if out else None
    check("Seed: -1 -> concrete seed downstream", drawn is not None and drawn != -1 and 0 <= drawn <= 2 ** 53 - 1)
    check("Seed: prompt input rewritten for metadata", out is not None and prompt["1"]["inputs"]["seed"] == drawn)
    check("Seed: workflow widgets_values rewritten for metadata", out is not None and workflow["nodes"][0]["widgets_values"] == [drawn])
    out, _ = await run({"1": N("BC_Seed", seed=123456789), "2": N("PreviewAny", source=["1", 0])}, "seed-fixed")
    check("Seed: fixed seed passes through", out and out["2"]["text"] == ["123456789"])

    # Caching: a fixed seed (0 included) is a cache hit the second time, and so
    # is everything below it; -1 draws a new seed, so it and its consumers run
    # every time.
    out, executed = await run_twice({"1": N("BC_Seed", seed=0), "2": N("PreviewAny", source=["1", 0])}, "seed-cache")
    check("Seed: 0 runs zero nodes on the second queue", out is not None and executed == [], f"{executed}")
    out, executed = await run_twice({"1": N("BC_Seed", seed=-1), "2": N("PreviewAny", source=["1", 0])}, "seed-volatile")
    check("Seed: -1 re-runs itself and its consumer", out is not None and executed == ["1", "2"], f"{executed}")

    # Show Text: list in, one box per element, list out.
    out, _ = await run({
        "1": N("BC_PromptList", prepend_text="", multiline_text="x\ny", append_text="", start_index=0, max_rows=10),
        "2": N("BC_ShowText", text=["1", 0]),
        "3": N("PreviewAny", source=["2", 0]),
    }, "showtext")
    check("ShowText: ui text is the list", out and out["2"]["text"] == ["x", "y"])
    check("ShowText: passes the list on", out and out["3"]["text"] == ["x", "y"])

    # Image Comparer: both sides land in temp as previews.
    out, _ = await run({
        "1": N("EmptyImage", width=16, height=16, batch_size=2, color=0),
        "2": N("EmptyImage", width=16, height=16, batch_size=1, color=255),
        "3": N("BC_ImageComparer", image_a=["1", 0], image_b=["2", 0]),
        "4": N("BC_ImageComparer", image_a=["1", 0]),
    }, "comparer")
    # The first input (key image_a) is the B side, the second (image_b) the A side.
    check("ImageComparer: a_images / b_images previews", out and len(out["3"]["b_images"]) == 2 and len(out["3"]["a_images"]) == 1 and out["3"]["b_images"][0]["type"] == "temp")
    check("ImageComparer: one side only", out and len(out["4"]["b_images"]) == 2 and out["4"]["a_images"] == [])

    # Mask ports end to end: Draw Mask On Image paints through a full mask, Blockify keeps a full
    # mask full, Repeat Mask Batch triples the batch.
    out, _ = await run({
        "1": N("EmptyImage", width=32, height=16, batch_size=2, color=0),
        "2": N("SolidMask", value=1.0, width=32, height=16),
        "3": N("BC_DrawMaskOnImage", image=["1", 0], mask=["2", 0], color="255, 0, 0, 128", device="cpu"),
        "4": N("ImageToMask", image=["3", 0], channel="red"),
        "5": N("BC_IsMaskEmpty", mask=["4", 0]),
        "6": N("PreviewAny", source=["5", 0]),
        "7": N("BC_BlockifyMask", masks=["2", 0], block_size=8, device="cpu"),
        "8": N("BC_RepeatMaskBatch", mask=["7", 0], amount=3),
        "9": N("MaskToImage", mask=["8", 0]),
        "10": N("GetImageSize", image=["9", 0]),
        "11": N("BC_MathExpression", expression="a * 1000000 + b * 1000 + c", a=["10", 0], b=["10", 1], c=["10", 2]),
    }, "mask-ports")
    check("DrawMaskOnImage: validates, runs, paints the red channel", out is not None and out["6"]["text"] == ["False"])
    check("BlockifyMask -> RepeatMaskBatch: 32x16, 1 mask x 3", out is not None and out["11"]["value"] == [32016003])

    # Image Resize: four outputs; pad writes the padding mask; width / height are INTs.
    out, _ = await run({
        "1": N("EmptyImage", width=96, height=48, batch_size=2, color=0),
        "2": N("BC_ImageResize", image=["1", 0], width=64, height=64, upscale_method="lanczos", keep_proportion="pad",
               pad_color="0, 0, 0", crop_position="center", divisible_by=2),
        "3": N("BC_MathExpression", expression="a * 1000 + b", a=["2", 1], b=["2", 2]),
        "4": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["2", 0]),
        "5": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["2", 3]),
        "6": N("BC_ImageResize", image=["1", 0], width=0, height=24, upscale_method="area", keep_proportion="crop",
               pad_color="0, 0, 0", crop_position="left", divisible_by=8, device="cpu"),
        "7": N("BC_MathExpression", expression="a * 1000 + b", a=["6", 1], b=["6", 2]),
    }, "image-resize")
    check("ImageResize: pad 96x48 -> 64x64, INT outputs", out is not None and out["3"]["value"] == [64064] and out["4"]["value"] == [64064])
    check("ImageResize: pad without a mask -> 64x64 padding mask", out is not None and out["5"]["value"] == [64064])
    check("ImageResize: crop, width 0 keeps the source width -> 96x24", out is not None and out["7"]["value"] == [96024])

    # Anything Everywhere / Fast Groups Bypasser: present in the prompt, never executed, never in the way.
    out, _ = await run({
        "1": N("BC_MathExpression", expression="3"),
        "2": N("BC_AnythingEverywhere", anything=["1", 0]),
        "3": N("BC_FastGroupsBypasser"),
        "4": N("PreviewAny", source=["1", 0]),
    }, "everywhere")
    check("AnythingEverywhere / FastGroupsBypasser: prompt validates and runs", out is not None and out["4"]["text"] == ["3"])

    # Type checking is still on: a real mismatch is rejected.
    out, valid = await run({
        "1": N("EmptyImage", width=8, height=8, batch_size=1, color=0),
        "2": N("BC_LogicBoolean", boolean=["1", 0]),
        "3": N("PreviewAny", source=["2", 0]),
    }, "mismatch")
    check("validation rejects IMAGE -> FLOAT", out is None and not valid[0])

    # Caching: comfy_execution/caching.py builds a node's key from its own
    # inputs and IS_CHANGED value plus those of every ancestor, so one node
    # answering NaN re-runs its whole subtree. Every deterministic node,
    # queued twice with nothing changed, runs zero nodes the second time.
    solid = N("SolidMask", value=0.0, width=8, height=8)
    image = N("EmptyImage", width=16, height=8, batch_size=1, color=0)
    deterministic = {
        "LogicBoolean": {"1": N("BC_LogicBoolean", boolean=0.7), "2": N("PreviewAny", source=["1", 0])},
        "IsMaskEmpty": {"1": solid, "2": N("BC_IsMaskEmpty", mask=["1", 0]), "3": N("PreviewAny", source=["2", 0])},
        "MaskFillHoles": {"1": solid, "2": N("BC_MaskFillHoles", masks=["1", 0]), "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
        "MaskGrow": {"1": solid, "2": N("BC_MaskGrow", invert_mask=False, grow=1, blur=1, mask=["1", 0]), "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
        "ImageScaleByAspectRatio": {"1": image, "2": N("BC_ImageScaleByAspectRatio", image=["1", 0], **scale), "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
        "JoinImageLists": {"1": image, "2": image, "3": N("BC_JoinImageLists", In1=["1", 0], In2=["2", 0]), "4": N("BC_MathExpression", expression="b", b=["3", 1])},
        "MathExpression": {"1": N("BC_MathExpression", expression="2 + 3")},
        "PromptList": {"1": N("BC_PromptList", prepend_text="", multiline_text="x\ny", append_text="", start_index=0, max_rows=10), "2": N("PreviewAny", source=["1", 0])},
        "AspectPromptList": {"1": N("BC_AspectPromptList", prepend_text="", multiline_text="[8x8]\nx\ny", append_text=""), "2": N("PreviewAny", source=["1", 0])},
        "AnySwitch": {"1": N("BC_MathExpression", expression="7"), "2": N("BC_AnySwitch", any_01=["1", 0]), "3": N("PreviewAny", source=["2", 0])},
        "SelectSwitch": {"1": N("BC_MathExpression", expression="7"), "2": N("BC_SelectSwitch", selected="option_a", option_a=["1", 0]), "3": N("PreviewAny", source=["2", 0])},
        "ShowText": {"1": N("BC_PromptList", prepend_text="", multiline_text="x\ny", append_text="", start_index=0, max_rows=10), "2": N("BC_ShowText", text=["1", 0]), "3": N("PreviewAny", source=["2", 0])},
        "ImageComparer": {"1": image, "2": N("BC_ImageComparer", image_a=["1", 0], image_b=["1", 0])},
        "DrawMaskOnImage": {"1": image, "2": solid, "3": N("BC_DrawMaskOnImage", image=["1", 0], mask=["2", 0], color="0, 0, 0"), "4": N("BC_MathExpression", expression="a.width", a=["3", 0])},
        "BlockifyMask": {"1": solid, "2": N("BC_BlockifyMask", masks=["1", 0], block_size=8), "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
        "RepeatMaskBatch": {"1": solid, "2": N("BC_RepeatMaskBatch", mask=["1", 0], amount=2), "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
        "ImageResize": {"1": image, "2": N("BC_ImageResize", image=["1", 0], width=8, height=8, upscale_method="bilinear", keep_proportion="stretch",
                                           pad_color="0, 0, 0", crop_position="center", divisible_by=2), "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
        "AnythingEverywhere / FastGroupsBypasser": {"1": N("BC_MathExpression", expression="3"), "2": N("BC_AnythingEverywhere", anything=["1", 0]), "3": N("BC_FastGroupsBypasser"), "4": N("PreviewAny", source=["1", 0])},
    }
    for name, prompt in deterministic.items():
        out, executed = await run_twice(prompt, f"cache-{name}")
        check(f"cache: {name} runs zero nodes on the second queue", out is not None and executed == [], f"{executed}")

    # Math Expression: the expression decides. "b > a" over Get Image Size,
    # through Logic Boolean into a consumer (the shape of a switch feeding a
    # sampler) is cached down to the last node; randomint() re-runs itself and
    # its consumer; a Title.widget reference cannot be fingerprinted (the
    # prompt is not available to IS_CHANGED) and is volatile too.
    out, executed = await run_twice({
        "1": N("EmptyImage", width=48, height=64, batch_size=1, color=0),
        "2": N("GetImageSize", image=["1", 0]),
        "3": N("BC_MathExpression", expression="b > a", a=["2", 0], b=["2", 1]),
        "4": N("BC_LogicBoolean", boolean=["3", 1]),
        "5": N("EmptyLatentImage", width=64, height=64, batch_size=["4", 2]),
        "6": N("BC_MathExpression", expression="a.width", a=["5", 0]),
    }, "cache-math-chain")
    check("MathExpression: 'b > a' evaluates through Logic Boolean", out is not None and out["3"]["value"] == [1] and out["6"]["value"] == [64])
    check("MathExpression: 'b > a' -> LogicBoolean -> consumer, all cached on the second queue", out is not None and executed == [], f"{executed}")
    out, executed = await run_twice({"1": N("BC_MathExpression", expression="randomint(0, 10)"), "2": N("PreviewAny", source=["1", 0])}, "cache-math-random")
    check("MathExpression: randomint() re-runs itself and its consumer", out is not None and executed == ["1", "2"], f"{executed}")
    math_node = NODE_CLASS_MAPPINGS["BC_MathExpression"]
    check("MathExpression: IS_CHANGED is the expression when deterministic", math_node.IS_CHANGED(expression="b > a", a=None, b=None, c=None, prompt={}, extra_pnginfo=None) == "b > a")
    check("MathExpression: IS_CHANGED is NaN for Title.widget", math.isnan(math_node.IS_CHANGED(expression="Loader.width", prompt={}, extra_pnginfo=None)))
    check("MathExpression: IS_CHANGED is NaN for randomchoice()", math.isnan(math_node.IS_CHANGED(expression="randomchoice(1, 2)")))

    # PostFx: the POSTFX_LOOK socket links and validates through a whole chain
    # (Theme -> LUT -> Custom Look -> Apply); the result is an IMAGE of the
    # input's size; every node is deterministic, so a second queue runs nothing.
    postfx_chain = {
        "1": N("EmptyImage", width=32, height=24, batch_size=2, color=8355711),
        "2": N("BC_PostFxTheme", theme=NODE_CLASS_MAPPINGS["BC_PostFxTheme"].INPUT_TYPES()["required"]["theme"][1]["default"]),
        "3": N("BC_PostFxLut", lut="none", intensity=1.0, look=["2", 0]),
        "4": N("BC_PostFxCustomLook", temp=0.2, tint=0.0, exposure=0.5, contrast=0.3, vibrance=0.0, saturation=1.0, grain=0.02, grain_size=1.5,
               vignette=0.3, halation=0.0, clarity=0.0, look=["3", 0]),
        "5": N("BC_PostFxApply", image=["1", 0], theme="none", condition="day_outdoor", strength=1.0, seed=3, batch_seed="increment", look=["4", 0]),
        "6": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["5", 0]),
    }
    out, executed = await run_twice(postfx_chain, "postfx-chain")
    check("PostFx: Theme -> LUT -> Custom Look -> Apply validates and runs", out is not None and out["6"]["value"] == [32024])
    check("PostFx: the whole chain is cached on the second queue", out is not None and executed == [], f"{executed}")
    out, _ = await run({
        "1": N("EmptyImage", width=48, height=32, batch_size=1, color=8355711),
        "2": N("BC_PostFxSignatureSheet", image=["1", 0], category="signature", condition="neutral", strength=1.0, columns=5),
        "3": N("BC_MathExpression", expression="a.width", a=["2", 0]),
    }, "postfx-sheet")
    check("PostFx: Signature Sheet renders an image", out is not None and out["3"]["value"][0] > 48)
    out, valid = await run({"1": N("EmptyImage", width=32, height=24, batch_size=1, color=0), "2": N("BC_PostFxApply", image=["1", 0], theme="none", condition="neutral", strength=1.0, seed=0, batch_seed="fixed", look=["1", 0])}, "postfx-badlink")
    check("PostFx: validation rejects IMAGE -> POSTFX_LOOK", out is None and not valid[0])

    # PostFx reads only the files a workflow may name: ComfyUI passes a JSON literal on a POSTFX_LOOK input through
    # as the look, and a link from Any Switch reaches a list widget unchecked (it validates only typed values).
    import folder_paths

    # beside output/, temp/ and user/ in this run's scratch folder: outside every folder a LUT is read from
    elsewhere = os.path.join(os.path.dirname(folder_paths.get_output_directory()), "postfx_outside")
    os.makedirs(elsewhere, exist_ok=True)
    outside_lut = os.path.join(elsewhere, "outside.cube")
    with open(outside_lut, "w") as fh:
        fh.write("LUT_3D_SIZE 2\n" + "1 0 0\n" * 8)
    literal = {**NODE_CLASS_MAPPINGS["BC_PostFxCustomLook"]().build(0, 0, 0, 0, 0, 1, 0, 1.5, 0, 0, 0)[0],
               "lut": {"file": outside_lut, "intensity": 1.0}}
    traversal = os.path.relpath(outside_lut, pack_module(".pipelines.postfx").LUTS_DIR)  # luts/<this> is the file
    image = N("EmptyImage", width=8, height=8, batch_size=1, color=0)

    def width_of(node):  # the output node that makes the prompt run its image node
        return N("BC_MathExpression", expression="a.width", a=[node, 0])

    apply_kw = dict(image=["1", 0], theme="none", condition="neutral", strength=1.0, seed=0, batch_seed="fixed")
    for label, prompt, message in (
        ("postfx-literal-look", {"1": image, "2": N("BC_PostFxApply", **apply_kw, look=literal), "9": width_of("2")},
         f"PostFx Apply: the look's LUT {outside_lut!r} is outside the folders a LUT is read from"),
        ("postfx-linked-lut", {"1": image, "2": N("PrimitiveString", value=traversal), "3": N("BC_AnySwitch", any_01=["2", 0]),
                               "4": N("BC_PostFxLut", lut=["3", 0], intensity=1.0), "5": N("BC_PostFxApply", **apply_kw, look=["4", 0]),
                               "9": width_of("5")},
         f"PostFx LUT: lut {traversal!r} is not in its list"),
        ("postfx-linked-category", {"1": image, "2": N("PrimitiveString", value=elsewhere), "3": N("BC_AnySwitch", any_01=["2", 0]),
                                    "4": N("BC_PostFxSignatureSheet", image=["1", 0], category=["3", 0], condition="neutral", strength=1.0, columns=5),
                                    "9": width_of("4")},
         f"PostFx Signature Sheet: category {elsewhere!r} is not in its list"),
    ):
        server = Server()
        out, valid = await run(prompt, label, {"client_id": "test"}, server)
        errors = [data.get("exception_message", "") for event, data in server.events if event == "execution_error"]
        check(f"PostFx: {label} passes validation and stops at the node, naming what to pick",
              valid[0] and out is None and any(e.startswith(message) for e in errors), f"{valid[1]} {errors}")

    # Caption Audit: an output node over a folder; the card lands in temp/ and
    # comes back through "ui"; the folder fingerprint keeps it cached.
    # The node only reads under the ComfyUI tree plus BC_CAPTION_ROOTS, and a
    # temp dataset is outside both; the server reads the variable at audit time.
    dataset = tempfile.mkdtemp(prefix="bcnodes_captions_")
    os.environ["BC_CAPTION_ROOTS"] = dataset
    for i, text in enumerate(["sks1 woman, red scarf, studio", "sks1 woman, red scarf, beach", "sks1 woman, red scarf, street"]):
        with open(os.path.join(dataset, f"{i}.txt"), "w") as fh:
            fh.write(text)
    audit = N("BC_CaptionAudit", directory=dataset, trigger="sks1", class_words="woman", fuse="", critical_threshold=0.85, warn_threshold=0.6,
              info_threshold=0.35, ngram_max=3, no_stopwords=False, recursive=False, table_rows=8)
    out, executed = await run_twice({"1": audit, "2": N("PreviewAny", source=["1", 3])}, "caption-audit")
    check("CaptionAudit: runs, card in temp/, 'red scarf' critical", out is not None and out["1"]["images"][0]["type"] == "temp" and out["2"]["text"] == ["1"])
    check("CaptionAudit: untouched folder is cached on the second queue", out is not None and executed == [], f"{executed}")
    with open(os.path.join(dataset, "0.txt"), "w") as fh:
        fh.write("sks1 woman, studio")
    out, _ = await run({"1": audit, "2": N("PreviewAny", source=["1", 3])}, "caption-audit-edited")
    check("CaptionAudit: editing a caption re-runs and clears the finding", out is not None and out["2"]["text"] == ["0"])

    # Social Media Export: an output node that writes under output/; the input
    # passes through and the report names every file.
    sme_inputs = NODE_CLASS_MAPPINGS["BC_SocialMediaExport"].INPUT_TYPES()["required"]
    platforms = {name: name == "instagram_feed" for name, spec in sme_inputs.items() if spec[0] == "BOOLEAN" and name != "allow_upscale"}
    out, executed = await run_twice({
        "1": N("EmptyImage", width=160, height=90, batch_size=1, color=8355711),
        "2": N("BC_SocialMediaExport", images=["1", 0], resize_mode="crop", quality=90, allow_upscale=False, filename_prefix="social/export", **platforms),
        "3": N("BC_MathExpression", expression="a.width", a=["2", 0]),
        "4": N("PreviewAny", source=["2", 1]),
    }, "social-export")
    import folder_paths
    written = os.path.join(folder_paths.get_output_directory(), "social", "export_instagram_feed_00001_.jpg")
    check("SocialMediaExport: writes the derivative, passes the input through, reports", out is not None and os.path.isfile(written) and out["3"]["value"] == [160] and "instagram_feed" in out["4"]["text"][0])
    check("SocialMediaExport: cached on the second queue", out is not None and executed == [], f"{executed}")

    # Save Image: names from the prompt's own widgets, files under output/,
    # ui.images only when image_preview is on.
    save_kw = dict(filename_prefix="shot", filename_keys="width, 1.height", foldername_prefix="", foldername_keys="run", delimiter="-",
                   save_job_data="basic, prompt", job_data_per_image=False, job_custom_text="", save_metadata=True, counter_digits=3,
                   counter_position="last", one_counter_per_folder=True, image_preview=True, output_ext=".png", quality=90, named_keys=False)
    out, executed = await run_twice({
        "1": N("EmptyImage", width=40, height=24, batch_size=1, color=8355711),
        "2": N("BC_SaveImage", images=["1", 0], **save_kw),
    }, "save-image")
    saved = os.path.join(folder_paths.get_output_directory(), "run", "shot-40-24-001.png")
    # core adds a "metadata" entry (the file's kind and size) to each listed file (comfy_execution/media_enrichment.py)
    listed = [{k: v for k, v in e.items() if k != "metadata"} for e in out["2"]["images"]] if out is not None else None
    check("SaveImage: writes output/run/shot-40-24-001.png and lists it for the gallery",
          out is not None and os.path.isfile(saved) and listed == [{"filename": "shot-40-24-001.png", "subfolder": "run", "type": "output"}],
          f"{listed}")
    check("SaveImage: jobs.json written", os.path.isfile(os.path.join(folder_paths.get_output_directory(), "run", "jobs.json")))
    check("SaveImage: cached on the second queue", out is not None and executed == [], f"{executed}")
    out, _ = await run({
        "1": N("EmptyImage", width=40, height=24, batch_size=1, color=8355711),
        "2": N("BC_SaveImage", images=["1", 0], **dict(save_kw, image_preview=False)),
    }, "save-image-no-preview")
    check("SaveImage: image_preview off -> counter continues to 002, nothing listed",
          out is not None and os.path.isfile(saved.replace("001", "002")) and out["2"]["images"] == [])
    # a widget fed by a link from a primitive node is named by that node's value, as the executed prompt holds it
    out, _ = await run({
        "1": N("EmptyImage", width=["3", 0], height=24, batch_size=1, color=8355711),
        "2": N("BC_SaveImage", images=["1", 0], **dict(save_kw, foldername_keys="linked", save_job_data="disabled")),
        "3": N("PrimitiveInt", value=48),
    }, "save-image-linked")
    check("SaveImage: a width linked from PrimitiveInt names the file 48, not `width`",
          out is not None and os.path.isfile(os.path.join(folder_paths.get_output_directory(), "linked", "shot-48-24-001.png")),
          f"{out and out['2']['images']}")
    out, valid = await run({
        "1": N("EmptyImage", width=40, height=24, batch_size=1, color=8355711),
        "2": N("BC_SaveImage", images=["1", 0], **dict(save_kw, foldername_keys="../escaped", save_job_data="disabled")),
    }, "save-image-outside")
    check("SaveImage: a folder outside the output directory stops the run, nothing written",
          valid[0] and out is None and not os.path.exists(os.path.join(os.path.dirname(folder_paths.get_output_directory()), "escaped")))

    # Save Image With Caption: ComfyUI's get_save_image_path fills %width% / %height% and continues
    # the counter from the folder; each image has the caption next to it under its name; Preview as
    # Text shows the `filename` output.
    def captioned(batch, folder="output"):
        return {
            "1": N("EmptyImage", width=40, height=24, batch_size=batch, color=8355711),
            "2": N("PrimitiveString", value="a photo of subject_a"),
            "3": N("BC_SaveImageWithCaption", images=["1", 0], filename_prefix="captioned/shot-%width%x%height%", output_folder=folder,
                   caption_file_extension="caption", caption=["2", 0]),
            "4": N("PreviewAny", source=["3", 0]),
        }

    def listing(folder):
        return sorted(os.listdir(folder)) if os.path.isdir(folder) else []

    def caption_text(folder, name):
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            return f.read()

    folder = os.path.join(folder_paths.get_output_directory(), "captioned")
    out, executed = await run_twice(captioned(2), "save-image-with-caption")
    check("SaveImageWithCaption: output/captioned/shot-40x24_00001_.png + .caption, 00002 likewise, the caption as given",
          out is not None and listing(folder) == ["shot-40x24_00001_.caption", "shot-40x24_00001_.png", "shot-40x24_00002_.caption",
                                                   "shot-40x24_00002_.png"]
          and caption_text(folder, "shot-40x24_00002_.caption") == "a photo of subject_a" and out["4"]["text"] == ["shot-40x24_00002_.png"],
          f"{listing(folder)} {out and out.get('4')}")
    check("SaveImageWithCaption: cached on the second queue", out is not None and executed == [], f"{executed}")
    out, _ = await run(captioned(1), "save-image-with-caption-again")
    check("SaveImageWithCaption: the next prompt continues the counter to 00003",
          out is not None and out["4"]["text"] == ["shot-40x24_00003_.png"] and len(listing(folder)) == 6, f"{listing(folder)}")
    dataset = os.path.join(tempfile.gettempdir(), f"bcnodes_dataset_{uuid.uuid4().hex}", "set_a")
    server = Server()
    out, _ = await run(captioned(1, dataset), "save-image-with-caption-outside", {"client_id": "test"}, server)
    errors = [data.get("exception_message", "") for event, data in server.events if event == "execution_error"]
    check("SaveImageWithCaption: an absolute output_folder outside the output directory stops the run naming it, "
          "nothing written",
          out is None and not os.path.exists(os.path.dirname(dataset))
          and any(f"output_folder {dataset!r} is {dataset}, outside ComfyUI's output directory" in e for e in errors),
          f"{errors}")
    absolute = os.path.join(folder_paths.get_output_directory(), "captioned_set")
    out, _ = await run(captioned(1, absolute), "save-image-with-caption-absolute")
    check("SaveImageWithCaption: an absolute output_folder inside the output directory is used, the prefix folder inside it",
          out is not None and listing(os.path.join(absolute, "captioned")) == ["shot-40x24_00001_.caption", "shot-40x24_00001_.png"],
          f"{listing(absolute)}")

    # Image Quality Gate: a flat image has zero entropy and fails; the verdict
    # int drives a Math Expression the way it would drive a switch.
    out, executed = await run_twice({
        "1": N("EmptyImage", width=96, height=64, batch_size=1, color=8355711),
        "2": N("BC_ImageQualityGate", image=["1", 0], shot_type="medium", blur_mode="center-weighted", blur_threshold=0.4, blur_var_threshold=30.0,
               sharpness_threshold=15.0, noise_threshold=25.0, clipping_threshold=0.02, entropy_threshold=5.0),
        "3": N("BC_MathExpression", expression="a + 10", a=["2", 1]),
        "4": N("BC_MathExpression", expression="a.width", a=["2", 0]),
    }, "quality-gate")
    check("ImageQualityGate: flat image -> FAIL (0), badge 420 wide", out is not None and out["3"]["value"] == [10] and out["4"]["value"] == [420])
    check("ImageQualityGate: cached on the second queue", out is not None and executed == [], f"{executed}")
    # a batch: every frame its own verdict and badge, the nodes below run once per frame
    out, _ = await run({
        "1": N("EmptyImage", width=96, height=64, batch_size=3, color=8355711),
        "2": N("BC_ImageQualityGate", image=["1", 0], shot_type="custom", blur_mode="full image", blur_threshold=0.4, blur_var_threshold=30.0,
               sharpness_threshold=15.0, noise_threshold=25.0, clipping_threshold=0.02, entropy_threshold=5.0),
        "3": N("BC_MathExpression", expression="a + 10", a=["2", 1]),
        "4": N("BC_MathExpression", expression="a.width", a=["2", 0]),
    }, "quality-gate-batch")
    check("ImageQualityGate: a batch of 3 -> 3 verdicts and 3 badges downstream",
          out is not None and out["3"]["value"] == [10, 10, 10] and out["4"]["value"] == [420, 420, 420], f"{out and out.get('3')}")

    # Skin Texture with a connected mask: no SAM 3 needed; the IMAGE and MASK
    # outputs validate downstream and the node is deterministic in its inputs.
    out, executed = await run_twice({
        "1": N("EmptyImage", width=96, height=64, batch_size=1, color=10329501),
        "2": N("SolidMask", value=1.0, width=96, height=64),
        "3": N("BC_SkinTexture", image=["1", 0], sam3_model=NODE_CLASS_MAPPINGS["BC_SkinTexture"].INPUT_TYPES()["required"]["sam3_model"][1]["default"],
               texture=0.5, detail=0.6, pore_scale=1.0, feather=4, seed=1, threshold=0.5, mask=["2", 0]),
        "4": N("BC_MathExpression", expression="a.width", a=["3", 0]),
        "5": N("BC_IsMaskEmpty", mask=["3", 1]),
        "6": N("PreviewAny", source=["5", 0]),
    }, "skin-texture")
    check("SkinTexture: runs on a connected mask, outputs an image and a non-empty mask", out is not None and out["4"]["value"] == [96] and out["6"]["text"] == ["False"])
    check("SkinTexture: cached on the second queue", out is not None and executed == [], f"{executed}")

    # Frequency Merge: a flat red base and a flat blue detail merge to red (a flat detail has no
    # high frequencies); the output validates downstream and is cached; another size stops the run.
    out, executed = await run_twice({
        "1": N("EmptyImage", width=96, height=64, batch_size=2, color=0xFF0000),
        "2": N("EmptyImage", width=96, height=64, batch_size=2, color=0x0000FF),
        "3": N("BC_FrequencyMerge", base=["1", 0], detail=["2", 0], split_sigma=3.0, detail_strength=1.0),
        "4": N("BC_MathExpression", expression="a.width", a=["3", 0]),
        "5": N("ImageToMask", image=["3", 0], channel="red"),
        "6": N("BC_IsMaskEmpty", mask=["5", 0]),
        "7": N("PreviewAny", source=["6", 0]),
    }, "frequency-merge")
    check("FrequencyMerge: runs, 96 wide, base's red kept", out is not None and out["4"]["value"] == [96] and out["7"]["text"] == ["False"],
          f"{out and (out.get('4'), out.get('7'))}")
    check("FrequencyMerge: cached on the second queue", out is not None and executed == [], f"{executed}")
    out, _ = await run({
        "1": N("EmptyImage", width=96, height=64, batch_size=1, color=0),
        "2": N("EmptyImage", width=64, height=64, batch_size=1, color=0),
        "3": N("BC_FrequencyMerge", base=["1", 0], detail=["2", 0], split_sigma=3.0, detail_strength=1.0),
        "4": N("PreviewImage", images=["3", 0]),
    }, "frequency-merge-sizes")
    check("FrequencyMerge: another size stops the run", out is None)

    # SeedVR2 Framing Downscale needs SAM 3 to run; its downscale_factor validates into SeedVR2 Resize.
    framing = NODE_CLASS_MAPPINGS["BC_SeedVR2FramingDownscale"].INPUT_TYPES()["required"]
    framing_prompt = {
        "1": N("EmptyImage", width=96, height=64, batch_size=1, color=0),
        "2": N("BC_SeedVR2FramingDownscale", image=["1", 0], **{k: v[1]["default"] for k, v in framing.items() if k != "image"}),
        "3": N("BC_SeedVR2Resize", image=["1", 0], upscale_factor=2.0, downscale_factor=["2", 0], max_resolution=0, emulate_bf16=False),
        "4": N("PreviewImage", images=["3", 0]),
        "5": N("PreviewAny", source=["2", 1]),
    }
    valid = await execution.validate_prompt(str(uuid.uuid4()), framing_prompt, None)
    check("SeedVR2FramingDownscale: downscale_factor -> SeedVR2 Resize and face_fraction -> PreviewAny validate", valid[0], f"{valid[1]}")

    # SeedVR2 Chunk Size: its INT into core's Split SeedVR2 Latent, manual mode, through the DynamicCombo
    # sub-input chunking_mode.frames_per_chunk. The card is a 5090's 31.36 GiB: a 1088x1920 clip gets 41
    # frames per chunk (11 latent frames), so Split clamps a temporal_overlap of 100 to 10 latent frames.
    import comfy.model_management as mm
    with unittest.mock.patch.object(mm, "get_total_memory", lambda dev=None, torch_total_too=False: int(31.36 * 2 ** 30)):
        out, _ = await run({
            "1": N("EmptyHunyuanLatentVideo", width=1920, height=1088, length=81, batch_size=1),
            "2": N("BC_SeedVR2ChunkSize", latent=["1", 0], safety_margin=0.64),
            "3": N("SeedVR2TemporalChunk", latent=["1", 0], temporal_overlap=100, chunking_mode="manual",
                   **{"chunking_mode.frames_per_chunk": ["2", 0]}),
            "4": N("PreviewAny", source=["2", 0]),
            "5": N("PreviewAny", source=["3", 1]),
        }, "seedvr2-chunk-size")
    check("SeedVR2ChunkSize: 41 frames on a 31.36 GiB card, linked into Split SeedVR2 Latent's manual frames_per_chunk",
          out is not None and out["4"]["text"] == ["41"] and out["5"]["text"] == ["10"], f"{out and (out.get('4'), out.get('5'))}")

    # Auto Model Downloader answers NaN on purpose: whether a file exists is
    # decided on disk, not by the inputs. It has no outputs, so nothing below
    # it can be dragged along.
    out, executed = await run_twice({"1": N("BC_AutoModelDownloader", entries="[]")}, "cache-downloader")
    check("AutoModelDownloader: runs every queue by design", out is not None and executed == ["1"], f"{executed}")


async def downloader_node():
    """Auto Model Downloader queued through validate_prompt + PromptExecutor, models/ in a scratch folder and the
    transport (libs/download._fetch) a stand-in that writes the file (no network): the run downloads the missing file
    and sends the server's bcnodes.downloader event "downloaded" naming it, which every open browser's node refreshes
    on; the same prompt again finds the file there and sends none."""
    import shutil

    import folder_paths
    import server

    download = pack_module(".libs.download")
    scratch = tempfile.mkdtemp(prefix="bcnodes_models_")
    url = "https://huggingface.co/o/r/resolve/main/m.safetensors"
    prompt = {"1": N("BC_AutoModelDownloader", entries=json.dumps([{"url": url, "dir": "checkpoints"}]))}
    fetched, sent = [], []

    def fetch(url, path, on_progress=None, interrupt=None):
        fetched.append(url)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"weights")

    def send_sync(event, data, sid=None):
        if event == "bcnodes.downloader":
            sent.append(data)

    try:
        with unittest.mock.patch.object(folder_paths, "models_dir", scratch), \
                unittest.mock.patch.object(download, "_fetch", fetch), \
                unittest.mock.patch.object(server.PromptServer.instance, "send_sync", send_sync):
            out, _valid = await run(prompt, "downloader")
            check("AutoModelDownloader: a queued run downloads the missing file",
                  out is not None and out["1"]["text"] == ["0/1 present, 1 downloaded"] and fetched == [url]
                  and os.path.isfile(os.path.join(scratch, "checkpoints", "m.safetensors")), f"{out} {fetched}")
            check("AutoModelDownloader: the run tells every open browser the files it fetched",
                  sent == [{"event": "downloaded", "files": ["m.safetensors"]}], f"{sent}")
            sent.clear()
            out, _valid = await run(prompt, "downloader-again")
            check("AutoModelDownloader: a run that finds the file there downloads and sends nothing",
                  out is not None and out["1"]["text"] == ["1/1 present, 0 downloaded"] and fetched == [url]
                  and sent == [], f"{out} {fetched} {sent}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


async def cond_pipe():
    """Cond Pipe Pack -> Unpack through validate_prompt + PromptExecutor, with two test-only nodes: one makes a
    CONDITIONING, an output node keeps the one it gets. Every slot reaches its keeper as the object its maker
    returned. A slot left unlinked on Pack whose Unpack output is linked stops the keeper it feeds with
    Unpack's message (core's ExecutionBlocker: an execution_error event naming the keeper, which never runs);
    one whose Unpack output is unlinked does nothing."""
    import torch

    slots = ("positive", "negative", "cn_positive", "cn_negative")
    made, kept = {}, {}

    class MakeCond:
        """A test-only node: a CONDITIONING whose tensor holds `tag`."""
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"tag": ("INT", {"default": 0})}}

        def make(self, tag):
            made[tag] = [[torch.full((1, 2, 4), float(tag)), {}]]
            return (made[tag],)

    class KeepCond:
        """A test-only output node: keeps the CONDITIONING it gets under `name`."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"conditioning": ("CONDITIONING",), "name": ("STRING", {"default": ""})}}

        def keep(self, conditioning, name):
            kept[name] = conditioning
            return {}

    def prompt(packed, linked):
        """A maker (node i + 1, tag i + 1) linked into Pack per slot in `packed`, a keeper (node i + 21) on
        Unpack's output per slot in `linked`."""
        p = {"10": N("BC_CondPipePack", **{name: [str(i + 1), 0] for i, name in enumerate(slots) if name in packed}),
             "11": N("BC_CondPipeUnpack", pipe=["10", 0])}
        for i, name in enumerate(slots):
            if name in packed:
                p[str(i + 1)] = N("BCTest_MakeCond", tag=i + 1)
            if name in linked:
                p[str(i + 21)] = N("BCTest_KeepCond", conditioning=["11", i], name=name)
        return p

    NODE_CLASS_MAPPINGS["BCTest_MakeCond"] = MakeCond
    NODE_CLASS_MAPPINGS["BCTest_KeepCond"] = KeepCond
    try:
        out, valid = await run(prompt(slots, slots), "cond-pipe")
        check("CondPipe: Pack -> Unpack validates and executes", out is not None, f"{valid[1]}")
        check("CondPipe: every slot reaches its keeper as the object its maker returned",
              sorted(kept) == sorted(slots) and all(kept[name] is made[i + 1] for i, name in enumerate(slots)),
              f"{sorted(kept)}")
        kept.clear()
        server = Server()
        await run(prompt(("positive", "negative"), ("positive", "negative", "cn_positive")), "cond-pipe-empty",
                  {"client_id": "test"}, server)
        errors = [(data.get("node_id"), data.get("exception_message")) for event, data in server.events
                  if event == "execution_error"]
        check("CondPipe: a linked empty slot stops the node it feeds with Unpack's message; an unlinked one does nothing",
              errors == [("23", "Execution Blocked: Cond Pipe Unpack: the pipe holds no cn_positive. Link cn_positive "
                                "on Cond Pipe Pack, or unlink Cond Pipe Unpack's cn_positive output.")], f"{errors}")
        check("CondPipe: the keeper of the empty slot never runs, the others do", sorted(kept) == ["negative", "positive"],
              f"{sorted(kept)}")
    finally:
        del NODE_CLASS_MAPPINGS["BCTest_MakeCond"], NODE_CLASS_MAPPINGS["BCTest_KeepCond"]


def pack_module(suffix):
    """A pack module as ComfyUI's loader named it (the pack directory's path is the package name), imported here when
    no section run before has imported it (a section run alone)."""
    import importlib

    common = next(name for name in sys.modules if name.endswith(".nodes.common"))
    return importlib.import_module(common[:-len(".nodes.common")] + suffix)


def same(a, b):
    """Equal patch structures: tensors of one dtype and shape with every value equal, adapters of
    one type with equal fields, dicts with the same keys in the same order."""
    import torch
    from comfy.weight_adapter import WeightAdapterBase

    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, WeightAdapterBase):
        return type(a) is type(b) and same(vars(a), vars(b))
    return a == b


def unmerged(patches):
    """A patcher's patches with each of the pack's merged adapters (libs/lora_merge's Merged) replaced by the core patch
    tuples it holds, in order: what core's add_patches puts on each key for the same LoRAs."""
    merged = pack_module(".libs.lora_merge")._merged_class()
    return {key: [sub for entry in entries for sub in (entry[1].weights[0] if type(entry[1]) is merged else (entry,))]
            for key, entries in patches.items()}


def tracked_after_gc(make, connected):
    """(the model ComfyUI's record (comfy.model_management.LoadedModel) of the MODEL `make()` returns tracks once that
    MODEL is freed by the garbage collector, as an interrupted sampling leaves it: held by a reference cycle; whether
    that MODEL was a clone of `connected`). Core moves a record to the parent of a freed clone only while that parent
    lives: one clone below the model connected keeps it, a temporary clone between them dies in the same collection."""
    import comfy.model_management as mm

    out = make()
    below, record = out.parent is connected, mm.LoadedModel(out)
    cycle = [out]
    cycle.append(cycle)
    del out, cycle
    gc.collect()
    return record.model, below


# the line a merge prints for a LoRA's patches on parameters of modules with child layers, which core's load leaves out:
# lora_key_fix's distill LoRA, its three modulation patches; lora_merge's one
LEFT_OUT = ("[BCNodes] {}: {}: {} patches on parameters of modules with child layers ({}): ComfyUI 0.47.0 leaves them "
            "out (core PR #18193 would apply them; lightx2v reports its .diff_m ones have basically no effect on output)")
NON_LEAF = LEFT_OUT.format("{}", "distill.safetensors", 3, "diffusion_model.blocks.0.modulation, "
                           "diffusion_model.blocks.1.modulation, diffusion_model.head.modulation")


async def lora_key_fix():
    """Lora Loader (Key Fix) against core's own LoRA loader, on a real Wan 2.1 T2V model (2 blocks, dim
    128, random weights) built by core from a synthetic file, with two synthetic LoRA files holding the
    key patterns core leaves out: lightx2v's distill `.diff_m` (two blocks and the head, next to a plain
    LoRA pair core maps) and DiffSynth's PEFT keys without the `diffusion_model.` prefix (SVI 2.0's
    `blocks.N.<module>.lora_A.default.weight`). As they are, core loads none of those keys; renamed,
    every key; through the node each lands on its weight with the strength given.

    Power Lora Loader applies its rows through the same path: a LoRA with nothing to rename gives
    exactly the patches its code before the key fix gave (core's load_lora_for_models on the file as
    loaded, no metadata attached), and the two LoRAs above give the key-fix node's patches. Its rows go
    onto one clone of the model connected: the patches of core's loader chained row by row, and a record
    of the output that survives the garbage collector (the chain's does not)."""
    import importlib

    import comfy.lora
    import comfy.lora_convert
    import comfy.ops
    import comfy.sd
    import comfy.utils
    import folder_paths
    import torch
    from comfy.ldm.wan.model import WanModel
    from safetensors.torch import save_file

    root = tempfile.mkdtemp(prefix="bcnodes_lora_")
    for folder in ("diffusion_models", "loras"):
        os.makedirs(os.path.join(root, folder))
        folder_paths.add_model_folder_path(folder, os.path.join(root, folder))
    torch.manual_seed(0)
    net = WanModel(model_type="t2v", dim=128, ffn_dim=256, num_heads=1, num_layers=2, operations=comfy.ops.disable_weight_init)
    unet = os.path.join(root, "diffusion_models", "tiny_wan.safetensors")
    save_file({k: torch.randn(v.shape) * 0.02 for k, v in net.state_dict().items()}, unet)
    distill = {f"diffusion_model.blocks.{i}.diff_m": torch.randn(1, 6, 128) for i in range(2)}
    distill["diffusion_model.head.diff_m"] = torch.randn(1, 2, 128)
    distill["diffusion_model.blocks.0.self_attn.q.lora_down.weight"] = torch.randn(4, 128)
    distill["diffusion_model.blocks.0.self_attn.q.lora_up.weight"] = torch.randn(128, 4)
    distill["diffusion_model.blocks.0.self_attn.q.alpha"] = torch.tensor(4.0)
    peft = {}
    for i in range(2):
        peft[f"blocks.{i}.cross_attn.k.lora_A.default.weight"] = torch.randn(4, 128)
        peft[f"blocks.{i}.cross_attn.k.lora_B.default.weight"] = torch.randn(128, 4)
    save_file(distill, os.path.join(root, "loras", "distill.safetensors"))
    save_file(peft, os.path.join(root, "loras", "peft.safetensors"))

    patcher = comfy.sd.load_diffusion_model(unet)
    key_map = comfy.lora.model_lora_keys_unet(patcher.model, {})
    node_class = NODE_CLASS_MAPPINGS["BC_LoraLoaderKeyFix"]
    fix_keys = importlib.import_module(node_class.__module__.rsplit(".", 2)[0] + ".libs.lora_keys").fix_keys

    def not_loaded(lora):
        """The keys core's load_lora reports as not loaded."""
        lines = Lines()
        logging.getLogger().addHandler(lines)
        try:
            comfy.lora.load_lora(lora, key_map)
        finally:
            logging.getLogger().removeHandler(lines)
        return sorted(line.split(": ", 1)[1] for line in lines.lines if line.startswith("lora key not loaded: "))

    for name, lora, dropped in (("distill", distill, sorted(k for k in distill if k.endswith(".diff_m"))), ("peft", peft, sorted(peft))):
        fix = fix_keys(lora, key_map)
        renamed = {fix.renamed.get(k, k): v for k, v in lora.items()}
        check(f"LoraLoaderKeyFix: core leaves out the {len(dropped)} {name} keys as they are, none once renamed",
              not_loaded(lora) == dropped and not_loaded(renamed) == [] and sorted(fix.renamed) == dropped and fix.unmapped == [],
              f"{not_loaded(lora)} {not_loaded(renamed)} {fix}")

    node = node_class()
    (patched,) = node.load(patcher, "distill.safetensors", 0.5)
    (patched,) = node.load(patched, "peft.safetensors", 0.5)

    def base(key):
        return comfy.utils.get_attr(patcher.model, key).float()

    def merged(key):
        """The weight core's calculate_weight makes from the base weight and the patches on `key`."""
        return comfy.lora.calculate_weight(patched.patches[key], base(key).clone(), key)

    blocks = ("diffusion_model.blocks.0", "diffusion_model.blocks.1")
    check("LoraLoaderKeyFix: patches on every modulation, the plain pair's weight and both k weights",
          set(patched.patches) == {f"{b}.modulation" for b in blocks} | {f"{b}.cross_attn.k.weight" for b in blocks}
          | {"diffusion_model.head.modulation", "diffusion_model.blocks.0.self_attn.q.weight"}, f"{sorted(patched.patches)}")
    check("LoraLoaderKeyFix: a modulation's patch makes the base + 0.5 x its .diff_m in core's calculate_weight (blocks "
          "and head; ComfyUI 0.47.0's load leaves it out: lora_merge)",
          all(torch.allclose(merged(f"{b}.modulation"), base(f"{b}.modulation") + 0.5 * distill[f"{b}.diff_m"], atol=1e-6)
              for b in blocks + ("diffusion_model.head",)))
    check("LoraLoaderKeyFix: a PEFT k weight is the base + 0.5 x B @ A",
          all(torch.allclose(merged(f"diffusion_model.blocks.{i}.cross_attn.k.weight"),
                             base(f"diffusion_model.blocks.{i}.cross_attn.k.weight")
                             + 0.5 * peft[f"blocks.{i}.cross_attn.k.lora_B.default.weight"] @ peft[f"blocks.{i}.cross_attn.k.lora_A.default.weight"],
                             atol=1e-5) for i in range(2)))

    # A LoRA core loads whole as it is (Wan Fun's lora_unet__ keys, which core's conversion renames, a
    # PEFT pair, a .diff and a .diff_b), saved with metadata. Before the key fix Power Lora Loader
    # handed core the loaded file and no metadata; its patches now are exactly those.
    head, head_bias = base("diffusion_model.head.head.weight"), base("diffusion_model.head.head.bias")
    clean = {
        "lora_unet__blocks_0_cross_attn_k.lora_down.weight": torch.randn(4, 128),
        "lora_unet__blocks_0_cross_attn_k.lora_up.weight": torch.randn(128, 4),
        "lora_unet__blocks_0_cross_attn_k.alpha": torch.tensor(2.0),
        "diffusion_model.blocks.1.self_attn.q.lora_A.weight": torch.randn(4, 128),
        "diffusion_model.blocks.1.self_attn.q.lora_B.weight": torch.randn(128, 4),
        "diffusion_model.head.head.diff": torch.randn(head.shape),
        "diffusion_model.head.head.diff_b": torch.randn(head_bias.shape),
    }
    clean_path = os.path.join(root, "loras", "clean.safetensors")
    save_file(clean, clean_path, metadata={"ss_network_dim": "4"})
    check("PowerLoraLoader: core loads every key of the clean LoRA as it is, nothing to rename",
          not_loaded(comfy.lora_convert.convert_lora(dict(clean))) == [] and fix_keys(comfy.lora_convert.convert_lora(dict(clean)), key_map).renamed == {})
    before, _ = comfy.sd.load_lora_for_models(patcher, None, comfy.utils.load_torch_file(clean_path, safe_load=True), 0.5, 0)
    power = NODE_CLASS_MAPPINGS["BC_PowerLoraLoader"]()
    (after,), printed = logged(lambda: power.load_loras(model=patcher, lora_1={"on": True, "lora": "clean.safetensors", "strength": 0.5}))
    check("PowerLoraLoader: a LoRA with nothing to rename gives the patches of the code before the key fix (each key's in "
          "one merged adapter), no metadata, no line",
          len(before.patches) == 4 and same(before.patches, unmerged(after.patches)) and "lora_metadata" not in after.attachments
          and before.attachments.keys() == after.attachments.keys() and not any("Power Lora Loader" in line for line in printed),
          f"{sorted(before.patches)} {sorted(after.patches)} {list(after.attachments)} {printed}")
    (keyfix_clean,) = node.load(patcher, "clean.safetensors", 0.5)
    check("LoraLoaderKeyFix: the same patches for the clean LoRA, with the file's metadata attached",
          same(before.patches, unmerged(keyfix_clean.patches)) and keyfix_clean.get_attachment("lora_metadata") == {"ss_network_dim": "4"})

    # The two LoRAs core loads in part, as two rows: the key-fix node's patches, one line per row.
    (power_fixed,), printed = logged(lambda: power.load_loras(model=patcher, lora_1={"on": True, "lora": "distill.safetensors", "strength": 0.5},
                                                              lora_2={"on": True, "lora": "peft.safetensors", "strength": 0.5}))
    check("PowerLoraLoader: the .diff_m and prefix-less PEFT rows renamed and patched, the key-fix node's patches",
          same(power_fixed.patches, patched.patches), f"{sorted(power_fixed.patches)}")
    check("PowerLoraLoader: one console line per row with renames, one for the modulation patches ComfyUI 0.47.0's load "
          "leaves out, no key left out by core's LoRA loader",
          [line for line in printed if line.startswith("[BCNodes] Power Lora Loader")]
          == ["[BCNodes] Power Lora Loader: distill.safetensors: 6 keys, 3 renamed (3 .diff_m -> .modulation.diff, "
              "0 given the diffusion_model. prefix), 0 match no module of this model", NON_LEAF.format("Power Lora Loader"),
              "[BCNodes] Power Lora Loader: peft.safetensors: 4 keys, 4 renamed (0 .diff_m -> .modulation.diff, "
              "4 given the diffusion_model. prefix), 0 match no module of this model"]
          and not any(line.startswith("lora key not loaded") for line in printed), f"{printed}")

    # Every row goes onto one clone of the model connected. Its patches are those of core's own loader chained row by
    # row (one load_lora_for_models per row on the previous row's clone, the node's structure before): each key's
    # patches in row order with their strengths, so the same merged weights; and ComfyUI's record of the output
    # survives the garbage collector freeing it, where the chain's temporary row clone dies with it.
    def chained():
        last = patcher
        for name in ("distill", "peft"):
            lora = comfy.lora_convert.convert_lora(comfy.utils.load_torch_file(os.path.join(root, "loras", f"{name}.safetensors"), safe_load=True))
            renamed = fix_keys(lora, key_map).renamed
            last = comfy.sd.load_lora_for_models(last, None, {renamed.get(k, k): v for k, v in lora.items()}, 0.5, 0)[0]
        return last

    chain = chained()
    check("PowerLoraLoader: the rows on one clone give the patches of core's loader chained row by row (each key's patches in "
          "row order, the strengths, in one merged adapter) and the same merged weights, bit for bit",
          same(chain.patches, unmerged(power_fixed.patches)) and all(
              torch.equal(comfy.lora.calculate_weight(chain.patches[k], base(k).clone(), k),
                          comfy.lora.calculate_weight(power_fixed.patches[k], base(k).clone(), k)) for k in chain.patches),
          f"{sorted(chain.patches)} {sorted(power_fixed.patches)}")
    del chain
    rows = {"lora_1": {"on": True, "lora": "distill.safetensors", "strength": 0.5}, "lora_2": {"on": True, "lora": "peft.safetensors", "strength": 0.5}}
    tracked, below = tracked_after_gc(lambda: power.load_loras(model=patcher, **rows)[0], patcher)
    check("PowerLoraLoader: two rows, one clone below the model connected; ComfyUI's record of it follows it there when the "
          "garbage collector frees it", below and tracked is patcher, f"{below} {tracked}")
    tracked, below = tracked_after_gc(chained, patcher)
    check("PowerLoraLoader, control: core's loader chained row by row loses the record", not below and tracked is None,
          f"{below} {tracked}")

    # Through the executor: core's UNETLoader, then two key-fix loaders chained; the console lines
    # count the renames, core reports no key left out, and the second queue is served from the cache.
    lines = Lines()
    root_logger = logging.getLogger()
    level = root_logger.level
    root_logger.addHandler(lines)
    root_logger.setLevel(logging.INFO)
    try:
        out, executed = await run_twice({
            "1": N("UNETLoader", unet_name="tiny_wan.safetensors", weight_dtype="default"),
            "2": N("BC_LoraLoaderKeyFix", model=["1", 0], lora_name="distill.safetensors", strength=1.0),
            "3": N("BC_LoraLoaderKeyFix", model=["2", 0], lora_name="peft.safetensors", strength=1.0),
            "4": N("PreviewAny", source=["3", 0]),
        }, "lora-key-fix")
    finally:
        root_logger.removeHandler(lines)
        root_logger.setLevel(level)
    ours = [line for line in lines.lines if line.startswith("[BCNodes] Lora Loader (Key Fix)")]
    check("LoraLoaderKeyFix: UNETLoader -> two loaders validates, runs, and is cached on the second queue",
          out is not None and executed == [], f"{executed}")
    check("LoraLoaderKeyFix: one console line per LoRA with its renames, nothing left out by core",
          ours == ["[BCNodes] Lora Loader (Key Fix): distill.safetensors: 6 keys, 3 renamed (3 .diff_m -> .modulation.diff, "
                   "0 given the diffusion_model. prefix), 0 match no module of this model",
                   NON_LEAF.format("Lora Loader (Key Fix)"),
                   "[BCNodes] Lora Loader (Key Fix): peft.safetensors: 4 keys, 4 renamed (0 .diff_m -> .modulation.diff, "
                   "4 given the diffusion_model. prefix), 0 match no module of this model"]
          and not any(line.startswith("lora key not loaded") for line in lines.lines), f"{lines.lines}")

    # Both Power Lora Loaders with nothing on model (an optional input) and no row: ComfyUI runs the node because its
    # output is used, and the node stops with its message instead of handing the next node None.
    for key, name in (("BC_PowerLoraLoader", "Power Lora Loader"), ("BC_QuantizedPowerLoraLoader", "Quantized Power Lora Loader")):
        server = Server()
        await run({"1": N(key), "2": N("PreviewAny", source=["1", 0])}, f"power-no-model-{key}", {"client_id": "test"}, server)
        errors = [(data.get("node_id"), data.get("exception_message", "").strip()) for event, data in server.events
                  if event == "execution_error"]
        check(f"{name}: nothing on model stops the node with its message through the executor",
              errors == [("1", f"{name}: the model input got no MODEL: it is not connected, or the node feeding it gave "
                                "none.")], f"{errors}")


async def quantized_lora():
    """Quantized Lora Loader and Quantized Power Lora Loader on a tiny real Z-Image (tiny_zimage: core's ZImage config,
    Lumina 2 NextDiT) with diffusers-named LoRAs: to_q / to_k / to_v, which core's key map points at slices of the
    fused attention.qkv weight, to_out.0 on the plain out Linear, and a .diff on attention_norm1 (not an adapter).

    Core's bypass loader (comfy.sd.load_bypass_lora_for_models, 0.44.0) drops the three slice keys. Through the node
    every adapter runs beside its weight: injected, qkv and out give what their weights with the LoRA merged give
    (each slice its own LoRA), the .diff is a merged patch, no weight changes, and an eject gives the base outputs back
    exactly, twice over; the adapters' device copies are dropped on eject. A second loader on the first's output adds
    its LoRA to the same slice (both apply), the first loader's model keeps its own LoRA only, and Quantized Power Lora
    Loader's two rows give the chained loaders' outputs, on one clone of the model connected (the clone-per-row chain's
    adapters, patches and outputs bit for bit; a record of the output that survives the garbage collector). ComfyUI's model management switches between them
    (load_models_gpu detaches the loaded clone and injects the one it loads). An adapter with its own forward
    (GLoRA-like: it shifts the input) changes its slice only.

    The tiny model runs on the CPU, so core's compute device is the CPU here: core's bypass hook puts the adapter weights
    on comfy.model_management.get_torch_device() (as the bypass test of Comfy-Org/ComfyUI PR #17247 does)."""
    import comfy.model_management
    import torch

    with unittest.mock.patch.object(comfy.model_management, "get_torch_device", lambda: torch.device("cpu")):
        quantized_lora_checks()


def quantized_lora_checks():
    """quantized_lora's checks, on the CPU."""
    import importlib

    import comfy.lora
    import comfy.lora_convert
    import comfy.model_management
    import comfy.patcher_extension
    import comfy.sd
    import comfy.utils
    import folder_paths
    import torch
    import torch.nn.functional as F
    from comfy.weight_adapter import WeightAdapterBase
    from safetensors.torch import save_file

    root = tempfile.mkdtemp(prefix="bcnodes_qlora_")
    os.makedirs(os.path.join(root, "loras"))
    folder_paths.add_model_folder_path("loras", os.path.join(root, "loras"))
    patcher = tiny_zimage()
    attention = patcher.model.diffusion_model.layers[0].attention
    qkv, out = attention.qkv, attention.out
    dim = out.weight.shape[0]
    prefix = "diffusion_model.layers.0.attention"
    generator = torch.Generator().manual_seed(3)

    def pairs(names):
        """A LoRA pair (down, up) per module, x 0.1; to_k with an alpha of 2 (scale 2 / rank 4)."""
        lora = {}
        for name in names:
            lora[f"{prefix}.{name}.lora_A.weight"] = torch.randn(4, dim, generator=generator) * 0.1
            lora[f"{prefix}.{name}.lora_B.weight"] = torch.randn(dim, 4, generator=generator) * 0.1
        if "to_k" in names:
            lora[f"{prefix}.to_k.alpha"] = torch.tensor(2.0)
        return lora

    first = pairs(("to_q", "to_k", "to_v", "to_out.0"))
    first["diffusion_model.layers.0.attention_norm1.diff"] = torch.randn(dim, generator=generator) * 0.1
    second = pairs(("to_q",))
    save_file(first, os.path.join(root, "loras", "zimage_qkv.safetensors"))
    save_file(second, os.path.join(root, "loras", "zimage_q.safetensors"))

    def delta(lora, name, strength):
        down, up = lora[f"{prefix}.{name}.lora_A.weight"], lora[f"{prefix}.{name}.lora_B.weight"]
        alpha = lora.get(f"{prefix}.{name}.alpha")
        return strength * (alpha.item() / down.shape[0] if alpha is not None else 1.0) * up @ down

    x = torch.randn(2, 5, dim, generator=generator)
    base_qkv, base_out = qkv(x), out(x)
    weights = qkv.weight.clone(), out.weight.clone()
    one_qkv = F.linear(x, qkv.weight + torch.cat([delta(first, p, 0.7) for p in ("to_q", "to_k", "to_v")]))
    one_out = F.linear(x, out.weight + delta(first, "to_out.0", 0.7), out.bias)
    two_qkv = F.linear(x, qkv.weight + torch.cat([delta(first, "to_q", 0.7) + delta(second, "to_q", 0.5),
                                                  delta(first, "to_k", 0.7), delta(first, "to_v", 0.7)]))

    def injected(model, module):
        """`module`'s output on x with `model` injected, then ejected."""
        model.inject_model()
        try:
            return module(x)
        finally:
            model.eject_model()

    def base_back():
        return torch.equal(qkv(x), base_qkv) and torch.equal(out(x), base_out)

    _, printed = logged(lambda: comfy.sd.load_bypass_lora_for_models(patcher, None, dict(first), 0.7, 0))
    dropped = [line for line in printed if line.startswith("[BypassLoRA] Adapter key not in model state_dict")]
    check("QuantizedLoraLoader: core's bypass loader drops the three q / k / v slice keys", len(dropped) == 3, f"{printed}")

    loader = NODE_CLASS_MAPPINGS["BC_QuantizedLoraLoader"]()
    (one,), printed = logged(lambda: loader.load(patcher, "zimage_qkv.safetensors", 0.7))
    check("QuantizedLoraLoader: four adapters beside their weights, three on qkv slices, the norm's .diff merged and named",
          set(one.patches) == {"diffusion_model.layers.0.attention_norm1.weight"}
          and printed[-1] == "[BCNodes] Quantized Lora Loader: zimage_qkv.safetensors: 4 patches beside their layers "
                             "(3 on a slice of a fused weight), 1 merged (not on a Linear or conv layer): "
                             "diffusion_model.layers.0.attention_norm1.weight"
          and not any("not loaded" in line.lower() for line in printed), f"{sorted(one.patches)} {printed}")
    cycles = []
    for _ in range(2):
        cycles.append(torch.allclose(injected(one, qkv), one_qkv, atol=1e-5) and torch.allclose(injected(one, out), one_out, atol=1e-5)
                      and base_back())
    check("QuantizedLoraLoader: injected, each qkv slice and out give their merged weights' outputs; ejected, the base ones "
          "exactly (twice); no weight changed",
          cycles == [True, True] and torch.equal(qkv.weight, weights[0]) and torch.equal(out.weight, weights[1]), f"{cycles}")

    bypass = one.get_injections("bc_bypass_lora")[0]
    stored = [a.adapter.weights for a in bypass.adapters]
    one.inject_model()
    copies = [h.adapter for h in bypass.hooks]
    one.eject_model()
    check("QuantizedLoraLoader: each hook runs its own copy of its adapter, made on inject and dropped on eject; the "
          "shared adapters never change; a constant row needs no APPLY_MODEL wrapper",
          len(copies) == 4 and all(c is not a.adapter for c, a in zip(copies, bypass.adapters)) and bypass.hooks == []
          and all(a.adapter.weights is s for a, s in zip(bypass.adapters, stored))
          and not one.get_wrappers(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "bc_bypass_lora"))

    (two,), _ = logged(lambda: loader.load(one, "zimage_q.safetensors", 0.5))
    check("QuantizedLoraLoader: chained, both LoRAs on the q slice and the first's k / v / out; the first loader's model "
          "keeps its own LoRA only",
          torch.allclose(injected(two, qkv), two_qkv, atol=1e-5) and torch.allclose(injected(two, out), one_out, atol=1e-5)
          and base_back() and torch.allclose(injected(one, qkv), one_qkv, atol=1e-5) and base_back())

    power = NODE_CLASS_MAPPINGS["BC_QuantizedPowerLoraLoader"]()
    (rows,), printed = logged(lambda: power.load_loras(model=patcher, lora_1={"on": True, "lora": "zimage_qkv.safetensors", "strength": 0.7},
                                                       lora_2={"on": True, "lora": "zimage_q.safetensors", "strength": 0.5}))
    check("QuantizedPowerLoraLoader: two rows give the chained loaders' outputs; a console line only for the row that "
          "merges a patch (its norm's .diff), naming it",
          torch.allclose(injected(rows, qkv), two_qkv, atol=1e-5) and torch.allclose(injected(rows, out), one_out, atol=1e-5)
          and base_back() and [line for line in printed if line.startswith("[BCNodes]")]
          == ["[BCNodes] Quantized Power Lora Loader: zimage_qkv.safetensors: 4 patches beside their layers (3 on a slice "
              "of a fused weight), 1 merged (not on a Linear or conv layer): diffusion_model.layers.0.attention_norm1.weight"],
          f"{printed}")

    # The two rows go onto one clone of the model connected: the adapters, merged patches and outputs of the structure
    # before (a clone per row, each row's adapters added onto the previous row's clone), and a record of the output that
    # survives the garbage collector freeing it, where the chain's temporary row clone dies with it.
    pkg = type(loader).__module__.rsplit(".", 2)[0]
    lib, fix_keys = importlib.import_module(pkg + ".libs.bypass_lora"), importlib.import_module(pkg + ".libs.lora_keys").fix_keys
    key_map = comfy.lora.model_lora_keys_unet(patcher.model, {})

    def chained():
        last = patcher
        for name, strength in (("zimage_qkv", 0.7), ("zimage_q", 0.5)):
            lora = comfy.lora_convert.convert_lora(comfy.utils.load_torch_file(os.path.join(root, "loras", f"{name}.safetensors"),
                                                                               safe_load=True))
            renamed = fix_keys(lora, key_map).renamed
            last = last.clone()
            lib.add_bypass(last, comfy.lora.load_lora({renamed.get(k, k): v for k, v in lora.items()}, key_map),
                           lib.Row("chain", name, strength))
        return last

    chain = chained()
    outputs = [torch.equal(injected(rows, m), injected(chain, m)) for m in (qkv, out)]
    # compared once both were injected: core's hook sets fields on an adapter at its first inject
    held, chain_held = rows.get_injections("bc_bypass_lora")[0].adapters, chain.get_injections("bc_bypass_lora")[0].adapters
    adapters = len(held) == len(chain_held) == 5 and all(
        a.module is b.module and (a.row.strength, a.offset) == (b.row.strength, b.offset) and same(a.adapter, b.adapter)
        for a, b in zip(held, chain_held))
    check("QuantizedPowerLoraLoader: the rows on one clone give the clone-per-row chain's adapters (module, strength, slice, "
          "weights, in row order), its merged patches and its outputs, bit for bit",
          adapters and same(rows.patches, chain.patches) and outputs == [True, True] and base_back(),
          f"adapters {adapters} ({len(held)}, {len(chain_held)}), patches {same(rows.patches, chain.patches)}, outputs {outputs}")
    del chain
    power_rows = {"lora_1": {"on": True, "lora": "zimage_qkv.safetensors", "strength": 0.7},
                  "lora_2": {"on": True, "lora": "zimage_q.safetensors", "strength": 0.5}}
    tracked, below = tracked_after_gc(lambda: power.load_loras(model=patcher, **power_rows)[0], patcher)
    check("QuantizedPowerLoraLoader: two rows, one clone below the model connected; ComfyUI's record of it follows it there "
          "when the garbage collector frees it", below and tracked is patcher, f"{below} {tracked}")
    tracked, below = tracked_after_gc(chained, patcher)
    check("QuantizedPowerLoraLoader, control: a clone per row loses the record", not below and tracked is None, f"{below} {tracked}")

    mm = comfy.model_management
    try:
        mm.load_models_gpu([two])
        loaded_two = qkv(x)
        mm.load_models_gpu([patcher])
        loaded_base = qkv(x)
        mm.load_models_gpu([one])
        loaded_one = qkv(x)
    finally:
        mm.unload_all_models()
    check("QuantizedLoraLoader: load_models_gpu switches the LoRA stacks of one model (two -> base -> one -> unloaded)",
          torch.allclose(loaded_two, two_qkv, atol=1e-5) and torch.equal(loaded_base, base_qkv)
          and torch.allclose(loaded_one, one_qkv, atol=1e-5) and base_back())

    class Shift(WeightAdapterBase):
        """An adapter with its own bypass forward that changes the module's input, as GLoRA does: f(x + a) + b."""

        def __init__(self, a, b):
            self.loaded_keys, self.weights, self.a, self.b = set(), [], a, b

        def bypass_forward(self, org_forward, x, *args, **kwargs):
            return org_forward(x + self.a, *args, **kwargs) + self.b

    a, b = torch.randn(dim, generator=generator), torch.randn(dim, generator=generator)
    shifted = patcher.clone()
    lib.add_bypass(shifted, {("diffusion_model.layers.0.attention.qkv.weight", (0, dim, dim)): Shift(a, b)},
                   lib.Row("test", "shift"))
    expected = base_qkv.clone()
    expected[..., dim:2 * dim] = F.linear(x + a, qkv.weight[dim:2 * dim]) + b
    check("QuantizedLoraLoader: an adapter with its own forward (GLoRA-like) on the k slice changes that slice only",
          torch.allclose(injected(shifted, qkv), expected, atol=1e-5) and base_back())

    # a constant row runs a Linear's .diff and bias difference beside it (no weight patch), as merging them at the
    # strength would give
    ada = patcher.model.diffusion_model.layers[0].adaLN_modulation[0]  # a Linear with a bias
    ada_key = "diffusion_model.layers.0.adaLN_modulation.0"
    diff = torch.randn(ada.weight.shape, generator=generator) * 0.01
    diff_b = torch.randn(ada.bias.shape, generator=generator) * 0.1
    signal = torch.randn(2, ada.weight.shape[1], generator=generator)
    beside = patcher.clone()
    applied = lib.add_bypass(beside, {f"{ada_key}.weight": ("diff", (diff,)), f"{ada_key}.bias": ("diff", (diff_b,))},
                             lib.Row("Test", "diffs", 0.7))
    beside.inject_model()
    try:
        ran = ada(signal)
    finally:
        beside.eject_model()
    check("QuantizedLoraLoader: a constant row's .diff and bias difference on a Linear run beside it (no weight patch), "
          "as merged at its strength; ejected, the base output",
          (applied.bypass, applied.merged, applied.missed) == (2, [], []) and beside.patches == {}
          and torch.allclose(ran, F.linear(signal, ada.weight + 0.7 * diff, ada.bias + 0.7 * diff_b), atol=1e-5)
          and torch.equal(ada(signal), F.linear(signal, ada.weight, ada.bias)), f"{applied}")

    # a DoRA file: bypass mode has no weight to take its magnitude from, so the node stops before applying anything
    dora = pairs(("to_out.0",))
    dora[f"{prefix}.to_out.0.dora_scale"] = torch.ones(dim, 1)
    save_file(dora, os.path.join(root, "loras", "zimage_dora.safetensors"))
    try:
        loader.load(patcher, "zimage_dora.safetensors", 1.0)
        refused = None
    except ValueError as e:
        refused = str(e)
    check("QuantizedLoraLoader: a DoRA file is an error naming it and the loaders that merge it",
          refused == "Quantized Lora Loader: zimage_dora.safetensors is a DoRA (1 modules carry a magnitude, .dora_scale), "
                     "which bypass mode cannot apply: it has no weight to take the magnitude from. Load it with a loader "
                     "that merges it: Lora Loader (Key Fix), Power Lora Loader, or Scheduled Lora Loader at a constant "
                     "strength.", f"{refused}")


async def scheduled_lora():
    """Scheduled Lora Loader and Scheduled Lora Stack on the bypass engine (libs/bypass_lora.py), on a tiny real Z-Image
    with diffusers-named LoRAs (to_q / to_k / to_v on slices of the fused attention.qkv, to_out.0 with a .diff on its
    Linear, so a scheduled row runs a difference beside its module too).

    The engine, a model call at a time (its APPLY_MODEL wrapper publishing the strengths): a scheduled row at the
    call's strength gives what the LoRA merged at that strength gives (each slice and the difference); at strength 0
    the base outputs exactly; an uncond factor scales the uncond chunk of the batch only; run outside a model call, an
    error; a scheduled row with a patch that cannot run beside its weight (a norm's .diff) or an adapter with its own
    forward is refused, naming the key; a .diff beside a quantized model's Linear (core's mixed-precision layer, not a
    torch.nn.Linear) runs.

    Through ComfyUI's executor: Scheduled Lora Loader at early 0.7 / mid 0 / late 0 with the boundary between steps 2
    and 3 of a 4-step euler run gives, in one KSampler, what two KSamplerAdvanced runs give (steps 0-2 with the LoRA
    merged at 0.7 by Lora Loader (Key Fix), steps 2-4 without it); the run prints the LoRA's strength at each step. A
    constant strength is the merged LoRA exactly (Lora Loader (Key Fix)). The stack with one slot gives the loader's
    latent exactly; with every slot None or at 0 it is the model connected."""
    import comfy.model_management
    import torch

    try:
        with unittest.mock.patch.object(comfy.model_management, "get_torch_device", lambda: torch.device("cpu")):
            await scheduled_lora_checks()
    finally:
        drop_test_nodes()


async def scheduled_lora_checks():
    """scheduled_lora's checks, on the CPU."""
    import importlib

    import comfy.lora
    import comfy.lora_convert
    import comfy.ops
    import comfy.patcher_extension
    import comfy.samplers
    import comfy.utils
    import folder_paths
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file

    root = tempfile.mkdtemp(prefix="bcnodes_slora_")
    os.makedirs(os.path.join(root, "loras"))
    folder_paths.add_model_folder_path("loras", os.path.join(root, "loras"))
    patcher = tiny_zimage()
    attention = patcher.model.diffusion_model.layers[0].attention
    qkv, out = attention.qkv, attention.out
    dim = out.weight.shape[0]
    prefix = "diffusion_model.layers.0.attention"
    generator = torch.Generator().manual_seed(4)
    lora = {}
    for name in ("to_q", "to_k", "to_v", "to_out.0"):
        lora[f"{prefix}.{name}.lora_A.weight"] = torch.randn(4, dim, generator=generator) * 0.1
        lora[f"{prefix}.{name}.lora_B.weight"] = torch.randn(dim, 4, generator=generator) * 0.1
    lora[f"{prefix}.out.diff"] = torch.randn(dim, dim, generator=generator) * 0.01
    save_file(lora, os.path.join(root, "loras", "zimage_sched.safetensors"))
    norm = {**lora, "diffusion_model.layers.0.attention_norm1.diff": torch.randn(dim, generator=generator) * 0.1}

    pkg = NODE_CLASS_MAPPINGS["BC_ScheduledLoraLoader"].__module__.rsplit(".", 2)[0]
    lib, fix_keys = importlib.import_module(pkg + ".libs.bypass_lora"), importlib.import_module(pkg + ".libs.lora_keys").fix_keys
    key_map = comfy.lora.model_lora_keys_unet(patcher.model, {})

    def patches_of(tensors):
        converted = comfy.lora_convert.convert_lora(dict(tensors))
        renamed = fix_keys(converted, key_map).renamed
        return comfy.lora.load_lora({renamed.get(k, k): v for k, v in converted.items()}, key_map)

    x = torch.randn(2, 5, dim, generator=generator)
    base_qkv, base_out = qkv(x), out(x)
    def at(strength):
        """qkv and out on x with the LoRA merged at `strength`: core's calculate_weight in float32 (patch_model merges
        in lora_compute_dtype, half precision on the CPU)."""
        m = patcher.clone()
        m.add_patches(patches_of(lora), strength)
        weights = {key: comfy.lora.calculate_weight(m.patches[key], comfy.utils.get_attr(patcher.model, key).detach().clone(),
                                                     key, intermediate_dtype=torch.float32) for key in m.patches}
        return (F.linear(x, weights[f"{prefix}.qkv.weight"], qkv.bias),
                F.linear(x, weights[f"{prefix}.out.weight"], out.bias))

    def called(model, sigma, chunks=(0,), inputs=None):
        """qkv and out on `inputs` (default x) inside one model call at `sigma` on x (the APPLY_MODEL wrapper
        publishing the strengths)."""
        wrapper = model.get_wrappers(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "bc_bypass_lora")[0]
        inputs = x if inputs is None else inputs
        model.inject_model()
        try:
            return wrapper(lambda *a, **k: (qkv(inputs), out(inputs)), x, torch.tensor([sigma] * x.shape[0]),
                           transformer_options={"cond_or_uncond": list(chunks)})
        finally:
            model.eject_model()

    scheduled = patcher.clone()
    row = lib.Row("Test", "sched", 0.0, schedule=lambda sigma, run: 0.7 if sigma >= 0.5 else 0.0)
    lib.add_bypass(scheduled, patches_of(lora), row)
    q7, o7 = at(0.7)
    (q_on, o_on), (q_off, o_off) = called(scheduled, 0.8), called(scheduled, 0.2)
    check("ScheduledLora engine: a scheduled row at the call's strength gives the LoRA merged at it (q / k / v slices and "
          "the .diff beside its Linear); at 0 the base outputs exactly",
          torch.allclose(q_on, q7, atol=1e-5) and torch.allclose(o_on, o7, atol=1e-5) and torch.equal(q_off, base_qkv)
          and torch.equal(o_off, base_out), f"{(q_on - q7).abs().max()} {(o_on - o7).abs().max()}")
    halved = patcher.clone()
    lib.add_bypass(halved, patches_of(lora), lib.Row("Test", "uncond", 0.7, uncond_factor=0.5))
    (q_mix, _), (q35, _) = called(halved, 0.5, chunks=(0, 1)), at(0.35)
    check("ScheduledLora engine: an uncond factor scales the uncond chunk only",
          torch.allclose(q_mix[0], q7[0], atol=1e-5) and torch.allclose(q_mix[1], q35[1], atol=1e-5))
    folded = torch.cat([x[:1].expand(3, -1, -1), x[1:].expand(3, -1, -1)])  # (2, 3, 5, dim) folded batch-major
    (q_fold, _), (q_odd, _) = called(halved, 0.5, chunks=(0, 1), inputs=folded), (None, None)
    try:
        called(halved, 0.5, chunks=(0, 1), inputs=x[:1].expand(3, -1, -1))
    except RuntimeError as e:
        q_odd = str(e)
    check("ScheduledLora engine: a module input folding k rows into each batch item (Krea 2's text fusion) gets each "
          "item's strength on its k rows; rows that are no multiple of the batch are an error",
          torch.allclose(q_fold[:3], q7[0].expand(3, -1, -1), atol=1e-5)
          and torch.allclose(q_fold[3:], q35[1].expand(3, -1, -1), atol=1e-5)
          and q_odd == "a module output of 3 rows for a strength per chunk of a batch of 2: uncond_factor needs "
                       "module inputs with the batch first (or folded into the first dimension, batch-major).", f"{q_odd}")
    scheduled.inject_model()
    try:
        outside = qkv(x)
        outside = "ran"
    except RuntimeError as e:
        outside = str(e)
    finally:
        scheduled.eject_model()
    check("ScheduledLora engine: a scheduled row run outside a model call is an error",
          outside == "Test: sched ran outside a sampler's model call, where its strength is not known.", outside)
    refused = []
    for patches in (patches_of(norm),):
        try:
            lib.add_bypass(patcher.clone(), patches, row)
        except ValueError as e:
            refused.append(str(e))
    norm_class = type(patcher.model.diffusion_model.layers[0].attention_norm1).__name__
    check("ScheduledLora engine: a norm's .diff cannot run beside its layer: refused, naming the key and the layer",
          refused == [f"Test: sched: the difference on a {norm_class} at diffusion_model.layers.0.attention_norm1.weight "
                      "cannot run beside its layer, so its strength cannot change during a run: load the LoRA with a "
                      "constant strength."],
          f"{refused}")
    # a quantized model's Linear: core's mixed-precision layer is a torch.nn.Module named Linear, not a torch.nn.Linear
    mixed = comfy.ops.mixed_precision_ops({}, torch.float32).Linear(dim, dim, bias=False)  # out has no bias
    mixed.load_state_dict({"weight": out.weight.detach().clone()})
    diff = torch.randn(dim, dim, generator=generator) * 0.01
    attention.out = mixed
    try:
        quantized = patcher.clone()
        lib.add_bypass(quantized, {f"{prefix}.out.weight": ("diff", (diff,))}, row)
        wrapper = quantized.get_wrappers(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "bc_bypass_lora")[0]
        quantized.inject_model()
        try:
            mixed_on = wrapper(lambda *a, **k: mixed(x), x, torch.tensor([0.8] * x.shape[0]),
                               transformer_options={"cond_or_uncond": [0]})
        finally:
            quantized.eject_model()
    finally:
        attention.out = out
    check("ScheduledLora engine: a .diff beside a quantized model's Linear (core's mixed-precision layer) runs, as the "
          "difference merged at the call's strength",
          torch.allclose(mixed_on, F.linear(x, out.weight + 0.7 * diff), atol=1e-5))

    # through ComfyUI's executor
    sampling = patcher.get_model_object("model_sampling")
    sigmas = comfy.samplers.calculate_sigmas(sampling, "simple", 4).tolist()
    boundary = (sigmas[1] + sigmas[2]) / 2
    caption = torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(1))
    kept = {}
    base = dype_test_nodes(patcher, caption, StandInVAE(frames=False), kept)
    latent = {"4": N("EmptySD3LatentImage", width=64, height=64, batch_size=1)}

    def sampler(model, tag):
        return {"5": N("KSampler", model=model, seed=3, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple",
                       positive=["2", 0], negative=["2", 0], latent_image=["4", 0], denoise=1.0),
                "k": N("BCTest_DKeep", tag=tag, latent=["5", 0])}

    def loader(early, mid, late, block_weights=""):
        return N("BC_ScheduledLoraLoader", model=["1", 0], lora_name="zimage_sched.safetensors", strength_early=early,
                 strength_mid=mid, strength_late=late, uncond_factor=1.0, sigma_early_end=boundary, sigma_late_start=0.0,
                 blend=0.0, block_weights=block_weights)

    def advanced(model, latent_in, start, end, noise, leftover):
        return N("KSamplerAdvanced", model=model, add_noise="enable" if noise else "disable", noise_seed=3, steps=4,
                 cfg=1.0, sampler_name="euler", scheduler="simple", positive=["2", 0], negative=["2", 0],
                 latent_image=latent_in, start_at_step=start, end_at_step=end,
                 return_with_leftover_noise="enable" if leftover else "disable")

    lines, root_logger = Lines(), logging.getLogger()
    level = root_logger.level
    root_logger.addHandler(lines)
    root_logger.setLevel(logging.INFO)
    try:
        await run({**base, **latent, "s": loader(0.7, 0.0, 0.0), **sampler(["s", 0], "scheduled")}, "slora-scheduled")
        printed = [line for line in lines.lines if "strength at steps" in line]
        await run({**base, **latent, "m": N("BC_LoraLoaderKeyFix", model=["1", 0], lora_name="zimage_sched.safetensors",
                                            strength=0.7),
                   "a": advanced(["m", 0], ["4", 0], 0, 2, True, True), "b": advanced(["1", 0], ["a", 0], 2, 10000, False, False),
                   "k": N("BCTest_DKeep", tag="split", latent=["b", 0])}, "slora-split")
        await run({**base, **latent, "s": loader(0.7, 0.7, 0.7, "other:1"), **sampler(["s", 0], "constant")}, "slora-constant")
        await run({**base, **latent, "m": N("BC_LoraLoaderKeyFix", model=["1", 0], lora_name="zimage_sched.safetensors",
                                            strength=0.7), **sampler(["m", 0], "merged")}, "slora-merged")
        slots = {}
        for i in range(1, 5):
            slots.update({f"lora_{i}": "zimage_sched.safetensors" if i == 1 else "None", f"strength_early_{i}": 0.7,
                          f"strength_mid_{i}": 0.0, f"strength_late_{i}": 0.0, f"uncond_factor_{i}": 1.0})
        await run({**base, **latent, "s": N("BC_ScheduledLoraStack", model=["1", 0], sigma_early_end=boundary,
                                            sigma_late_start=0.0, blend=0.0, block_weights="", **slots),
                   **sampler(["s", 0], "stack")}, "slora-stack")
    finally:
        root_logger.removeHandler(lines)
        root_logger.setLevel(level)
    want = ", ".join(f"{s:.3g}" for s in sigmas[:-1])
    check("ScheduledLoraLoader: one run prints the LoRA's strength at each step with its sigma",
          printed[:1] == [f"[BCNodes] Scheduled Lora Loader: zimage_sched.safetensors: strength at steps 1-4 (sigma {want}): "
                          "0.7, 0.7, 0, 0"], f"{printed}")
    gap = (kept["scheduled"] - kept["split"]).abs().max()
    check("ScheduledLoraLoader: early 0.7 / mid 0 / late 0 in one KSampler gives two KSamplerAdvanced runs (steps 0-2 with "
          "the LoRA merged at 0.7, steps 2-4 without it)", torch.allclose(kept["scheduled"], kept["split"], atol=1e-4), f"{gap}")
    gap = (kept["constant"] - kept["merged"]).abs().max()
    check("ScheduledLoraLoader: a constant strength beside the weights gives the LoRA merged by Lora Loader (Key Fix)",
          torch.allclose(kept["constant"], kept["merged"], atol=1e-4), f"{gap}")
    check("ScheduledLoraStack: one slot gives the loader's latent exactly", torch.equal(kept["stack"], kept["scheduled"]))
    stack = NODE_CLASS_MAPPINGS["BC_ScheduledLoraStack"]()
    empty = {**slots, "lora_1": "None"}
    zero = {**slots, "strength_early_1": 0.0}
    check("ScheduledLoraStack: every slot None or at 0 gives the model connected",
          stack.load(patcher, boundary, 0.0, 0.0, "", **empty) == (patcher,)
          and stack.load(patcher, boundary, 0.0, 0.0, "", **zero) == (patcher,))


async def lora_merge():
    """The pack's merge (libs/lora_merge.py) against core's own add_patches, on core's ModelPatcher, LowVramPatch and
    ModelPatcherDynamic.

    Precision (Comfy-Org/ComfyUI #17690). A bfloat16 Linear (core's manual_cast op) with two LoRAs whose changes are
    below half a bfloat16 step on most weights, merged one after the other on a clone: one merged adapter holds both. A
    full load (patch_weight_to_device) gives core's weight bit for bit. Patched as dynamic VRAM and low-VRAM loading patch
    it (LowVramPatch on the weight cast to bfloat16) it gives the full load's weight bit for bit, with the LoRA compute
    dtype float32 and float16; core's own patches there do not (control). Given the weight at the LoRA compute dtype
    (core summing there itself, as a fix of #17690 would), the merge is core's own chain bit for bit: nothing stacks. A
    real low-VRAM load (patch_model with no memory) runs the layer as the full load does. On a float8 weight the merge
    keeps the LoRA's change on average through core's stochastic requantization (the projection of the change on the
    LoRA's within 5% of 1 on a 512 x 512 weight, as the full load's), where core's own patches lose a large part; the
    same call twice gives the same weight. A merge onto a clone whose key ends with the pack's adapter extends it and
    leaves the parent's adapter as it was.

    Parameters of modules with child layers (#18184): a .diff on a tiny real Wan's blocks.0.modulation (the block holds
    the modulation and its layers). The pack does not apply it: after the merge, ModelPatcher.load() (full, low-VRAM,
    dynamic loaded twice) leaves the modulation as it is, as with core's own add_patches, and the merge logs one console
    line naming the key; nothing else is put on the patcher. When core applies such patches in its load itself (PR
    #18193's change, put in for the check), the merged patch is applied once."""
    import comfy.float
    import comfy.model_management
    import comfy.model_patcher
    import comfy.ops
    import comfy.utils
    import comfy_aimdo.host_buffer
    import torch
    from comfy.ldm.wan.model import WanModel
    from comfy.patcher_extension import CallbacksMP
    from comfy.weight_adapter.lora import LoRAAdapter

    lib = pack_module(".libs.lora_merge")
    cpu = torch.device("cpu")
    key = "lin.weight"

    class Net(torch.nn.Module):
        def __init__(self, dtype, size):
            super().__init__()
            self.lin = comfy.ops.manual_cast.Linear(size, size, bias=False, dtype=dtype)

    def patcher_for(dtype, size=64):
        net = Net(dtype, size)
        with torch.no_grad():
            net.lin.weight.copy_(torch.randn(size, size, generator=torch.Generator().manual_seed(0)) * 0.02)
        net.requires_grad_(False)
        return comfy.model_patcher.ModelPatcher(net, cpu, cpu)

    def lora(size, scale, seed):
        g = torch.Generator().manual_seed(seed)
        up, down = torch.randn(size, 4, generator=g) * scale, torch.randn(4, size, generator=g) * scale
        return LoRAAdapter(set(), (up, down, None, None, None, None)), up @ down

    def both(base, loras):
        """(core's clone, the merge's clone) with `loras` added one after the other at 1."""
        core, ours = base.clone(), base.clone()
        for i, adapter in enumerate(loras):
            core.add_patches({key: adapter}, 1.0)
            lib.merge(ours, {key: adapter}, 1.0, "Test", f"lora{i}")
        return core, ours

    held = dict(comfy.model_management.LORA_COMPUTE_DTYPES)
    try:
        for compute in (torch.float32, torch.float16):
            comfy.model_management.LORA_COMPUTE_DTYPES[cpu] = compute
            base = patcher_for(torch.bfloat16)
            (a, _), (b, _) = lora(64, 0.0015, 1), lora(64, 0.0015, 2)
            core, ours = both(base, (a, b))
            weight = base.model.lin.weight.detach()
            full = core.patch_weight_to_device(key, device_to=cpu, return_weight=True)
            entries = ours.patches[key]
            check(f"LoraMerge ({compute}): two LoRAs on a key in one merged adapter, the full load's weight bit for bit",
                  len(entries) == 1 and len(entries[0][1].weights[0]) == 2 and not entries[0][1].weights[1]
                  and torch.equal(ours.patch_weight_to_device(key, device_to=cpu, return_weight=True), full))
            fast = comfy.model_patcher.LowVramPatch(key, ours.patches)(weight.clone())
            own = comfy.model_patcher.LowVramPatch(key, core.patches)(weight.clone())
            check(f"LoraMerge ({compute}): patched on the bfloat16 cast (dynamic VRAM, low VRAM), the full load's weight "
                  "bit for bit; core's own patches are not (control)",
                  fast.dtype == torch.bfloat16 and torch.equal(fast, full) and not torch.equal(own, full),
                  f"{(fast.float() - full.float()).abs().max()} {(own.float() - full.float()).abs().max()}")
            wide = weight.to(compute)
            check(f"LoraMerge ({compute}): given the weight at the LoRA compute dtype (core's own fix), core's chain bit for "
                  "bit: nothing stacks",
                  torch.equal(comfy.model_patcher.LowVramPatch(key, ours.patches)(wide.clone()),
                              comfy.model_patcher.LowVramPatch(key, core.patches)(wide.clone())))
        comfy.model_management.LORA_COMPUTE_DTYPES[cpu] = torch.float32

        # a real low-VRAM load: the layer runs with the patch in its cast, as the full load's merged weight
        base = patcher_for(torch.bfloat16)
        core, ours = both(base, (lora(64, 0.0015, 1)[0], lora(64, 0.0015, 2)[0]))
        x = torch.randn(3, 64, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
        reference = torch.nn.functional.linear(x, ours.patch_weight_to_device(key, device_to=cpu, return_weight=True))
        ran = {}
        for name, patcher in (("merge", ours), ("core", core)):
            patcher.patch_model(cpu, lowvram_model_memory=1)
            try:
                ran[name] = (len(base.model.lin.weight_function), base.model.lin(x))
            finally:
                patcher.unpatch_model(cpu)
        check("LoraMerge: a real low-VRAM load runs the layer as the full load's merged weight; with core's own patches "
              "it does not (control)",
              ran["merge"][0] == ran["core"][0] == 1 and torch.equal(ran["merge"][1], reference)
              and not torch.equal(ran["core"][1], reference),
              f"{(ran['merge'][1].float() - reference.float()).abs().max()} {(ran['core'][1].float() - reference.float()).abs().max()}")

        # float8 storage: the result goes through core's stochastic requantization, so the merge rounds stochastically
        base = patcher_for(torch.float8_e4m3fn, 512)
        adapter, delta = lora(512, 0.004, 3)
        core, ours = both(base, (adapter,))
        weight = base.model.lin.weight.detach()
        seed = comfy.utils.string_to_seed("lin")

        def kept(patched):
            change = patched.float() - weight.float()
            return float((change * delta).sum() / (delta * delta).sum())

        def requantized(patcher):
            return comfy.float.stochastic_rounding(
                comfy.model_patcher.LowVramPatch(key, patcher.patches)(weight.to(torch.bfloat16)), torch.float8_e4m3fn, seed=seed)

        full = kept(core.patch_weight_to_device(key, device_to=cpu, return_weight=True))
        mine, theirs = kept(requantized(ours)), kept(requantized(core))
        check("LoraMerge: on a float8 weight the change kept through core's requantization is the full load's (within 5% "
              "of 1); core's own patches lose a large part (control)",
              ours.patches[key][0][1].weights[1] and abs(full - 1) < 0.05 and abs(mine - 1) < 0.05 and theirs < 0.85,
              f"full {full:.3f} merge {mine:.3f} core {theirs:.3f}")
        check("LoraMerge: the stochastic rounding is seeded by the key: one weight for every call",
              torch.equal(requantized(ours), requantized(ours)))
    finally:
        comfy.model_management.LORA_COMPUTE_DTYPES.clear()
        comfy.model_management.LORA_COMPUTE_DTYPES.update(held)

    # a merge extends the clone's adapter; its parent keeps its own
    base = patcher_for(torch.bfloat16)
    (a, _), (b, _) = lora(64, 0.01, 1), lora(64, 0.01, 2)
    first = base.clone()
    lib.merge(first, {key: a}, 0.5, "Test", "a")
    second = first.clone()
    taken = lib.merge(second, {key: b}, 0.25, "Test", "b")
    subs = [(p[0], p[1]) for p in second.patches[key][0][1].weights[0]]
    check("LoraMerge: a merge onto a clone extends its adapter (strengths and LoRAs in order); the parent keeps its own; "
          "the keys taken returned",
          taken == [key] and len(second.patches[key]) == 1 and subs == [(0.5, a), (0.25, b)]
          and [(p[0], p[1]) for p in first.patches[key][0][1].weights[0]] == [(0.5, a)]
          and second.patches_uuid != first.patches_uuid, f"{subs}")

    # parameters of modules with child layers
    class Base(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = WanModel(model_type="t2v", dim=32, ffn_dim=64, num_heads=1, num_layers=2, text_len=8,
                                            in_dim=4, out_dim=4, freq_dim=32, text_dim=16,
                                            operations=comfy.ops.disable_weight_init)
            self.requires_grad_(False)

    torch.manual_seed(0)
    model = Base()
    mod_key = "diffusion_model.blocks.0.modulation"

    def modulation():
        return comfy.utils.get_attr(model, mod_key).detach()

    original = modulation().clone()
    diff = torch.randn(original.shape, generator=torch.Generator().manual_seed(6))
    wanted = original + 0.5 * diff

    def dynamic(patcher):
        """A ModelPatcherDynamic on the CPU with `patcher`'s patches and callbacks (its pinned host buffers stood in for)."""
        dyn = object.__new__(comfy.model_patcher.ModelPatcherDynamic)
        with unittest.mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", unittest.mock.MagicMock()):
            comfy.model_patcher.ModelPatcherDynamic.__init__(dyn, model, cpu, cpu)
        dyn.patches = {k: list(v) for k, v in patcher.patches.items()}
        dyn.callbacks, dyn.patches_uuid = patcher.callbacks, patcher.patches_uuid
        return dyn

    results, lines = {}, {}
    for mode in ("full", "lowvram", "dynamic"):
        for who in ("core", "merge"):
            patcher = comfy.model_patcher.ModelPatcher(model, cpu, cpu)
            if who == "core":
                _, lines[(mode, who)] = logged(lambda: patcher.add_patches({mod_key: ("diff", (diff,))}, 0.5))
            else:
                _, lines[(mode, who)] = logged(lambda: lib.merge(patcher, {mod_key: ("diff", (diff,))}, 0.5, "Test",
                                                                 "distill"))
            callbacks = patcher.get_all_callbacks(CallbacksMP.ON_LOAD)
            if mode == "dynamic":
                patcher = dynamic(patcher)
                with unittest.mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", unittest.mock.MagicMock()):
                    patcher.load(device_to=cpu)
                    patcher.load(device_to=cpu)
                after = modulation().clone()
                patcher.restore_loaded_backups()
            else:
                patcher.patch_model(cpu, lowvram_model_memory=0 if mode == "full" else 1)
                after = modulation().clone()
                patcher.unpatch_model(cpu)
            results[(mode, who)] = (torch.equal(after, original), torch.equal(modulation(), original), callbacks)
    check("LoraMerge: a patch on a modulation (a module with child layers) is not applied by ModelPatcher.load() after "
          "the merge, full, low-VRAM or dynamic (loaded twice), as after core's own add_patches; no ON_LOAD callback",
          all(results[(mode, who)] == (True, True, []) for mode in ("full", "lowvram", "dynamic")
              for who in ("core", "merge")), f"{results}")
    check("LoraMerge: the merge logs one console line naming the key ComfyUI 0.47.0 leaves out; core's add_patches none",
          all(lines[(mode, "merge")] == [LEFT_OUT.format("Test", "distill", 1, mod_key)] and lines[(mode, "core")] == []
              for mode in ("full", "lowvram", "dynamic")), f"{lines}")

    # core applying such patches in its load (PR #18193's change): the merged patch is applied once
    original_load = comfy.model_patcher.ModelPatcher.load

    def fixed_load(self, *args, **kwargs):
        for name, module in self.model.named_modules():
            own = dict(module.named_parameters(recurse=False))
            if own and any(n not in own for n, _ in module.named_parameters()):
                for param, value in own.items():
                    full_key = f"{name}.{param}" if name else param
                    if full_key in self.patches and full_key not in self.backup:
                        self.patch_weight_to_device(full_key, device_to=value.device)
        return original_load(self, *args, **kwargs)

    patcher = comfy.model_patcher.ModelPatcher(model, cpu, cpu)
    lib.merge(patcher, {mod_key: ("diff", (diff,))}, 0.5, "Test", "distill")
    with unittest.mock.patch.object(comfy.model_patcher.ModelPatcher, "load", fixed_load):
        patcher.patch_model(cpu, 0)
    once = torch.allclose(modulation(), wanted, atol=1e-6)
    patcher.unpatch_model(cpu)
    check("LoraMerge: when core's load applies the modulation patch itself (PR #18193), the merged patch is applied "
          "once, restored after", once and torch.equal(modulation(), original))


async def vae_loader():
    """VAE Loader ("Wan 2.1") through ComfyUI itself, on tiny Wan 2.1 VAEs (dim 16, core's WanVAE at its
    own init) saved under a temp vae folder: a plain one (decoder head 3 channels) and a packed one (12,
    as Wan2.1-VAE-upscale2x), plus a tiny TAESD for another model's file. The latent is seeded noise.

    The plain file decodes exactly as through core's Load VAE, with no console line. The packed file,
    through core's VAE Decode, is core's own decoder output for that file (core's Load VAE hands its 12
    channels on as they are) unpacked pixel by pixel into the 2x image, channel c x 4 + i x 2 + j to
    pixel (2h + i, 2w + j); VAE Decode (Tiled) gives the same image in one tile and the 2x size in
    several; VAE Encode is core's own; one console line names the file. The TAESD file is refused."""
    import comfy.ldm.wan.vae
    import folder_paths
    import torch
    from comfy.taesd.taesd import TAESD
    from safetensors.torch import save_file

    root = tempfile.mkdtemp(prefix="bcnodes_vae_")
    folder_paths.add_model_folder_path("vae", root)
    torch.manual_seed(0)
    for name, conv_out in (("tiny_wan.safetensors", 3), ("tiny_wan_2x.safetensors", 12)):
        # core builds the VAE without initialising its weights: seeded noise, RMS norm scales at 1
        net = comfy.ldm.wan.vae.WanVAE(dim=16, z_dim=16, temperal_downsample=[False, True, True], conv_out_channels=conv_out)
        save_file({key: torch.ones(t.shape) if key.endswith("gamma") else torch.randn(t.shape) * 0.05
                   for key, t in net.state_dict().items()}, os.path.join(root, name))
    save_file({key: t.contiguous() for key, t in TAESD().state_dict().items()}, os.path.join(root, "tiny_taesd.safetensors"))
    kept = {}

    class RandLatent:
        """A test-only node: a seeded noise Wan latent, 1 frame of 12 x 16."""
        RETURN_TYPES = ("LATENT",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ({"samples": torch.randn(1, 16, 1, 12, 16, generator=torch.Generator().manual_seed(1))},)

    def keeper(kind):
        class Keep:
            """A test-only output node: keeps the tensor it gets under `key`."""
            RETURN_TYPES = ()
            FUNCTION = "keep"
            OUTPUT_NODE = True
            CATEGORY = "testing"

            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"value": (kind,), "key": ("STRING", {"default": ""})}}

            def keep(self, value, key):
                kept[key] = (value["samples"] if kind == "LATENT" else value).clone()
                return {}
        return Keep

    test_nodes = {"BCTest_RandLatent": RandLatent, "BCTest_KeepImage": keeper("IMAGE"), "BCTest_KeepLatent2": keeper("LATENT")}
    NODE_CLASS_MAPPINGS.update(test_nodes)
    lines = Lines()
    root_logger = logging.getLogger()
    level = root_logger.level
    root_logger.addHandler(lines)
    root_logger.setLevel(logging.INFO)
    try:
        tiled = dict(temporal_size=64, temporal_overlap=8)
        out, _ = await run({
            "1": N("BCTest_RandLatent"),
            "2": N("BC_VAELoader", model="Wan 2.1", vae_name="tiny_wan_2x.safetensors"),
            "3": N("VAEDecode", samples=["1", 0], vae=["2", 0]), "4": N("BCTest_KeepImage", value=["3", 0], key="ours"),
            "5": N("VAELoader", vae_name="tiny_wan_2x.safetensors"),
            "6": N("VAEDecode", samples=["1", 0], vae=["5", 0]), "7": N("BCTest_KeepImage", value=["6", 0], key="core"),
            "8": N("VAEDecodeTiled", samples=["1", 0], vae=["2", 0], tile_size=512, overlap=64, **tiled),
            "9": N("BCTest_KeepImage", value=["8", 0], key="tiled_one"),
            "10": N("VAEDecodeTiled", samples=["1", 0], vae=["2", 0], tile_size=64, overlap=32, **tiled),
            "11": N("BCTest_KeepImage", value=["10", 0], key="tiled_many"),
            "12": N("VAEEncode", pixels=["3", 0], vae=["2", 0]), "13": N("BCTest_KeepLatent2", value=["12", 0], key="enc_ours"),
            "14": N("VAEEncode", pixels=["3", 0], vae=["5", 0]), "15": N("BCTest_KeepLatent2", value=["14", 0], key="enc_core"),
            "16": N("BC_VAELoader", model="Wan 2.1", vae_name="tiny_wan.safetensors"),
            "17": N("VAEDecode", samples=["1", 0], vae=["16", 0]), "18": N("BCTest_KeepImage", value=["17", 0], key="plain_ours"),
            "19": N("VAELoader", vae_name="tiny_wan.safetensors"),
            "20": N("VAEDecode", samples=["1", 0], vae=["19", 0]), "21": N("BCTest_KeepImage", value=["20", 0], key="plain_core"),
        }, "vae-loader")
        refused_server = Server()
        refused, _ = await run({"1": N("BC_VAELoader", model="Wan 2.1", vae_name="tiny_taesd.safetensors"),
                                "2": N("PreviewAny", source=["1", 0])}, "vae-loader-taesd", {"client_id": "test"}, refused_server)
    finally:
        root_logger.removeHandler(lines)
        root_logger.setLevel(level)
        for key in test_nodes:
            del NODE_CLASS_MAPPINGS[key]

    check("VAELoader: the prompt validates and runs", out is not None)
    if out is None:
        return
    check("VAELoader: every output is finite (the comparisons below mean something)",
          all(bool(torch.isfinite(t).all()) for t in kept.values()), f"{[k for k, t in kept.items() if not torch.isfinite(t).all()]}")
    core = kept["core"]
    reference = torch.empty(1, 12 * 8 * 2, 16 * 8 * 2, 3, dtype=core.dtype)
    for c in range(3):
        for i in range(2):
            for j in range(2):
                reference[:, i::2, j::2, c] = core[..., c * 4 + i * 2 + j]
    ours = kept["ours"]
    check("VAELoader: core's Load VAE hands the packed file's 12 channels on at 1x", core.shape == (1, 96, 128, 12), f"{core.shape}")
    check("VAELoader: the packed file decodes to core's decoder output unpacked into the 2x image",
          ours.shape == (1, 192, 256, 3) and torch.equal(ours, reference), f"{ours.shape}")
    check("VAELoader: VAE Decode (Tiled) in one tile gives the same image",
          torch.allclose(kept["tiled_one"], ours, atol=1e-6), f"{(kept['tiled_one'] - ours).abs().max()}")
    check("VAELoader: VAE Decode (Tiled) in several tiles gives the 2x image",
          kept["tiled_many"].shape == (1, 192, 256, 3) and bool(torch.isfinite(kept["tiled_many"]).all()), f"{kept['tiled_many'].shape}")
    check("VAELoader: VAE Encode is core's own", torch.equal(kept["enc_ours"], kept["enc_core"]),
          f"{kept['enc_ours'].dtype} {kept['enc_core'].dtype} {(kept['enc_ours'] - kept['enc_core']).abs().max()}")
    check("VAELoader: the plain file decodes exactly as through core's Load VAE",
          torch.equal(kept["plain_ours"], kept["plain_core"]) and kept["plain_ours"].shape == (1, 96, 128, 3),
          f"{kept['plain_ours'].dtype} {kept['plain_core'].dtype} {(kept['plain_ours'] - kept['plain_core']).abs().max()}")
    ours_lines = [line for line in lines.lines if line.startswith("[BCNodes] VAE Loader")]
    check("VAELoader: one console line, for the packed file only",
          ours_lines == ["[BCNodes] VAE Loader: tiny_wan_2x.safetensors: the decoder packs a 2x image into 12 channels: "
                         "it decodes at 2x"], f"{ours_lines}")
    errors = [data.get("exception_message", "") for event, data in refused_server.events if event == "execution_error"]
    check("VAELoader: another model's file is refused naming it",
          refused is None and any(e.startswith("tiny_taesd.safetensors is not a Wan 2.1 VAE") for e in errors), f"{errors}")


async def latent_upscale():
    """Latent Upscale ("Wan 2.1 2x") through ComfyUI itself, on a seeded random LatentModel3d saved as a file the
    node picks from a temp latent_upscale_models folder. A video-shaped Wan latent (1, 16, 2, 6, 8) and Empty SD3
    Latent Image's (1, 16, 6, 8) come out doubled on height and width, equal to the network run directly, with
    the latent's other fields kept."""
    import importlib

    import folder_paths
    import torch
    from safetensors.torch import save_file

    loader = pack_module(".models.wan_latent_upscale.loader")
    arch = importlib.import_module(loader.__name__.rsplit(".", 1)[0] + ".arch")  # imported on the first load
    root = tempfile.mkdtemp(prefix="bcnodes_latent_upscale_")
    folder_paths.add_model_folder_path("latent_upscale_models", root)
    torch.manual_seed(0)
    net = arch.LatentModel3d().eval()
    save_file({key: t.contiguous() for key, t in net.state_dict().items()}, os.path.join(root, "tiny_upscaler.safetensors"))
    kept = {}

    class VideoLatent:
        """A test-only node: a seeded noise Wan latent, 2 frames of 6 x 8."""
        RETURN_TYPES = ("LATENT",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ({"samples": torch.randn(1, 16, 2, 6, 8, generator=torch.Generator().manual_seed(2)), "batch_index": [0]},)

    class KeepLatent:
        """A test-only output node: keeps the latent dict it gets under `key`."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"value": ("LATENT",), "key": ("STRING", {"default": ""})}}

        def keep(self, value, key):
            kept[key] = dict(value)
            return {}

    test_nodes = {"BCTest_VideoLatent": VideoLatent, "BCTest_KeepLatentDict": KeepLatent}
    NODE_CLASS_MAPPINGS.update(test_nodes)
    try:
        out, _ = await run({
            "1": N("BCTest_VideoLatent"),
            "2": N("BC_LatentUpscale", samples=["1", 0], model="Wan 2.1 2x", upscale_model_name="tiny_upscaler.safetensors"),
            "3": N("BCTest_KeepLatentDict", value=["2", 0], key="video"), "4": N("BCTest_KeepLatentDict", value=["1", 0], key="video_in"),
            "5": N("EmptySD3LatentImage", width=64, height=48, batch_size=1),
            "6": N("BC_LatentUpscale", samples=["5", 0], model="Wan 2.1 2x", upscale_model_name="tiny_upscaler.safetensors"),
            "7": N("BCTest_KeepLatentDict", value=["6", 0], key="image"), "8": N("BCTest_KeepLatentDict", value=["5", 0], key="image_in"),
        }, "latent-upscale")
    finally:
        for key in test_nodes:
            del NODE_CLASS_MAPPINGS[key]
        loader.unload()

    check("LatentUpscale: the prompt validates and runs", out is not None)
    if out is None:
        return
    with torch.no_grad():
        video, image = kept["video"]["samples"], kept["image"]["samples"]
        video_ref = net(kept["video_in"]["samples"])
        image_ref = net(kept["image_in"]["samples"].unsqueeze(2)).squeeze(2)
        # float32 rounding only: the executor's CPU convolutions differ from this call's in the last bits (4e-6 seen)
        check("LatentUpscale: a video latent comes out doubled, the network's own output",
              video.shape == (1, 16, 2, 12, 16) and torch.allclose(video, video_ref, rtol=0, atol=1e-5),
              f"{video.shape} {video.dtype} {video_ref.dtype} max|diff| {(video - video_ref).abs().max()}")
        check("LatentUpscale: an image latent (4D) comes out doubled, the network on its single frame",
              image.shape == (1, 16, 12, 16) and torch.allclose(image, image_ref, rtol=0, atol=1e-5),
              f"{image.shape} {image.dtype} max|diff| {(image - image_ref).abs().max()}")
    check("LatentUpscale: the latent's other fields are kept",
          kept["video"]["batch_index"] == [0] and {k for k in kept["image"] if k != "samples"} == {k for k in kept["image_in"] if k != "samples"},
          f"{set(kept['image'])} {set(kept['image_in'])}")


def pack_models_managed():
    """BiRefNet, Depth Anything V2 Small and the Wan 2.1 latent upscaler under ComfyUI's model management: each cache
    keeps its module in a ModelPatcher that load_models_gpu loads at every call, so current_loaded_models holds it,
    a second call keeps it loaded, ComfyUI's unload_all_models (its free; its memory pressure frees through the same
    unload) takes it out, and the next call brings the same module back. Every output equals the path before (the
    module moved to the device in its dtype by the cache itself), bit for bit. Stand-in architectures (one
    convolution) for BiRefNet and Depth Anything, the upscaler's own LatentModel3d, seeded weights in temp files;
    on the CPU the device and the offload device are one, so the move itself is core's."""
    import importlib

    import comfy.model_management as mm
    import torch
    from safetensors.torch import save_file

    pkg = NODE_CLASS_MAPPINGS["BC_Detailer"].__module__.rsplit(".", 2)[0]
    root = tempfile.mkdtemp(prefix="bcnodes_managed_")
    device = mm.get_torch_device()

    class Matting(torch.nn.Module):
        """BiRefNet's place: (B, 3, res, res) -> (B, 1, res, res) logits."""

        def __init__(self, backbone=None):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 1, 3, padding=1)

        def forward(self, x):
            return self.conv(x)

    class Depth(Matting):
        """Depth Anything V2's place: (B, 3, H, W) -> (B, H, W)."""

        def forward(self, x):
            return self.conv(x)[:, 0]

    def reference(cls, state, dtype):
        """The module as the cache built it before: loaded, eval, moved to the device in its dtype."""
        net = cls()
        net.load_state_dict(state)
        return net.eval().to(device=device, dtype=dtype)

    def managed(patcher):
        return any(lm.model is patcher for lm in mm.current_loaded_models)

    def cycle(label, loader, run, before):
        """`run()` through the cache twice, then after unload_all_models; `before()` the output of the path before."""
        first = run()
        patcher = loader._Loaded.patcher
        module, loaded = patcher.model, managed(patcher)
        second = run()
        kept = loader._Loaded.patcher is patcher and managed(patcher)
        mm.unload_all_models()
        freed = not managed(patcher)
        again = run()
        back = loader._Loaded.patcher is patcher and patcher.model is module and managed(patcher)
        check(f"{label}: the module in a ModelPatcher in ComfyUI's loaded models, kept loaded by a second call, taken out by "
              "unload_all_models, the same module loaded back by the next call",
              loaded and kept and freed and back, f"{loaded} {kept} {freed} {back}")
        check(f"{label}: the output equals the path before, bit for bit, every time",
              torch.equal(first, before()) and torch.equal(second, first) and torch.equal(again, first))
        loader.unload()

    torch.manual_seed(5)
    rgb = torch.rand(2, 48, 64, 3)

    birefnet = {name: importlib.import_module(f"{pkg}.models.birefnet.{name}") for name in ("loader", "inference", "arch")}
    state = Matting().state_dict()
    save_file(state, os.path.join(root, "birefnet.safetensors"))
    held = birefnet["loader"].weights_path, birefnet["arch"].BiRefNet, birefnet["inference"].load
    birefnet["loader"].weights_path, birefnet["arch"].BiRefNet = (lambda name: os.path.join(root, "birefnet.safetensors")), Matting
    try:
        def before():
            birefnet["inference"].load = lambda name: (reference(Matting, state, torch.float32), device, torch.float32)
            try:
                return torch.stack(list(birefnet["inference"].matte("BiRefNet_lite", rgb)))
            finally:
                birefnet["inference"].load = held[2]

        cycle("BiRefNet", birefnet["loader"], lambda: torch.stack(list(birefnet["inference"].matte("BiRefNet_lite", rgb))), before)
    finally:
        birefnet["loader"].weights_path, birefnet["arch"].BiRefNet, birefnet["inference"].load = held

    depth = {name: importlib.import_module(f"{pkg}.models.depth_anything_v2.{name}") for name in ("loader", "inference", "arch")}
    state = Depth().state_dict()
    torch.save(state, os.path.join(root, "depth.pth"))
    held = depth["loader"].weights_path, depth["arch"].DepthAnythingV2, depth["inference"].load
    depth["loader"].weights_path, depth["arch"].DepthAnythingV2 = (lambda: os.path.join(root, "depth.pth")), Depth
    try:
        def before():
            depth["inference"].load = lambda: (reference(Depth, state, torch.float32), device)
            try:
                return depth["inference"].predictor()(rgb[0], 28, (48, 64))
            finally:
                depth["inference"].load = held[2]

        cycle("Depth Anything V2 Small", depth["loader"], lambda: depth["inference"].predictor()(rgb[0], 28, (48, 64)), before)
    finally:
        depth["loader"].weights_path, depth["arch"].DepthAnythingV2, depth["inference"].load = held

    upscaler = {name: importlib.import_module(f"{pkg}.models.wan_latent_upscale.{name}") for name in ("loader", "inference", "arch")}
    state = upscaler["arch"].LatentModel3d().state_dict()
    path = os.path.join(root, "upscaler.safetensors")
    save_file({key: t.contiguous() for key, t in state.items()}, path)
    latent = torch.randn(1, 16, 2, 6, 8, generator=torch.Generator().manual_seed(6))
    held = upscaler["inference"].load
    try:
        def before():
            upscaler["inference"].load = lambda path, memory_required: (reference(upscaler["arch"].LatentModel3d, state,
                                                                                  torch.float32), device)
            try:
                return upscaler["inference"].upscale(latent, path)
            finally:
                upscaler["inference"].load = held

        cycle("Wan 2.1 2x latent upscaler", upscaler["loader"], lambda: upscaler["inference"].upscale(latent, path), before)
    finally:
        upscaler["inference"].load = held


def tiny_wan(name):
    """A tiny Wan 2.1 T2V (one block of 128, random weights) saved as diffusion_models/<name>, and the
    test-only nodes BCTest_WanCond (a zero Wan text conditioning, 8 tokens of 4096) and BCTest_KeepLatent
    (an output node keeping the latent it gets) registered. -> the list KeepLatent appends to; the caller
    deletes the two nodes."""
    import comfy.ops
    import folder_paths
    import torch
    from comfy.ldm.wan.model import WanModel
    from safetensors.torch import save_file

    root = tempfile.mkdtemp(prefix="bcnodes_wan_")
    os.makedirs(os.path.join(root, "diffusion_models"))
    folder_paths.add_model_folder_path("diffusion_models", os.path.join(root, "diffusion_models"))
    net = WanModel(model_type="t2v", dim=128, ffn_dim=256, num_heads=1, num_layers=1, operations=comfy.ops.disable_weight_init)
    save_file({key: torch.randn(t.shape) * 0.02 for key, t in net.state_dict().items()},
              os.path.join(root, "diffusion_models", name))
    kept = []

    class WanCond:
        """A test-only node: a zero Wan text conditioning (8 tokens of 4096)."""
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ([[torch.zeros(1, 8, 4096), {}]],)

    class KeepLatent:
        """A test-only output node: keeps the latent it gets."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"samples": ("LATENT",)}}

        def keep(self, samples):
            kept.append(samples["samples"].clone())
            return {}

    NODE_CLASS_MAPPINGS["BCTest_WanCond"] = WanCond
    NODE_CLASS_MAPPINGS["BCTest_KeepLatent"] = KeepLatent
    return kept


async def sage_attention():
    """Patch Sage Attention through ComfyUI itself. No SageAttention kernel runs here (no GPU): the
    kernel is a stand-in, torch SDPA with SageAttention's call signature, in an Active whose device
    type is the one the tensors are on (the kernel path runs) or another (every call is declined).

    Core's entry points, called the way the models call them, reach the override: Qwen-Image's
    optimized_attention_masked with (B, H, N, D) and skip_reshape, with and without its text mask;
    Wan's self-attention with AttentionTensorContainers; Wan's image cross-attention with
    low_precision_attention=False; Wan's audio attention with skip_output_reshape. A call the kernel
    takes matches core's own attention, a declined one is core's own result.

    Through validate_prompt + PromptExecutor: UNETLoader (a tiny Wan 2.1 T2V, one block, fp16 on
    ComfyUI's device) -> Patch Sage Attention -> KSampler (2 steps, cfg 1: 2 attention calls per step). With the
    kernel path every call runs the stand-in and the run summary says so; with every call declined the
    summary is a warning naming the reason, and the latent is bit-identical to mode "disabled"; the
    real check stops the run with the node's error where SageAttention cannot run (no sageattention, or
    no CUDA under --cpu), and patches the model where it runs."""
    import importlib

    import comfy.ldm.modules.attention as attention
    import comfy.model_management
    import torch
    import torch.nn.functional as F

    node_class = NODE_CLASS_MAPPINGS["BC_PatchSageAttention"]
    lib = importlib.import_module(node_class.__module__.rsplit(".", 2)[0] + ".libs.sage_attention")

    def kernel(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=None, **kwargs):
        if tensor_layout == "NHD":
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=sm_scale).to(q.dtype)
        return out.transpose(1, 2) if tensor_layout == "NHD" else out

    def stand_in(device_type):
        return lib.Active(lib.KERNELS[lib.AUTO], "stand-in", kernel, {}, "CPU", (0, 0), "test", device_type=device_type)

    # --- core's entry points -----------------------------------------------------------------------
    override = lib.SageOverride(stand_in("cpu"), None, True, False)
    patched = {"optimized_attention_override": override}
    torch.manual_seed(0)

    def close(a, b):
        return a.shape == b.shape and torch.allclose(a.float(), b.float(), atol=2e-2, rtol=2e-2)

    q, k, v = (torch.randn(1, 4, 96, 128, dtype=torch.float16) for _ in range(3))  # Qwen: (B, H, N, D)
    text_mask = torch.zeros(1, 1, 96, dtype=torch.float16)
    text_mask[..., 80:] = -65504.0
    qwen = [attention.optimized_attention_masked(q, k, v, 4, mask, transformer_options=to, skip_reshape=True)
            for mask in (None, text_mask) for to in ({}, patched)]
    b, s, n, d = 1, 64, 2, 128
    wq, wk, wv = (torch.randn(b, s, n * d, dtype=torch.float16) for _ in range(3))  # Wan: (B, N, H*D)
    wan_self = [attention.optimized_attention(*(attention.AttentionTensorContainer(t.clone()) for t in (wq, wk, wv)),
                                              heads=n, transformer_options=to) for to in ({}, patched)]
    kimg, vimg = (torch.randn(b, 257, n * d, dtype=torch.float16) for _ in range(2))
    wan_img = [attention.optimized_attention(wq, kimg, vimg, heads=n, transformer_options=to, low_precision_attention=False)
               for to in ({}, patched)]
    aq, ak, av = (torch.randn(4, n, 16, d, dtype=torch.float16) for _ in range(3))
    wan_audio = [attention.optimized_attention(aq, ak, av, heads=n, skip_reshape=True, skip_output_reshape=True,
                                               transformer_options=to) for to in ({}, patched)]
    check("PatchSageAttention: Qwen-Image's call (HND, skip_reshape) runs the kernel and matches core's attention",
          close(qwen[0], qwen[1]), f"{qwen[0].shape} {qwen[1].shape}")
    check("PatchSageAttention: Qwen-Image's call with its text mask is core's own result",
          torch.equal(qwen[2], qwen[3]))
    check("PatchSageAttention: Wan's self-attention (AttentionTensorContainers) runs the kernel and matches core's",
          close(wan_self[0], wan_self[1]))
    check("PatchSageAttention: Wan's image cross-attention (low_precision_attention=False) is core's own result",
          torch.equal(wan_img[0], wan_img[1]))
    check("PatchSageAttention: Wan's audio attention (skip_output_reshape) runs the kernel and matches core's",
          close(wan_audio[0], wan_audio[1]))
    check("PatchSageAttention: the entry points counted 3 kernel calls, 2 declined (mask, low precision)",
          (override.stats.sage, override.stats.fallbacks) == (3, {"mask": 1, "low_precision_attention=False": 1}),
          f"{override.stats.sage} {override.stats.fallbacks}")

    # --- through the executor ----------------------------------------------------------------------
    kept = tiny_wan("tiny_sage_wan.safetensors")

    def prompt(mode):
        return {
            "1": N("UNETLoader", unet_name="tiny_sage_wan.safetensors", weight_dtype="default"),
            "7": N("ModelComputeDtype", model=["1", 0], dtype="bf16"),  # the kernels take half only; --cpu loads fp32
            "2": N("BC_PatchSageAttention", model=["7", 0], mode=mode, qk_quant="auto", nan_guard=True, log_level="once"),
            "3": N("BCTest_WanCond"),
            "4": N("EmptyHunyuanLatentVideo", width=32, height=32, length=1, batch_size=1),
            "5": N("KSampler", model=["2", 0], seed=0, steps=2, cfg=1.0, sampler_name="euler", scheduler="simple",
                   positive=["3", 0], negative=["3", 0], latent_image=["4", 0], denoise=1.0),
            "6": N("BCTest_KeepLatent", samples=["5", 0]),
        }

    async def sample(mode, active=None):
        """-> (the latent or None, our console lines with their levels, the run's execution errors)."""
        lines = []

        class Ours(logging.Handler):
            def emit(self, record):
                if record.getMessage().startswith(lib.PREFIX):
                    lines.append((record.levelname, record.getMessage()[len(lib.PREFIX) + 1:]))

        handler = Ours()
        root_logger = logging.getLogger()
        level = root_logger.level
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)
        real_resolve = lib.resolve
        if active is not None:
            lib.resolve = lambda mode, quant, device, cache=None: active
        kept.clear()
        lib._CHECKED.clear()  # the node checks once per session; each sample here checks again
        server = Server()
        try:
            # with a client id the executor sends its execution_error event to the server
            out, _ = await run(prompt(mode), f"sage-{mode}", extra_data={"client_id": "test"}, server=server)
        finally:
            lib.resolve = real_resolve
            root_logger.removeHandler(handler)
            root_logger.setLevel(level)
        errors = [data.get("exception_message", "") for event, data in server.events if event == "execution_error"]
        return (kept[0] if out is not None and kept else None), lines, errors

    device = comfy.model_management.get_torch_device().type  # where KSampler runs the model
    other = "cpu" if device == "cuda" else "cuda"
    try:
        base, base_lines, _ = await sample("disabled")
        ran, ran_lines, _ = await sample("auto", stand_in(device))
        declined, declined_lines, _ = await sample("auto", stand_in(other))
        real, real_lines, real_errors = await sample("auto")
    finally:
        del NODE_CLASS_MAPPINGS["BCTest_WanCond"], NODE_CLASS_MAPPINGS["BCTest_KeepLatent"]
    check("PatchSageAttention: mode disabled samples, no console line", base is not None and base_lines == [], f"{base_lines}")
    check("PatchSageAttention: kernel path: the run's start names the kernel, its end counts 4 kernel calls",
          ran_lines == [("INFO", "stand-in [] on CPU (sm_00), sageattention test, nan_guard on"),
                        ("INFO", "run summary: 4 attention calls, 4 ran stand-in, 0 ran the original attention")],
          f"{ran_lines}")
    check("PatchSageAttention: kernel path: the latent matches mode disabled's",
          ran is not None and base is not None and close(ran, base))
    check("PatchSageAttention: every call declined: the summary is a warning with the reason, and the latent is "
          "bit-identical to mode disabled's",
          declined_lines[-1:] == [("WARNING", "run summary: 4 attention calls, 0 ran stand-in, 4 ran the original "
                                              f"attention (not on {other.upper()}: 4)")]
          and declined is not None and base is not None and torch.equal(declined, base), f"{declined_lines}")
    expected = lib.resolve("auto", "auto", comfy.model_management.get_torch_device())
    if isinstance(expected, str):
        check("PatchSageAttention: the real check where SageAttention cannot run (no sageattention, or no CUDA under "
              "--cpu) stops the run with the node's error, which starts with the reason",
              real is None and len(real_errors) == 1 and real_errors[0].startswith(f"{lib.PREFIX} {expected}."), f"{real_errors}")
    else:
        check("PatchSageAttention: the real check where SageAttention runs patches the model and the run completes",
              real is not None and real_errors == [], f"{real_errors} {real_lines}")


async def detail_boost():
    """Detail Boost through ComfyUI's own sampler: UNETLoader (a tiny Wan 2.1, a flow model) -> a test-only
    node putting a model_function_wrapper on the model (it records the sigma each model call gets and the
    run's schedule) -> Detail Boost -> KSampler (dpmpp_2m_sde, beta, 20 steps, cfg 2, denoise 0.45), through
    validate_prompt + PromptExecutor. Without the node and with weight 0 the model gets the schedule's sigmas
    and the latents are bit-identical; with weight 1 (hard, eta 0.5, steps 3 to 10) the model_function_wrapper
    still runs, the model gets the lowered sigma at steps 3 to 9 only, at step 3 (the first boosted call, the
    latent so far the same as without the node) the latent scaled by (1 - told) / (1 - sigma), and the latent
    differs."""
    import importlib

    import torch

    node_class = NODE_CLASS_MAPPINGS["BC_DetailBoost"]
    lib = importlib.import_module(node_class.__module__.rsplit(".", 2)[0] + ".libs.detail_boost")
    kept = tiny_wan("tiny_boost_wan.safetensors")
    seen = []  # (sigma the model got, the run's schedule) per model call
    inputs = []  # the latent the model got, per model call

    class RecordSigma:
        """A test-only node: a model_function_wrapper recording each model call's sigma and schedule."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            def record(apply_model, args):
                seen.append((float(args["timestep"].max()), args["c"]["transformer_options"]["sample_sigmas"].tolist()))
                inputs.append(args["input"].detach().clone())
                return apply_model(args["input"], args["timestep"], **args["c"])

            patched = model.clone()
            patched.set_model_unet_function_wrapper(record)
            return (patched,)

    NODE_CLASS_MAPPINGS["BCTest_RecordSigma"] = RecordSigma

    def prompt(weight):
        boost = {} if weight is None else {
            "3": N("BC_DetailBoost", model=["2", 0], weight=weight, mode="hard", eta=0.5, start_step=3, end_step=10)}
        return {
            "1": N("UNETLoader", unet_name="tiny_boost_wan.safetensors", weight_dtype="default"),
            "2": N("BCTest_RecordSigma", model=["1", 0]),
            **boost,
            "4": N("BCTest_WanCond"),
            "5": N("EmptyHunyuanLatentVideo", width=32, height=32, length=1, batch_size=1),
            "6": N("KSampler", model=["3" if boost else "2", 0], seed=0, steps=20, cfg=2.0, sampler_name="dpmpp_2m_sde",
                   scheduler="beta", positive=["4", 0], negative=["4", 0], latent_image=["5", 0], denoise=0.45),
            "7": N("BCTest_KeepLatent", samples=["6", 0]),
        }

    async def sample(weight):
        """-> (the latent or None, [(sigma, schedule)] per model call, [the latent the model got] per call)."""
        kept.clear()
        seen.clear()
        inputs.clear()
        out, _ = await run(prompt(weight), f"detail-boost-{weight}")
        return (kept[0] if out is not None and kept else None), list(seen), list(inputs)

    try:
        base, base_calls, base_inputs = await sample(None)
        off, off_calls, _ = await sample(0.0)
        on, on_calls, on_inputs = await sample(1.0)
    finally:
        for key in ("BCTest_WanCond", "BCTest_KeepLatent", "BCTest_RecordSigma"):
            del NODE_CLASS_MAPPINGS[key]

    schedule = base_calls[0][1] if base_calls else []
    per_step = len(base_calls) // 20 or 1  # cond and uncond in one batch, or one call each
    check("DetailBoost: the run is 20 steps over a 21-point schedule, every call has it",
          len(schedule) == 21 and len(base_calls) in (20, 40)
          and all(s == schedule for calls in (base_calls, off_calls, on_calls) for _, s in calls),
          f"{len(schedule)} {len(base_calls)}")
    got = [sigma for sigma, _ in base_calls[::per_step]]
    check("DetailBoost: without the node the model gets the schedule's sigmas",
          len(got) == 20 and all(math.isclose(g, s, rel_tol=1e-6) for g, s in zip(got, schedule)), f"{got}")
    check("DetailBoost: weight 0: the same sigmas and a bit-identical latent",
          off_calls == base_calls and off is not None and base is not None and torch.equal(off, base))
    expected = [lib.lowered_sigma("hard", s, schedule[i - 1], 0.5, True, 1.0) if 3 <= i < 10 else s
                for i, s in enumerate(schedule[:20])]
    got = [sigma for sigma, _ in on_calls[::per_step]]
    check("DetailBoost: weight 1: the model_function_wrapper still runs, the lowered sigma at steps 3 to 9 only",
          len(on_calls) == len(base_calls) and len(got) == 20
          and all(math.isclose(g, e, rel_tol=1e-5) for g, e in zip(got, expected))
          and all(g < s for g, s in zip(got[3:10], schedule[3:10])), f"{got} {expected}")
    first = 3 * per_step  # steps 0 to 2 are not boosted: the latent at step 3 is the same as without the node
    scale = (1 - expected[3]) / (1 - schedule[3])
    check("DetailBoost: weight 1: at step 3 the flow model gets the latent scaled by (1 - told) / (1 - sigma)",
          len(on_inputs) == len(base_inputs) == len(base_calls) and scale > 1
          and all(torch.equal(a, b) for a, b in zip(on_inputs[:first], base_inputs[:first]))
          and torch.allclose(on_inputs[first], base_inputs[first] * scale, rtol=1e-5, atol=0), f"{scale}")
    check("DetailBoost: weight 1: the latent differs", on is not None and base is not None and not torch.equal(on, base))


async def qwen_image_shift():
    """Qwen Image Shift inside ComfyUI, a tiny Wan 2.1 (a flow model) standing in for Qwen-Image.
    fixed, shift_terminal off, against core's own ModelSamplingAuraFlow at the same shift: every scheduler
    at 1 to 50 steps and KSampler's sigmas (denoise below 1, a sampler that drops the penultimate sigma)
    are equal tensors, percent_to_sigma agrees, no wrapper; one KSampler run each through validate_prompt +
    PromptExecutor gets the same schedule and a bit-identical latent, and at shift 3 that schedule is
    Qwen-Image-Lightning's diffusers schedule. dynamic (the defaults: the official config) on one patched
    model in two KSamplers (512x384 at 8 steps, then LatentUpscaleBy 1.25 at 4 steps, denoise 0.5):
    each run's schedule is diffusers' for its size (pass 2: the tail of its 8-step schedule), the model is
    called at it, model_sampling has the run's shift during the run and 1 after, one console line per run.
    The references are diffusers' own (tests/_diffusers_sigmas.py). Refine passes, refine_threshold 500 so the
    512x384 latent (768 tokens) is above it: a KSampler at denoise 1 keeps diffusers' schedule, the next one at
    denoise 0.5 (new noise) has mu at 500 + 0.17 x (768 - 500) tokens; a KSamplerAdvanced split at step 4 of 8
    (add_noise off in the later part) keeps the latent's own shift in both parts."""
    import comfy.samplers
    import torch
    from comfy.patcher_extension import WrappersMP

    from _diffusers_sigmas import ATOL, DIFFUSERS

    shift_node = NODE_CLASS_MAPPINGS["BC_QwenImageShift"]()
    aura_node = NODE_CLASS_MAPPINGS["ModelSamplingAuraFlow"]()
    kept = tiny_wan("tiny_shift_wan.safetensors")
    seen = []  # (sigma the model got, the run's schedule, model_sampling's shift) per model call
    models = []  # the model each RecordRun got

    def patch(model, mode, shift, shift_terminal):
        return shift_node.patch(model, mode, shift, 1.0, shift_terminal, 0.02, 256, 8192, 0.5, 0.9)[0]

    def same(a, b):
        return a.shape == b.shape and torch.allclose(a, b, rtol=0, atol=0, equal_nan=True)

    def close(got, expected):
        return len(got) == len(expected) and all(abs(g - e) <= ATOL for g, e in zip(got, expected))

    # fixed, shift_terminal off == ModelSamplingAuraFlow, on the sigma path alone
    model = nodes.UNETLoader().load_unet("tiny_shift_wan.safetensors", "default")[0]
    mismatched, counted = [], 0
    for shift in (1.73, 2.3, 3.0):
        ours, aura = patch(model, "fixed", shift, False), aura_node.patch_aura(model, shift)[0]
        ms_ours, ms_aura = ours.get_model_object("model_sampling"), aura.get_model_object("model_sampling")
        if ours.get_wrappers(WrappersMP.OUTER_SAMPLE, "bcnodes_qwen_image_shift"):
            mismatched.append((shift, "wrapper"))
        if type(ms_ours).__mro__[1:] != type(ms_aura).__mro__[1:] or ms_ours.noise_scale != ms_aura.noise_scale:
            mismatched.append((shift, "class"))
        for percent in (0.0, 0.2, 0.5, 0.9, 1.0):
            if ms_ours.percent_to_sigma(percent) != ms_aura.percent_to_sigma(percent):
                mismatched.append((shift, "percent", percent))
        for name in comfy.samplers.SCHEDULER_NAMES:
            for steps in (1, 3, 8, 20, 30, 50):
                counted += 1
                # exact; NaN equal to NaN: core's kl_optimal at 1 step divides 0 by 0 on both
                if not same(comfy.samplers.calculate_sigmas(ms_ours, name, steps),
                            comfy.samplers.calculate_sigmas(ms_aura, name, steps)):
                    mismatched.append((shift, name, steps))
            for sampler in ("euler", "dpm_2"):
                for denoise in (1.0, 0.45):
                    counted += 1
                    a = comfy.samplers.KSampler(ours, 20, "cpu", sampler=sampler, scheduler=name, denoise=denoise).sigmas
                    b = comfy.samplers.KSampler(aura, 20, "cpu", sampler=sampler, scheduler=name, denoise=denoise).sigmas
                    if not same(a, b):
                        mismatched.append((shift, name, sampler, denoise))
    check(f"QwenImageShift: fixed, shift_terminal off == ModelSamplingAuraFlow ({counted} schedules over "
          f"{len(comfy.samplers.SCHEDULER_NAMES)} schedulers, 3 shifts): equal tensors, percent_to_sigma, no wrapper",
          not mismatched, f"{mismatched[:8]}")

    class RecordRun:
        """A test-only node: a model_function_wrapper recording each model call's sigma, the run's schedule and
        the shift of the model_sampling the model runs with; keeps the model it got."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            def record(apply_model, args):
                seen.append((float(args["timestep"].max()), args["c"]["transformer_options"]["sample_sigmas"].tolist(),
                             apply_model.__self__.model_sampling.shift))
                return apply_model(args["input"], args["timestep"], **args["c"])

            models.append(model)
            patched = model.clone()
            patched.set_model_unet_function_wrapper(record)
            return (patched,)

    NODE_CLASS_MAPPINGS["BCTest_RecordRun"] = RecordRun

    def one_pass(shift_node_inputs):
        return {
            "1": N("UNETLoader", unet_name="tiny_shift_wan.safetensors", weight_dtype="default"),
            "2": shift_node_inputs,
            "3": N("BCTest_RecordRun", model=["2", 0]),
            "4": N("BCTest_WanCond"),
            "5": N("EmptyHunyuanLatentVideo", width=512, height=384, length=1, batch_size=1),
            "6": N("KSampler", model=["3", 0], seed=0, steps=8, cfg=1.0, sampler_name="euler", scheduler="simple",
                   positive=["4", 0], negative=["4", 0], latent_image=["5", 0], denoise=1.0),
            "7": N("BCTest_KeepLatent", samples=["6", 0]),
        }

    async def sample(prompt, label):
        """-> (the latents kept, [(sigma, schedule, shift)] per model call, console lines)."""
        kept.clear()
        seen.clear()
        models.clear()
        lines, root_logger = Lines(), logging.getLogger()
        level = root_logger.level
        root_logger.addHandler(lines)
        root_logger.setLevel(logging.INFO)
        try:
            out, _ = await run(prompt, label)
        finally:
            root_logger.removeHandler(lines)
            root_logger.setLevel(level)
        return (list(kept) if out is not None else []), list(seen), [line for line in lines.lines if "Qwen Image Shift" in line]

    try:
        ours_latents, ours_calls, _ = await sample(one_pass(N(
            "BC_QwenImageShift", model=["1", 0], mode="fixed", shift=3.0, multiplier=1.0, shift_terminal=False, terminal=0.02,
            base_seq_len=256, max_seq_len=8192, base_shift=0.5, max_shift=0.9)), "qwen-shift-fixed")
        aura_latents, aura_calls, _ = await sample(one_pass(N("ModelSamplingAuraFlow", model=["1", 0], shift=3.0)), "qwen-shift-aura")

        two_pass = one_pass(N("BC_QwenImageShift", model=["1", 0], mode="dynamic", shift=3.0, multiplier=1.0, shift_terminal=True,
                              terminal=0.02, base_seq_len=256, max_seq_len=8192, base_shift=0.5, max_shift=0.9))
        two_pass["8"] = N("LatentUpscaleBy", samples=["6", 0], upscale_method="nearest-exact", scale_by=1.25)
        two_pass["9"] = N("KSampler", model=["3", 0], seed=1, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple",
                          positive=["4", 0], negative=["4", 0], latent_image=["8", 0], denoise=0.5)
        two_pass["10"] = N("BCTest_KeepLatent", samples=["9", 0])
        dyn_latents, dyn_calls, dyn_lines = await sample(two_pass, "qwen-shift-dynamic")
        dyn_models = list(models)

        def refine_shift(shift_terminal):
            return N("BC_QwenImageShift", model=["1", 0], mode="dynamic", shift=3.0, multiplier=1.0,
                     shift_terminal=shift_terminal, terminal=0.02, base_seq_len=256, max_seq_len=8192, base_shift=0.5,
                     max_shift=0.9, refine_threshold=500, refine_rate=0.17)

        refine = one_pass(refine_shift(True))
        refine["9"] = N("KSampler", model=["3", 0], seed=1, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple",
                        positive=["4", 0], negative=["4", 0], latent_image=["6", 0], denoise=0.5)
        refine["10"] = N("BCTest_KeepLatent", samples=["9", 0])
        _, ref_calls, ref_lines = await sample(refine, "qwen-shift-refine")

        def advanced(latent, add_noise, start, end, leftover):
            return N("KSamplerAdvanced", model=["3", 0], add_noise=add_noise, noise_seed=0, steps=8, cfg=1.0,
                     sampler_name="euler", scheduler="simple", positive=["4", 0], negative=["4", 0], latent_image=latent,
                     start_at_step=start, end_at_step=end, return_with_leftover_noise=leftover)

        split = one_pass(refine_shift(False))
        split["6"] = advanced(["5", 0], "enable", 0, 4, "enable")
        split["9"] = advanced(["6", 0], "disable", 4, 10000, "disable")
        split["10"] = N("BCTest_KeepLatent", samples=["9", 0])
        _, split_calls, split_lines = await sample(split, "qwen-shift-split")
    finally:
        for key in ("BCTest_WanCond", "BCTest_KeepLatent", "BCTest_RecordRun"):
            del NODE_CLASS_MAPPINGS[key]

    lightning = DIFFUSERS["lightning_1328x1328_8"][5]
    schedule = ours_calls[0][1] if ours_calls else []
    check("QwenImageShift: fixed 3, shift_terminal off: one KSampler run has ModelSamplingAuraFlow's schedule and "
          "model calls, and a bit-identical latent",
          len(ours_calls) == 8 and ours_calls == aura_calls and len(ours_latents) == 1 and len(aura_latents) == 1
          and torch.equal(ours_latents[0], aura_latents[0]), f"{ours_calls} {aura_calls}")
    check("QwenImageShift: fixed 3, shift_terminal off is Qwen-Image-Lightning's diffusers schedule (simple, 8 steps)",
          close(schedule, lightning), f"{schedule} {lightning}")

    _, _, _, seq1, mu1, ref1 = DIFFUSERS["512x384_8_terminal"]
    _, _, _, seq2, mu2, ref2 = DIFFUSERS["640x480_8_terminal"]
    first, second = dyn_calls[:8], dyn_calls[8:]
    check("QwenImageShift: dynamic, two passes on one model: 8 + 4 model calls, both latents kept",
          len(first) == 8 and len(second) == 4 and sorted(tuple(x.shape[-2:]) for x in dyn_latents) == [(48, 64), (60, 80)],
          f"{len(dyn_calls)} {[tuple(x.shape) for x in dyn_latents]}")
    check("QwenImageShift: dynamic, pass 1 (512x384, 768 tokens) has diffusers' schedule and the model is called at it",
          len(first) == 8 and all(close(s, ref1) for _, s, _ in first)
          and all(math.isclose(sigma, ref1[i], abs_tol=ATOL) for i, (sigma, _, _) in enumerate(first)),
          f"{first and first[0][1]} {ref1}")
    check("QwenImageShift: dynamic, pass 2 (1.25x, 1200 tokens, denoise 0.5) has the tail of diffusers' 8-step schedule",
          len(second) == 4 and all(close(s, ref2[-5:]) for _, s, _ in second)
          and all(math.isclose(sigma, ref2[-5 + i], abs_tol=ATOL) for i, (sigma, _, _) in enumerate(second)),
          f"{second and second[0][1]} {ref2[-5:]}")
    check("QwenImageShift: dynamic: model_sampling has each run's shift (e^mu) during it and 1 after",
          len(dyn_calls) == 12 and all(math.isclose(s, math.exp(mu1), rel_tol=1e-12) for _, _, s in first)
          and all(math.isclose(s, math.exp(mu2), rel_tol=1e-12) for _, _, s in second)
          and len(dyn_models) == 1 and dyn_models[0].get_model_object("model_sampling").shift == 1.0,
          f"{[s for _, _, s in dyn_calls]} {math.exp(mu1)} {math.exp(mu2)}")
    check("QwenImageShift: dynamic: one console line per run with its size, refine state, tokens, mu and shift",
          dyn_lines == [f"[BCNodes] Qwen Image Shift: latent 64x48, refine: no, tokens {seq1}, mu {mu1:.4f}, "
                        f"shift {math.exp(mu1):.4f}",
                        f"[BCNodes] Qwen Image Shift: latent 80x60, refine: yes, tokens {seq2} <= threshold 10816, "
                        f"mu {mu2:.4f}, shift {math.exp(mu2):.4f}"],
          f"{dyn_lines}")

    def line_mu(tokens):
        return 0.5 + (0.9 - 0.5) * (tokens - 256) / (8192 - 256)

    def shifted(shift, t, terminal):
        """The flow shift of the shift-1 grid t (ending in 0), then the stretch to `terminal` (or None)."""
        out = [shift * x / (1 + (shift - 1) * x) for x in t]
        if terminal is None:
            return out
        factor = (1 - out[-2]) / (1 - terminal)
        return [1 - (1 - x) / factor for x in out[:-1]] + [0.0]

    t8 = [1 - i / 8 for i in range(8)] + [0.0]
    mu_r = line_mu(500 + 0.17 * (seq1 - 500))
    refine_ref = shifted(math.exp(mu_r), t8[-5:], 0.02)
    first, second = ref_calls[:8], ref_calls[8:]
    check("QwenImageShift: refine_threshold 500: denoise 1 (768 tokens) keeps diffusers' schedule and its own shift",
          len(first) == 8 and all(close(s, ref1) and math.isclose(shift, math.exp(mu1), rel_tol=1e-12)
                                  for _, s, shift in first), f"{first and first[0]} {ref1}")
    check("QwenImageShift: refine_threshold 500: denoise 0.5 on new noise is a refine pass, mu at 500 + 0.17 x "
          "(768 - 500) tokens, the model called at its schedule",
          len(second) == 4 and all(close(s, refine_ref) and math.isclose(shift, math.exp(mu_r), rel_tol=1e-12)
                                   for _, s, shift in second)
          and all(math.isclose(sigma, refine_ref[i], abs_tol=ATOL) for i, (sigma, _, _) in enumerate(second)),
          f"{second and second[0]} {refine_ref} {math.exp(mu_r)}")
    check("QwenImageShift: refine pass console lines",
          ref_lines == [f"[BCNodes] Qwen Image Shift: latent 64x48, refine: no, tokens {seq1}, mu {mu1:.4f}, "
                        f"shift {math.exp(mu1):.4f}",
                        f"[BCNodes] Qwen Image Shift: latent 64x48, refine: yes, tokens {seq1}, threshold 500, rate 0.17, "
                        f"mu {mu_r:.4f}, shift {math.exp(mu_r):.4f}"], f"{ref_lines}")
    own = shifted(math.exp(mu1), t8, None)
    head, tail = split_calls[:4], split_calls[4:]
    check("QwenImageShift: KSamplerAdvanced split at step 4 of 8 (add_noise off later): no refine pass, both parts "
          "at the latent's own shift and schedule",
          len(head) == 4 and len(tail) == 4
          and all(close(s, own[:5]) and math.isclose(shift, math.exp(mu1), rel_tol=1e-12) for _, s, shift in head)
          and all(close(s, own[4:]) and math.isclose(shift, math.exp(mu1), rel_tol=1e-12) for _, s, shift in tail)
          and split_lines == [f"[BCNodes] Qwen Image Shift: latent 64x48, refine: no, tokens {seq1}, mu {mu1:.4f}, "
                              f"shift {math.exp(mu1):.4f}"] * 2,
          f"{head and head[0]} {tail and tail[0]} {own} {split_lines}")


async def krea2_stages():
    """Krea 2 Shift and the Krea Two-Stage Sampler inside ComfyUI, through validate_prompt + PromptExecutor, a tiny
    Wan 2.1 (a Wan 2.1 latent, as Krea 2's) standing in for Krea 2. One model with Krea 2 Shift auto in both stages:
    stage 1 at cfg 4 (Raw's mu for the 512x384 latent), stage 2 at cfg 1 (Turbo's 1.15), simple, 8 steps each,
    handoff 25%. Each run's schedule is the official one for its mu (the scheduler's grid shifted), model_sampling has
    the run's mu during it and 0 after; carry_leftover (no resize): stage 2's schedule starts at the sigma stage 1's
    ended at, and its model calls are at stage 2's own planned steps; fresh_high_res (final 640 px wide): stage 1 ends
    at 0, stage 2 on the 80x60 latent starts at the handoff sigma. One console line per sampler and per run.
    With a tiny Wan 2.1 VAE linked (no stamp: both images wanted), carry_leftover: one more stage 1 model call, at the
    handoff sigma (a run from it to 0), whose denoised output decoded is stage1_image; final_image is core's VAE
    decode of the output latent."""
    import comfy.ldm.wan.vae
    import comfy.sd
    import comfy.utils
    import folder_paths
    import torch
    from comfy.model_sampling import time_snr_shift
    from safetensors.torch import save_file

    kept = tiny_wan("tiny_krea_wan.safetensors")
    seen = []  # (sigma the model got, the run's schedule, model_sampling's shift, input, denoised) per model call
    models = []
    images = {}
    vae_root = tempfile.mkdtemp(prefix="bcnodes_krea_stages_vae_")
    os.makedirs(os.path.join(vae_root, "vae"))
    folder_paths.add_model_folder_path("vae", os.path.join(vae_root, "vae"))
    vae_path = os.path.join(vae_root, "vae", "tiny_krea_stages_vae.safetensors")
    generator = torch.Generator().manual_seed(6)
    vae_net = comfy.ldm.wan.vae.WanVAE(dim=16, z_dim=16, temperal_downsample=[False, True, True])
    save_file({key: torch.ones(t.shape) if key.endswith("gamma") else torch.randn(t.shape, generator=generator) * 0.05
               for key, t in vae_net.state_dict().items()}, vae_path)

    class KeepImage:
        """A test-only output node: keeps the image it gets under `key`."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        CATEGORY = "testing"
        OUTPUT_NODE = True

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"value": ("IMAGE",), "key": ("STRING", {"default": ""})}}

        def keep(self, value, key):
            images[key] = value
            return {}

    NODE_CLASS_MAPPINGS["BCTest_KreaKeepImage"] = KeepImage

    class RecordRun:
        """A test-only node: records each model call's sigma, the run's schedule and model_sampling's shift."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            def record(apply_model, args):
                out = apply_model(args["input"], args["timestep"], **args["c"])
                seen.append((float(args["timestep"].max()), args["c"]["transformer_options"]["sample_sigmas"].tolist(),
                             apply_model.__self__.model_sampling.shift, args["input"].clone(), out.clone()))
                return out

            models.append(model)
            patched = model.clone()
            patched.set_model_unet_function_wrapper(record)
            return (patched,)

    NODE_CLASS_MAPPINGS["BCTest_KreaRecordRun"] = RecordRun

    def prompt(final_width, vae=False):
        graph = {
            "1": N("UNETLoader", unet_name="tiny_krea_wan.safetensors", weight_dtype="default"),
            "2": N("BC_Krea2Shift", model=["1", 0], mode="auto", mu=1.15),
            "3": N("BCTest_KreaRecordRun", model=["2", 0]),
            "4": N("BCTest_WanCond"),
            "5": N("EmptyHunyuanLatentVideo", width=512, height=384, length=1, batch_size=1),
            "6": N("BC_KreaTwoStageSampler", stage1_model=["3", 0], stage2_model=["3", 0], positive=["4", 0],
                   negative=["4", 0], latent_image=["5", 0], seed=0, handoff_percent=25.0, stage1_steps=8,
                   stage1_cfg=4.0, stage1_sampler_name="euler", stage1_scheduler="simple", stage2_steps=8,
                   stage2_cfg=1.0, stage2_sampler_name="euler", stage2_scheduler="simple", final_width=final_width,
                   final_height=0, upscale_method="bislerp"),
            "7": N("BCTest_KeepLatent", samples=["6", 0]),
        }
        if vae:
            graph["8"] = N("VAELoader", vae_name="tiny_krea_stages_vae.safetensors")
            graph["6"]["inputs"]["vae"] = ["8", 0]
            graph["9"] = N("BCTest_KreaKeepImage", value=["6", 1], key="stage1")
            graph["10"] = N("BCTest_KreaKeepImage", value=["6", 2], key="final")
        return graph

    async def sample(final_width, label, vae=False):
        kept.clear()
        seen.clear()
        models.clear()
        images.clear()
        lines, root_logger = Lines(), logging.getLogger()
        level = root_logger.level
        root_logger.addHandler(lines)
        root_logger.setLevel(logging.INFO)
        try:
            out, _ = await run(prompt(final_width, vae), label)
        finally:
            root_logger.removeHandler(lines)
            root_logger.setLevel(level)
        return out, list(kept), list(seen), [line for line in lines.lines if "Krea" in line]

    try:
        carry = await sample(0, "krea2-stages-carry")
        fresh = await sample(640, "krea2-stages-fresh")
        with_images = await sample(0, "krea2-stages-images", vae=True)
        stage_model = models[0].model if models else None
    finally:
        for key in ("BCTest_WanCond", "BCTest_KeepLatent", "BCTest_KreaRecordRun", "BCTest_KreaKeepImage"):
            del NODE_CLASS_MAPPINGS[key]

    raw = 0.5 + 0.65 * (24 * 32 - 256) / (6400 - 256)  # 512x384: 768 tokens
    grid = torch.linspace(1, 0, 9)
    plan_1 = time_snr_shift(math.exp(raw), grid).tolist()
    plan_2 = time_snr_shift(math.exp(1.15), grid).tolist()
    # stage 1 to round(8 x 25%) = step 2; stage 2 from its step nearest that sigma
    boundary = plan_1[2]
    start = min((i for i in range(1, 8) if plan_2[i - 1] > boundary), key=lambda i: abs(plan_2[i] - boundary))
    want_2 = [boundary] + plan_2[start + 1:]

    def close(a, b):
        return len(a) == len(b) and all(abs(x - y) <= 1e-5 for x, y in zip(a, b))

    out, latents, calls, lines = carry
    first = [c for c in calls if math.isclose(c[2], raw, rel_tol=1e-9)]
    second = [c for c in calls if math.isclose(c[2], 1.15, rel_tol=1e-9)]
    check("Krea Two-Stage Sampler under Krea 2 Shift auto: the prompt runs, stage 1 (cfg 4) at Raw's mu for 512x384, "
          "stage 2 (cfg 1) at Turbo's 1.15, every call in one of them",
          out is not None and len(latents) == 1 and len(first) == 2 and len(first) + len(second) == len(calls),
          f"{[(round(c[0], 5), c[2]) for c in calls]}")
    check("Krea Two-Stage Sampler: stage 1's run is the official Raw schedule to the handoff, the model called at it",
          bool(first) and close(first[0][1], plan_1[:3]) and close([c[0] for c in first], plan_1[:2]),
          f"{first and first[0][1]} {plan_1[:3]}")
    check("Krea Two-Stage Sampler: carry_leftover: stage 2 starts at the sigma stage 1 ended at, then Turbo's own steps",
          bool(second) and close(second[0][1], want_2) and abs(second[0][1][0] - first[0][1][-1]) <= 1e-6
          and close([c[0] for c in second], want_2[:-1]), f"{second and second[0][1]} {want_2}")
    check("Krea 2 Shift: model_sampling back at mu 0 after the runs",
          len(models) == 1 and models[0].get_model_object("model_sampling").shift == 0.0,
          f"{[m.get_model_object('model_sampling').shift for m in models]}")
    check("Krea Two-Stage Sampler: one sampler line (carry_leftover) and one Krea 2 Shift line per run",
          sum("Krea Two-Stage Sampler: stage1_end=2" in line and "carry_leftover" in line for line in lines) == 1
          and sum("Krea 2 Shift: auto -> raw (cfg 4)" in line for line in lines) == 1
          and sum("Krea 2 Shift: auto -> turbo (cfg 1)" in line for line in lines) == 1, f"{lines}")

    out, latents, calls, lines = fresh
    first = [c for c in calls if math.isclose(c[2], raw, rel_tol=1e-9)]
    second = [c for c in calls if math.isclose(c[2], 1.15, rel_tol=1e-9)]
    check("Krea Two-Stage Sampler: fresh_high_res (640 wide): stage 1 ends at 0, stage 2 on the 80x60 latent starts at "
          "the handoff sigma",
          out is not None and len(latents) == 1 and tuple(latents[0].shape[-2:]) == (60, 80) and bool(first)
          and first[0][1][-1] == 0.0 and close(first[0][1][:-1], plan_1[:2]) and bool(second)
          and close(second[0][1], want_2) and any("fresh_high_res" in line for line in lines),
          f"{first and first[0][1]} {second and second[0][1]} {latents and latents[0].shape} {lines}")

    out, latents, calls, lines = with_images
    first = [c for c in calls if math.isclose(c[2], raw, rel_tol=1e-9)]
    second = [c for c in calls if math.isclose(c[2], 1.15, rel_tol=1e-9)]
    x0_calls = first[2:]
    check("Krea Two-Stage Sampler with a vae, carry_leftover: one more stage 1 model call, at the handoff sigma, in a "
          "run from it to 0; stage 2 as without the vae",
          out is not None and len(first) == 3 and len(x0_calls) == 1 and abs(x0_calls[0][0] - boundary) <= 1e-5
          and close(x0_calls[0][1], [boundary, 0.0]) and bool(second) and close(second[0][1], want_2),
          f"{[(round(c[0], 5), c[1], c[2]) for c in calls]}")
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    def decoded(latent):
        with torch.no_grad():  # the executor's outputs are inference tensors; under --cpu the weights track grad
            pixels = vae.decode(latent)
        return pixels.reshape(-1, *pixels.shape[-3:])

    stage1, final = images.get("stage1"), images.get("final")
    by_hand = decoded(stage_model.process_latent_out(x0_calls[0][4][:1])) if x0_calls and stage_model else None
    check("Krea Two-Stage Sampler: stage1_image is the decode of stage 1's denoised output at the handoff sigma, at "
          "stage 1's size",
          stage1 is not None and by_hand is not None and tuple(stage1.shape) == (1, 384, 512, 3)
          and torch.allclose(stage1, by_hand, atol=1e-4),
          f"{None if stage1 is None else (tuple(stage1.shape), float((stage1 - by_hand).abs().max()))}")
    check("Krea Two-Stage Sampler: final_image is core's VAE decode of the output latent",
          final is not None and len(latents) == 1 and torch.equal(final, decoded(latents[0])),
          f"{None if final is None else tuple(final.shape)}")


def tiny_krea2(name):
    """A tiny Krea 2 (core's SingleStreamDiT: 256 features, two blocks, two text layers of 40, random weights) saved as
    diffusion_models/<name>, which core's loader detects as Krea 2. -> its conditioning width (txtlayers x txtdim)."""
    import comfy.ops
    import folder_paths
    import torch
    from comfy.ldm.krea2.model import SingleStreamDiT
    from safetensors.torch import save_file

    root = tempfile.mkdtemp(prefix="bcnodes_krea2_")
    os.makedirs(os.path.join(root, "diffusion_models"))
    folder_paths.add_model_folder_path("diffusion_models", os.path.join(root, "diffusion_models"))
    net = SingleStreamDiT(features=256, heads=2, kvheads=1, layers=2, txtlayers=2, txtdim=40,
                          operations=comfy.ops.disable_weight_init)
    generator = torch.Generator().manual_seed(0)
    save_file({key: torch.randn(t.shape, generator=generator) * 0.05 for key, t in net.state_dict().items()},
              os.path.join(root, "diffusion_models", name))
    return 2 * 40


KREA2_TINY_LINEARS = {"attn.wq": (256, 256), "attn.wk": (128, 256), "attn.wv": (128, 256), "attn.wo": (256, 256),
                      "attn.gate": (256, 256), "mlp.up": (768, 256), "mlp.gate": (768, 256),
                      "mlp.down": (256, 768)}  # each block's linears in tiny_krea2: (out, in)


def tiny_krea2_control_lora(path):
    """A tiny Krea 2 control LoRA for tiny_krea2's model saved at `path`: rank 4 on the eight linears of both blocks, a
    trained 2 x 64-wide first. -> its state dict."""
    import torch
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(3)
    control_sd = {"first.weight": torch.randn(256, 128, generator=generator) * 0.05,
                  "first.bias": torch.randn(256, generator=generator) * 0.05}
    for block in range(2):
        for target, (out, inp) in KREA2_TINY_LINEARS.items():
            control_sd[f"blocks.{block}.{target}.A"] = torch.randn(4, inp, generator=generator) * 0.05
            control_sd[f"blocks.{block}.{target}.B"] = torch.randn(out, 4, generator=generator) * 0.05
    save_file(control_sd, path)
    return control_sd


def krea2_control_reference(name, control_sd, lora_strength, strength):
    """The control LoRA's mechanism by hand on core's SingleStreamDiT with the weights of diffusion_models/<name>: the
    block weights merged with lora_strength x B . A, first a 128-wide linear with the trained weight (its control half
    x strength) and bias, for [noisy, control] on the channels; float32, eval."""
    import comfy.ops
    import comfy.utils
    import folder_paths
    import torch
    from comfy.ldm.krea2.model import SingleStreamDiT

    reference = SingleStreamDiT(features=256, heads=2, kvheads=1, layers=2, txtlayers=2, txtdim=40,
                                operations=comfy.ops.disable_weight_init)
    state = comfy.utils.load_torch_file(folder_paths.get_full_path("diffusion_models", name))
    for block in range(2):
        for target in KREA2_TINY_LINEARS:
            key = f"blocks.{block}.{target}"
            state[f"{key}.weight"] = state[f"{key}.weight"] + lora_strength * control_sd[f"{key}.B"] @ control_sd[f"{key}.A"]
    reference.load_state_dict(state)
    first = torch.nn.Linear(128, 256)
    with torch.no_grad():
        first.weight.copy_(torch.cat([control_sd["first.weight"][:, :64],
                                      strength * control_sd["first.weight"][:, 64:]], 1))
        first.bias.copy_(control_sd["first.bias"])
    reference.first = first
    return reference.float().eval()


async def krea2_edit():
    """Krea 2 Ostris Edit Model Patch inside ComfyUI, through validate_prompt + PromptExecutor, on a tiny Krea 2 with a
    reference latent from core's ReferenceLatent (cfg 1, 4 steps):
      - core's Krea 2 drops reference latents that carry no method: ReferenceLatent alone samples as no reference;
      - kv_cache off: the patch makes them count, bit-identical to core's Edit Model Reference Method
        index_timestep_zero without the patch;
      - kv_cache on: one reference pass per run, the cache empty after it, and the latent equal to core's joint pass
        with the reference tokens attending only to each other (an attn1 mask), the attention a kv_cache LoRA learns;
        it differs from the joint pass without the mask."""
    import importlib

    import torch

    width = tiny_krea2("tiny_krea2_edit.safetensors")
    kept, models = {}, []

    class Cond:
        """A test-only node: a fixed random Krea 2 text conditioning (8 tokens)."""
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ([[torch.randn(1, 8, width, generator=torch.Generator().manual_seed(1)), {}]],)

    class RefLatent:
        """A test-only node: a fixed random reference latent, 48 x 64 pixels (a 5-D Wan 2.1 latent, as a VAE gives)."""
        RETURN_TYPES = ("LATENT",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ({"samples": torch.randn(1, 16, 1, 6, 8, generator=torch.Generator().manual_seed(2))},)

    class Isolate:
        """A test-only node: an attn1 patch masking the reference tokens (the last ones) from the others, so they attend
        only to each other; keeps the model it gives."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            def mask(q, k, v, pe, attn_mask, extra_options):  # core's model passes all three
                refs = sum(extra_options.get("reference_image_num_tokens", []))
                length = k.shape[2]
                m = torch.zeros(length, length, dtype=q.dtype, device=q.device)
                m[length - refs:, :length - refs] = torch.finfo(q.dtype).min
                return {"attn_mask": m}

            patched = model.clone()
            patched.set_model_attn1_patch(mask)
            return (patched,)

    class Keep:
        """A test-only output node: keeps the latent and the model by key."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"samples": ("LATENT",), "model": ("MODEL",), "key": ("STRING", {"default": ""})}}

        def keep(self, samples, model, key):
            kept[key] = samples["samples"].clone()
            models.append(model)
            return {}

    test_nodes = {"BCTest_KreaCond": Cond, "BCTest_KreaRefLatent": RefLatent, "BCTest_KreaIsolate": Isolate,
                  "BCTest_KreaKeep": Keep}
    NODE_CLASS_MAPPINGS.update(test_nodes)
    edit = importlib.import_module(
        NODE_CLASS_MAPPINGS["BC_Krea2OstrisEditModelPatch"].__module__.rsplit(".", 2)[0] + ".models.krea2.edit")
    precompute, passes = edit.precompute, []

    def counted(*args, **kwargs):
        passes.append(1)
        return precompute(*args, **kwargs)

    def prompt(key, model_chain, refs=True, method=False):
        p = {
            "1": N("UNETLoader", unet_name="tiny_krea2_edit.safetensors", weight_dtype="default"),
            "2": N("BCTest_KreaCond"),
            "3": N("BCTest_KreaRefLatent"),
            "4": N("ReferenceLatent", conditioning=["2", 0], latent=["3", 0]),
            "5": N("FluxKontextMultiReferenceLatentMethod", conditioning=["4", 0],
                   reference_latents_method="index_timestep_zero"),
            "6": N("EmptyHunyuanLatentVideo", width=128, height=96, length=1, batch_size=1),
        }
        model = ["1", 0]
        for i, (cls, inputs) in enumerate(model_chain):
            p[f"m{i}"] = N(cls, model=model, **inputs)
            model = [f"m{i}", 0]
        positive = ["5", 0] if method else ["4", 0] if refs else ["2", 0]
        p["7"] = N("KSampler", model=model, seed=0, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple",
                   positive=positive, negative=["2", 0], latent_image=["6", 0], denoise=1.0)
        p["8"] = N("BCTest_KreaKeep", samples=["7", 0], model=model, key=key)
        return p

    patch_off = ("BC_Krea2OstrisEditModelPatch", {"kv_cache": False})
    patch_on = ("BC_Krea2OstrisEditModelPatch", {"kv_cache": True})
    isolate = ("BCTest_KreaIsolate", {})
    outs = {}
    edit.precompute = counted
    try:
        for key, chain, kw in (("none", [], {"refs": False}), ("ignored", [], {}), ("core", [], {"method": True}),
                               ("patch", [patch_off], {}), ("joint_isolated", [isolate, patch_off], {}),
                               ("kv_cache", [patch_on], {})):
            passes.clear()
            outs[key] = (await run(prompt(key, chain, **kw), f"krea2-edit-{key}"))[0], len(passes)
    finally:
        edit.precompute = precompute
        for key in test_nodes:
            del NODE_CLASS_MAPPINGS[key]

    def diff(a, b):
        return float((kept[a] - kept[b]).abs().max()) if a in kept and b in kept else float("nan")

    check("Krea 2 Ostris Edit: every prompt runs on the tiny Krea 2",
          all(out is not None for out, _ in outs.values()) and len(kept) == 6, f"{sorted(kept)}")
    check("Krea 2 Ostris Edit: core drops a reference latent without a method (ReferenceLatent alone = no reference)",
          "none" in kept and "ignored" in kept and torch.equal(kept["none"], kept["ignored"]), f"{diff('none', 'ignored')}")
    check("Krea 2 Ostris Edit Model Patch, kv_cache off: the reference counts, bit-identical to core's "
          "index_timestep_zero method without the patch",
          "patch" in kept and "core" in kept and torch.equal(kept["patch"], kept["core"]) and diff("patch", "none") > 0,
          f"{diff('patch', 'core')} {diff('patch', 'none')}")
    scale = float(kept["joint_isolated"].abs().max()) if "joint_isolated" in kept else float("nan")
    check("Krea 2 Ostris Edit Model Patch, kv_cache on: equal to the joint pass with the reference tokens attending only "
          "to each other, unlike the joint pass without the mask",
          diff("kv_cache", "joint_isolated") <= 1e-4 * scale and diff("kv_cache", "patch") > 1e-3 * scale,
          f"{diff('kv_cache', 'joint_isolated')} {diff('kv_cache', 'patch')} {scale}")
    check("Krea 2 Ostris Edit Model Patch, kv_cache on: one reference pass for the 4-step run, none without kv_cache, "
          "the cache empty after the run",
          outs["kv_cache"][1] == 1 and outs["patch"][1] == 0
          and models[-1].get_wrappers("outer_sample", edit.WRAPPER_KEY)[0].cache.kv == {},
          f"{outs['kv_cache'][1]} {outs['patch'][1]}")


async def krea2_control():
    """The Krea 2 control LoRA nodes inside ComfyUI, through validate_prompt + PromptExecutor, on a tiny Krea 2 with a
    tiny control LoRA (rank 4 on the eight linears of both blocks, a trained 2 x 64-wide first) and a tiny Wan 2.1 VAE:
      - Loader (strength 0.7) -> Apply (strength 0.8) -> KSampler: every model call's output equals the documented
        mechanism built by hand on core's model: the block weights merged with 0.7 x B . A, first a 128-wide linear
        with the trained weight (its control half x 0.8) and bias, the noisy latent and the control latent
        (process_latent_in) concatenated on the channels;
      - the loader's model sampled again in the same prompt, after it, without Loader and Apply: bit-identical to a
        fresh model (nothing of the control is left on it);
      - the loader without Apply stops naming the missing control latent; Apply without the loader stops;
      - Image Encode: each image of a batch encoded on its own, bit-identical to core's VAE Encode of that image
        (rgb, none); grayscale + per-image min-max + invert equal to core's encode of the image prepared by hand; an
        image of another size comes out at the latent's size."""
    import comfy.latent_formats
    import comfy.ldm.wan.vae
    import comfy.utils
    import folder_paths
    import torch
    from safetensors.torch import save_file

    width = tiny_krea2("tiny_krea2_control.safetensors")
    root = tempfile.mkdtemp(prefix="bcnodes_krea2_control_")
    for folder in ("loras", "vae"):
        os.makedirs(os.path.join(root, folder))
        folder_paths.add_model_folder_path(folder, os.path.join(root, folder))
    control_sd = tiny_krea2_control_lora(os.path.join(root, "loras", "tiny_krea2_control_lora.safetensors"))
    generator = torch.Generator().manual_seed(3)
    vae_net = comfy.ldm.wan.vae.WanVAE(dim=16, z_dim=16, temperal_downsample=[False, True, True])
    save_file({key: torch.ones(t.shape) if key.endswith("gamma") else torch.randn(t.shape, generator=generator) * 0.05
               for key, t in vae_net.state_dict().items()}, os.path.join(root, "vae", "tiny_krea2_vae.safetensors"))

    kept, calls = {}, []
    images = torch.rand(2, 96, 128, 3, generator=torch.Generator().manual_seed(4))
    other_size = torch.rand(1, 150, 200, 3, generator=torch.Generator().manual_seed(5))

    class Cond:
        """A test-only node: a fixed random Krea 2 text conditioning (8 tokens)."""
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ([[torch.randn(1, 8, width, generator=torch.Generator().manual_seed(1)), {}]],)

    class Images:
        """A test-only node: two fixed random 96 x 128 images (the 12 x 16 latent's size), or one of 150 x 200."""
        RETURN_TYPES = ("IMAGE",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"which": ("STRING", {"default": "pair"})}}

        def make(self, which):
            return ({"pair": images, "first": images[:1], "second": images[1:], "other": other_size}[which],)

    class Record:
        """A test-only node: a DIFFUSION_MODEL wrapper (outermost, put before the loader) recording each call's x,
        timesteps, context and output."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            from comfy.patcher_extension import WrappersMP

            def record(executor, x, timesteps, context, *args, **kwargs):
                out = executor(x, timesteps, context, *args, **kwargs)
                calls.append(tuple(t.detach().cpu() for t in (x, timesteps, context, out)))
                return out

            patched = model.clone()
            patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "bctest_record", record)
            return (patched,)

    class Keep:
        """A test-only output node: keeps the latent by key."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"samples": ("LATENT",), "key": ("STRING", {"default": ""})}}

        def keep(self, samples, key):
            kept[key] = samples["samples"].clone()
            return {}

    test_nodes = {"BCTest_KreaCond": Cond, "BCTest_KreaImages": Images, "BCTest_KreaRecord": Record,
                  "BCTest_KreaKeep": Keep}
    NODE_CLASS_MAPPINGS.update(test_nodes)

    def sampler(model, latent, seed=0):
        return N("KSampler", model=model, seed=seed, steps=3, cfg=1.0, sampler_name="euler", scheduler="simple",
                 positive=["2", 0], negative=["2", 0], latent_image=latent, denoise=1.0)

    base = {
        "1": N("UNETLoader", unet_name="tiny_krea2_control.safetensors", weight_dtype="default"),
        "2": N("BCTest_KreaCond"),
        "3": N("EmptyHunyuanLatentVideo", width=128, height=96, length=1, batch_size=1),
        "4": N("VAELoader", vae_name="tiny_krea2_vae.safetensors"),
    }
    control = dict(base, **{
        "5": N("BCTest_KreaImages", which="first"),
        "6": N("BC_Krea2ControlImageEncode", vae=["4", 0], image=["5", 0], latent=["3", 0], channel_mode="grayscale",
               normalize="per_image_minmax", invert=True),
        "7": N("BCTest_KreaRecord", model=["1", 0]),
        "8": N("BC_Krea2ControlLoRALoader", model=["7", 0], lora_name="tiny_krea2_control_lora.safetensors",
               strength=0.7),
        "9": N("BC_Krea2ControlApply", model=["8", 0], control_latent=["6", 0], strength=0.8),
        "10": sampler(["9", 0], ["3", 0]),
        "11": N("BCTest_KreaKeep", samples=["10", 0], key="control"),
        "12": N("BCTest_KreaKeep", samples=["6", 0], key="control_latent"),
        "13": N("LatentMultiply", samples=["10", 0], multiplier=0.0),
        "14": sampler(["1", 0], ["13", 0], seed=1),
        "15": N("BCTest_KreaKeep", samples=["14", 0], key="plain_after"),
    })
    plain = dict(base, **{"14": sampler(["1", 0], ["3", 0], seed=1), "15": N("BCTest_KreaKeep", samples=["14", 0], key="plain")})
    encode = dict(base, **{
        "5": N("BCTest_KreaImages", which="pair"),
        "6": N("BC_Krea2ControlImageEncode", vae=["4", 0], image=["5", 0], latent=["3", 0], channel_mode="rgb",
               normalize="none", invert=False),
        "7": N("BCTest_KreaKeep", samples=["6", 0], key="pair_rgb"),
        "8": N("BCTest_KreaImages", which="first"), "9": N("VAEEncode", pixels=["8", 0], vae=["4", 0]),
        "10": N("BCTest_KreaKeep", samples=["9", 0], key="core_first"),
        "11": N("BCTest_KreaImages", which="second"), "12": N("VAEEncode", pixels=["11", 0], vae=["4", 0]),
        "13": N("BCTest_KreaKeep", samples=["12", 0], key="core_second"),
        "14": N("BCTest_KreaImages", which="other"),
        "15": N("BC_Krea2ControlImageEncode", vae=["4", 0], image=["14", 0], latent=["3", 0], channel_mode="grayscale",
                normalize="per_image_minmax", invert=False),
        "16": N("BCTest_KreaKeep", samples=["15", 0], key="other_size"),
    })
    missing = dict(base, **{
        "8": N("BC_Krea2ControlLoRALoader", model=["1", 0], lora_name="tiny_krea2_control_lora.safetensors", strength=1.0),
        "10": sampler(["8", 0], ["3", 0]), "11": N("BCTest_KreaKeep", samples=["10", 0], key="missing")})
    no_loader = dict(base, **{
        "5": N("BCTest_KreaImages", which="first"),
        "6": N("BC_Krea2ControlImageEncode", vae=["4", 0], image=["5", 0], latent=["3", 0], channel_mode="grayscale",
               normalize="per_image_minmax", invert=False),
        "9": N("BC_Krea2ControlApply", model=["1", 0], control_latent=["6", 0], strength=1.0),
        "10": sampler(["9", 0], ["3", 0]), "11": N("BCTest_KreaKeep", samples=["10", 0], key="no_loader")})

    async def failing(prompt, label):
        server = Server()
        out, _ = await run(prompt, label, {"client_id": "test"}, server)
        return out, [data.get("exception_message", "") for event, data in server.events if event == "execution_error"]

    try:
        out_control, _ = await run(control, "krea2-control")
        out_plain, _ = await run(plain, "krea2-control-plain")
        out_encode, _ = await run(encode, "krea2-control-encode")
        out_missing, missing_errors = await failing(missing, "krea2-control-missing")
        out_no_loader, no_loader_errors = await failing(no_loader, "krea2-control-no-loader")
    finally:
        for key in test_nodes:
            del NODE_CLASS_MAPPINGS[key]

    # the documented mechanism by hand on core's model
    reference = krea2_control_reference("tiny_krea2_control.safetensors", control_sd, 0.7, 0.8)
    ctrl = comfy.latent_formats.Wan21().process_in(kept["control_latent"].float()).reshape(1, 16, 12, 16)
    worst, without, scale = 0.0, 0.0, 0.0
    with torch.no_grad():
        for x, t, context, out in calls:
            noisy = x.float().reshape(1, 16, 12, 16)
            want = reference(torch.cat([noisy, ctrl], 1), t.float(), context.float())
            blind = reference(torch.cat([noisy, torch.zeros_like(ctrl)], 1), t.float(), context.float())
            worst = max(worst, float((out.float().reshape(want.shape) - want).abs().max()))
            without = max(without, float((out.float().reshape(want.shape) - blind).abs().max()))
            scale = max(scale, float(want.abs().max()))
    tolerance = (1e-4 if calls and calls[0][0].dtype == torch.float32 else 2e-2) * scale
    dtype = calls[0][0].dtype if calls else None

    check("Krea 2 Control: Loader -> Apply -> KSampler runs, one recorded model call per step",
          out_control is not None and len(calls) == 3 and torch.isfinite(kept.get("control", torch.tensor(float("nan")))).all(),
          f"{len(calls)}")
    check(f"Krea 2 Control: every model call equals the block LoRA merged at 0.7 and the 128-wide trained first (control "
          f"half x 0.8) on [noisy, control] (model dtype {dtype}), and not the same with the control latent zeroed",
          bool(calls) and worst <= tolerance and without > 5 * tolerance, f"{worst} {without} {scale}")
    check("Krea 2 Control: the loader's model sampled again without the control is a fresh model's, bit for bit",
          out_plain is not None and "plain_after" in kept and torch.equal(kept["plain_after"], kept["plain"]),
          f"{sorted(kept)}")
    check("Krea 2 Control: the loader without Apply stops naming the missing control latent",
          out_missing is None and any("no control latent" in e and "Krea 2 Control Apply" in e for e in missing_errors),
          f"{missing_errors}")
    check("Krea 2 Control: Apply without the loader stops", out_no_loader is None
          and any(e.startswith("Krea 2 Control Apply: the model has no Krea 2 control LoRA") for e in no_loader_errors),
          f"{no_loader_errors}")
    pair = kept.get("pair_rgb")
    check("Krea 2 Control Image Encode: each image of a batch on its own, bit-identical to core's VAE Encode of it "
          "(rgb, none)",
          out_encode is not None and pair is not None and pair.shape[0] == 2
          and torch.equal(pair[:1], kept["core_first"]) and torch.equal(pair[1:], kept["core_second"]),
          f"{None if pair is None else pair.shape}")
    hand = 1.0 - (lambda g: (g - g.min()) / (g.max() - g.min() + 1e-6))(
        (images[:1] * torch.tensor([0.299, 0.587, 0.114])).sum(-1, keepdim=True).clamp(0, 1)).expand(1, 96, 128, 3)
    from comfy.sd import VAE
    by_hand = VAE(sd=comfy.utils.load_torch_file(os.path.join(root, "vae", "tiny_krea2_vae.safetensors"))).encode(hand)
    check("Krea 2 Control Image Encode: grayscale + per-image min-max + invert is core's encode of the image prepared "
          "by hand", "control_latent" in kept and torch.allclose(kept["control_latent"], by_hand, atol=1e-5),
          f"{float((kept['control_latent'] - by_hand).abs().max()) if 'control_latent' in kept else None}")
    check("Krea 2 Control Image Encode: a 150 x 200 image comes out at the 12 x 16 latent's size",
          "other_size" in kept and tuple(kept["other_size"].shape[-2:]) == (12, 16), f"{kept.get('other_size', torch.zeros(0)).shape}")


def tiny_krea2_plain_lora(path, seed):
    """A tiny plain Krea 2 LoRA for tiny_krea2's model at `path` (the pose and style files' layout): rank 4 lora_A /
    lora_B on the eight linears of both blocks, under diffusion_model."""
    import torch
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(seed)
    lora = {}
    for block in range(2):
        for target, (out, inp) in KREA2_TINY_LINEARS.items():
            key = f"diffusion_model.blocks.{block}.{target}"
            lora[f"{key}.lora_A.weight"] = torch.randn(4, inp, generator=generator) * 0.05
            lora[f"{key}.lora_B.weight"] = torch.randn(out, 4, generator=generator) * 0.05
    save_file(lora, path)


async def krea2_sampler():
    """Krea 2 Sampler inside ComfyUI, through validate_prompt + PromptExecutor, on a tiny Krea 2, a tiny Wan 2.1 VAE and
    tiny depth, pose and style LoRAs at the pack's names in a loras folder put first (nothing downloaded), a stand-in
    CLIP (each encode a seeded conditioning of its text and image count), a stand-in depth map (Depth Anything's
    estimate) and stand-in pose models (tests/_pose_fakes.py), each the same for the node and the chain; the model and
    core's LoRA merges in float32 (core merges a LoRA's difference in float16 on a GPU or MPS, lora_compute_dtype, and
    the windows' rows run beside the weights unmerged, so in half precision the merge's rounding would be measured):
      - control none, style off, cfg 1: the latent and the image bit-identical to Krea 2 Shift (auto) -> CLIPTextEncode
        -> ConditioningZeroOut -> KSampler -> VAE Decode -> VAE DeGrid (defaults);
      - depth + style, cfg 4.5, control_end 0.5 (2 of 3 steps), in one run (the depth control beside the weights in
        its window): the latent within 1e-4 of the split chain's Krea 2 Shift -> LoraLoaderModelOnly (style) -> Depth
        Anything at the latent's size -> Krea 2 Control (depth) -> Text Encode Krea 2 Ostris Edit (the style image)
        and CLIPTextEncode (the negative) -> KSamplerAdvanced steps 0-2 with the leftover noise -> KSamplerAdvanced on
        the style model from step 2, no new noise (the images are not compared: the VAE decodes in the device's half
        type);
      - pose, cfg 1, control_end 0.67 (2 of 3 steps), in one run: the latent within 1e-4 of KSamplerAdvanced steps 0-2
        on the pose chain (kv_cache, pose LoRA, the pose map's conditioning) then steps 2-3 on Krea 2 Shift with
        CLIPTextEncode;
      - style, cfg 1, style_start 0.34 (steps 2-3 of 3), in one run: the latent within 1e-4 of KSamplerAdvanced step
        0-1 on Krea 2 Shift with CLIPTextEncode then steps 1-3 on the style LoRA with the style image's encode;
      - pose, style off, cfg 1, control_end 1: equal to Krea 2 Shift -> Krea 2 Ostris Edit Model Patch (kv_cache) ->
        pose LoRA -> Image Resize to the latent's size (crop, centre) -> Pose Detection -> Text Encode Krea 2 Ostris
        Edit (the pose map) -> ConditioningZeroOut -> KSampler -> decode -> DeGrid; its model, positive and negative
        sampled again equal the plain chain (Krea 2 Shift -> CLIPTextEncode -> ConditioningZeroOut) (pose with style,
        the kv_cache for the pose map only: tests/layers/models/test_model_krea2_edit.py);
      - one encode of the positive for sampling: with pose on to the last step and positive unlinked the positive
        text is encoded once, linked twice (the link stamp reaches the CONDITIONING output)."""
    import importlib
    import zlib

    import comfy.ldm.wan.vae
    import comfy.model_management
    import comfy.sd
    import folder_paths
    import server
    import torch
    from safetensors.torch import save_file

    width = tiny_krea2("tiny_krea2_sampler.safetensors")
    root = tempfile.mkdtemp(prefix="bcnodes_krea2_sampler_")
    loras = os.path.join(root, "loras")
    os.makedirs(os.path.join(loras, "krea_2"))
    os.makedirs(os.path.join(root, "vae"))
    folder_paths.add_model_folder_path("loras", loras, is_default=True)  # before any real krea2 file
    folder_paths.add_model_folder_path("vae", os.path.join(root, "vae"))
    tiny_krea2_control_lora(os.path.join(loras, "krea_2", "krea2_depth_controlnet.safetensors"))
    tiny_krea2_plain_lora(os.path.join(loras, "krea_2", "krea2_pose_controlnet.safetensors"), 5)
    tiny_krea2_plain_lora(os.path.join(loras, "krea_2", "krea2_style_reference.safetensors"), 6)
    generator = torch.Generator().manual_seed(3)
    vae_net = comfy.ldm.wan.vae.WanVAE(dim=16, z_dim=16, temperal_downsample=[False, True, True])
    save_file({key: torch.ones(t.shape) if key.endswith("gamma") else torch.randn(t.shape, generator=generator) * 0.05
               for key, t in vae_net.state_dict().items()}, os.path.join(root, "vae", "tiny_krea2_sampler_vae.safetensors"))

    kept, encodes = {}, []
    control_image = torch.rand(1, 160, 120, 3, generator=torch.Generator().manual_seed(7))
    style_image = torch.rand(1, 64, 80, 3, generator=torch.Generator().manual_seed(8))

    class StandInClip:
        """Each encode a conditioning seeded by its text and image count; the texts are recorded."""

        def tokenize(self, text, **kwargs):
            return {"text": text, "images": len(kwargs.get("images", []))}

        def encode_from_tokens_scheduled(self, tokens):
            encodes.append(tokens["text"])
            seed = zlib.crc32(f"{tokens['text']}|{tokens['images']}".encode())
            return [[torch.randn(1, 8, width, generator=torch.Generator().manual_seed(seed)), {}]]

    class Clip:
        RETURN_TYPES = ("CLIP",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return (StandInClip(),)

    class Images:
        RETURN_TYPES = ("IMAGE",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"which": ("STRING", {"default": "control"})}}

        def make(self, which):
            return ({"control": control_image, "style": style_image}[which],)

    class Unet:
        """The tiny Krea 2 in float32 (UNETLoader's default is the device's half type)."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "load"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def load(self):
            path = folder_paths.get_full_path("diffusion_models", "tiny_krea2_sampler.safetensors")
            return (comfy.sd.load_diffusion_model(path, model_options={"dtype": torch.float32}),)

    class Keep:
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"key": ("STRING", {"default": ""})},
                    "optional": {"samples": ("LATENT",), "image": ("IMAGE",)}}

        def keep(self, key, samples=None, image=None):
            tensor = samples["samples"] if samples is not None else image
            if tensor is None:
                raise ValueError(f"BCTest_KSKeep {key!r}: link samples or image")
            kept[key] = tensor.clone()
            return {}

    test_nodes = {"BCTest_KSClip": Clip, "BCTest_KSImages": Images, "BCTest_KSKeep": Keep, "BCTest_KSUnet": Unet}
    NODE_CLASS_MAPPINGS.update(test_nodes)

    def fake_estimate(rgb, model, resolution, size):  # the sampler always asks for a size
        h, w = size
        ramp = torch.linspace(0.0, 1.0, w).view(1, 1, w, 1).expand(rgb.shape[0], h, w, 3)
        return (ramp * float(rgb.mean())).contiguous()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _pose_fakes import FakeDetector, FakePose

    pkg = NODE_CLASS_MAPPINGS["BC_Krea2Sampler"].__module__.rsplit(".", 2)[0]
    depth_pipe, pose_pipe, pose_loader = (importlib.import_module(f"{pkg}.{name}") for name in (
        "pipelines.depth_anything", "pipelines.pose", "models.pose.loader"))
    saved = (depth_pipe.estimate, pose_pipe._to_device, pose_loader.load_pose_models)
    depth_pipe.estimate = fake_estimate
    pose_pipe._to_device = lambda *models: None
    pose_loader.load_pose_models = lambda detector=True: (FakeDetector() if detector else None, FakePose())

    def node(control, style, cfg, seed=5, control_end=0.5, style_start=0.0):
        return N("BC_Krea2Sampler", model=["1", 0], clip=["2", 0], vae=["4", 0], latent=["3", 0], seed=seed,
                 preset="turbo", steps=3, cfg=cfg, sampler_name="euler", scheduler="simple", control=control,
                 control_strength=0.7, control_end=control_end, style=style, style_strength=0.6, degrid=True,
                 positive="a dancer on a roof", negative="blurry", style_start=style_start, style_end=1.0,
                 control_image=["5", 0], style_image=["6", 0])

    def advanced(model, positive, negative, cfg, latent, start, end, noise):
        return N("KSamplerAdvanced", model=model, add_noise="enable" if noise else "disable", noise_seed=5, steps=3,
                 cfg=cfg, sampler_name="euler", scheduler="simple", positive=positive, negative=negative,
                 latent_image=latent, start_at_step=start, end_at_step=end,
                 return_with_leftover_noise="enable" if end < 3 else "disable")

    def ksampler(model, positive, negative, cfg, seed=5):
        return N("KSampler", model=model, seed=seed, steps=3, cfg=cfg, sampler_name="euler", scheduler="simple",
                 positive=positive, negative=negative, latent_image=["3", 0], denoise=1.0)

    def finish(prompt, first, sampled, key):
        prompt[first] = N("VAEDecode", samples=[sampled, 0], vae=["4", 0])
        prompt[str(int(first) + 1)] = N("BC_VAEDeGrid", image=[first, 0], enabled=True, mode="auto", limit=0.02,
                                        skip_when_clean=True)
        prompt[str(int(first) + 2)] = N("BCTest_KSKeep", key=f"{key}_latent", samples=[sampled, 0])
        prompt[str(int(first) + 3)] = N("BCTest_KSKeep", key=f"{key}_image", image=[str(int(first) + 1), 0])

    base = {
        "1": N("BCTest_KSUnet"),
        "2": N("BCTest_KSClip"),
        "3": N("EmptyHunyuanLatentVideo", width=128, height=96, length=1, batch_size=1),
        "4": N("VAELoader", vae_name="tiny_krea2_sampler_vae.safetensors"),
        "5": N("BCTest_KSImages", which="control"), "6": N("BCTest_KSImages", which="style"),
        "7": N("BC_Krea2Shift", model=["1", 0], mode="auto", mu=1.15),
        "8": N("PrimitiveInt", value=128), "9": N("PrimitiveInt", value=96),
    }
    style_lora = N("LoraLoaderModelOnly", model=["7", 0], lora_name="krea_2/krea2_style_reference.safetensors",
                   strength_model=0.6)
    plain = dict(base, **{
        "10": node("none", False, 1.0),
        "11": N("BCTest_KSKeep", key="node_latent", samples=["10", 1]), "12": N("BCTest_KSKeep", key="node_image", image=["10", 0]),
        "20": N("CLIPTextEncode", clip=["2", 0], text="a dancer on a roof"),
        "21": N("ConditioningZeroOut", conditioning=["20", 0]),
        "22": ksampler(["7", 0], ["20", 0], ["21", 0], 1.0),
    })
    finish(plain, "23", "22", "chain")
    depth = dict(base, **{
        "10": node("depth", True, 4.5),
        "11": N("BCTest_KSKeep", key="node_latent", samples=["10", 1]), "12": N("BCTest_KSKeep", key="node_image", image=["10", 0]),
        "20": style_lora,
        "21": N("BC_DepthAnythingV2", image=["5", 0], resolution=518, model="v2-small", width=["8", 0], height=["9", 0]),
        "22": N("BC_Krea2Control", model=["20", 0], clip=["2", 0], vae=["4", 0], latent=["3", 0], prompt="unused",
                control_type="depth", strength=0.7, control_image=["21", 0]),
        "23": N("BC_TextEncodeKrea2OstrisEdit", clip=["2", 0], prompt="a dancer on a roof", vae=["4", 0], image1=["6", 0]),
        "24": N("CLIPTextEncode", clip=["2", 0], text="blurry"),
        "25": advanced(["22", 0], ["23", 0], ["24", 0], 4.5, ["3", 0], 0, 2, True),
        "30": advanced(["20", 0], ["23", 0], ["24", 0], 4.5, ["25", 0], 2, 10000, False),
    })
    finish(depth, "26", "30", "chain")
    pose = dict(base, **{
        "10": node("pose", False, 1.0, control_end=1.0),
        "11": N("BCTest_KSKeep", key="node_latent", samples=["10", 1]), "12": N("BCTest_KSKeep", key="node_image", image=["10", 0]),
        "13": ksampler(["10", 2], ["10", 3], ["10", 4], 1.0, seed=6),
        "14": N("BCTest_KSKeep", key="node_detail", samples=["13", 0]),
        "40": N("BC_Krea2OstrisEditModelPatch", model=["7", 0], kv_cache=True),
        "21": N("LoraLoaderModelOnly", model=["40", 0], lora_name="krea_2/krea2_pose_controlnet.safetensors",
                strength_model=0.7),
        "41": N("BC_ImageResize", image=["5", 0], width=["8", 0], height=["9", 0], upscale_method="bicubic",
                keep_proportion="crop", pad_color="0, 0, 0", crop_position="center", divisible_by=1, device="cpu"),
        "22": N("BC_PoseDetection", images=["41", 0], body_stick_width=-1, hand_stick_width=-1, draw_head=True,
                draw_threshold=0.5),
        "23": N("BC_TextEncodeKrea2OstrisEdit", clip=["2", 0], prompt="a dancer on a roof", vae=["4", 0],
                image1=["22", 0]),
        "24": N("ConditioningZeroOut", conditioning=["23", 0]),
        "25": ksampler(["21", 0], ["23", 0], ["24", 0], 1.0),
        "30": N("CLIPTextEncode", clip=["2", 0], text="a dancer on a roof"),
        "31": N("ConditioningZeroOut", conditioning=["30", 0]),
        "32": ksampler(["7", 0], ["30", 0], ["31", 0], 1.0, seed=6),
        "33": N("BCTest_KSKeep", key="chain_detail", samples=["32", 0]),
    })
    finish(pose, "26", "25", "chain")
    pose_window = dict(base, **{
        "10": node("pose", False, 1.0, control_end=0.67),
        "11": N("BCTest_KSKeep", key="node_latent", samples=["10", 1]), "12": N("BCTest_KSKeep", key="node_image", image=["10", 0]),
        **{k: pose[k] for k in ("40", "21", "41", "22", "23", "24", "30", "31")},
        "25": advanced(["21", 0], ["23", 0], ["24", 0], 1.0, ["3", 0], 0, 2, True),
        "32": advanced(["7", 0], ["30", 0], ["31", 0], 1.0, ["25", 0], 2, 10000, False),
    })
    finish(pose_window, "26", "32", "chain")
    style_window = dict(base, **{
        "10": node("none", True, 1.0, style_start=0.34),
        "11": N("BCTest_KSKeep", key="node_latent", samples=["10", 1]), "12": N("BCTest_KSKeep", key="node_image", image=["10", 0]),
        "20": style_lora,
        "21": N("CLIPTextEncode", clip=["2", 0], text="a dancer on a roof"),
        "22": N("ConditioningZeroOut", conditioning=["21", 0]),
        "23": N("BC_TextEncodeKrea2OstrisEdit", clip=["2", 0], prompt="a dancer on a roof", vae=["4", 0], image1=["6", 0]),
        "24": N("ConditioningZeroOut", conditioning=["23", 0]),
        "25": advanced(["7", 0], ["21", 0], ["22", 0], 1.0, ["3", 0], 0, 1, True),
        "30": advanced(["20", 0], ["23", 0], ["24", 0], 1.0, ["25", 0], 1, 10000, False),
    })
    finish(style_window, "26", "30", "chain")
    alone = {key: base[key] for key in ("1", "2", "3", "4", "5", "6")}
    alone.update({"10": node("pose", True, 1.0, control_end=1.0), "11": N("BCTest_KSKeep", key="alone", image=["10", 0])})
    linked = dict(alone, **{"12": ksampler(["10", 2], ["10", 3], ["10", 4], 1.0),
                            "13": N("BCTest_KSKeep", key="linked", samples=["12", 0])})

    def same_run(tolerance):
        if "node_latent" not in kept or "chain_latent" not in kept:
            return False
        if tolerance is None:
            return (torch.equal(kept["node_latent"], kept["chain_latent"]) and "node_image" in kept
                    and "chain_image" in kept and torch.equal(kept["node_image"], kept["chain_image"]))
        # the latent only: the VAE decodes in the device's half type (float16 on MPS), where the latents' float32
        # rounding becomes a few half steps; the decode and DeGrid are the same code, bit-identical in the cases above
        return torch.allclose(kept["node_latent"], kept["chain_latent"], atol=tolerance)

    results, gaps = {}, {}
    device = comfy.model_management.get_torch_device()
    lora_dtype = comfy.model_management.LORA_COMPUTE_DTYPES.get(device)
    comfy.model_management.LORA_COMPUTE_DTYPES[device] = torch.float32
    try:
        for label, prompt, tolerance in (("plain", plain, None), ("depth", depth, 1e-4), ("pose", pose, None),
                                         ("pose_window", pose_window, 1e-4), ("style_window", style_window, 1e-4)):
            kept.clear()
            out, _ = await run(prompt, f"krea2-sampler-{label}", {"client_id": "test"})
            results[label] = (out is not None and same_run(tolerance), dict(kept))
            if "node_latent" in kept and "chain_latent" in kept:
                # (the largest difference, the largest value) of the latents
                gaps[label] = (float((kept["node_latent"] - kept["chain_latent"]).abs().max()),
                               float(kept["chain_latent"].abs().max()))
        counts = {}
        for label, prompt in (("alone", alone), ("linked", linked)):
            encodes.clear()
            # through the server's on_prompt handlers, as a queued prompt: the link stamp
            stamped = server.PromptServer.instance.trigger_on_prompt({"prompt": copy.deepcopy(prompt),
                                                                       "client_id": "test"})["prompt"]
            out, _ = await run(stamped, f"krea2-sampler-{label}", {"client_id": "test"})
            counts[label] = (out is not None, sum(text.endswith("a dancer on a roof") for text in encodes))
    finally:
        if lora_dtype is None:
            comfy.model_management.LORA_COMPUTE_DTYPES.pop(device, None)
        else:
            comfy.model_management.LORA_COMPUTE_DTYPES[device] = lora_dtype
        for key in test_nodes:
            del NODE_CLASS_MAPPINGS[key]
        depth_pipe.estimate, pose_pipe._to_device, pose_loader.load_pose_models = saved
        folder_paths.folder_names_and_paths["loras"][0].remove(loras)

    check("Krea 2 Sampler: control none, style off, cfg 1: the latent and the image bit-identical to Krea 2 Shift -> "
          "CLIPTextEncode -> ConditioningZeroOut -> KSampler -> VAE Decode -> VAE DeGrid", results["plain"][0],
          f"{sorted(results['plain'][1])}")
    check("Krea 2 Sampler: depth + style at cfg 4.5, control_end 0.5, one run's latent within 1e-4 of Krea 2 Shift -> "
          "style LoRA -> Depth Anything at the latent's size -> Krea 2 Control (depth) -> Ostris encode (style image), "
          "CLIPTextEncode (negative) -> KSamplerAdvanced steps 0-2 (leftover noise) -> KSamplerAdvanced on the style "
          "model from step 2", results["depth"][0], f"{gaps.get('depth')}")
    check("Krea 2 Sampler: pose at cfg 1, control_end 0.67, one run's latent within 1e-4 of KSamplerAdvanced steps 0-2 "
          "on the pose chain (kv_cache, LoRA, pose map) -> steps 2-3 on Krea 2 Shift with the plain prompt",
          results["pose_window"][0], f"{gaps.get('pose_window')}")
    check("Krea 2 Sampler: style from step 2 of 3 (style_start 0.34), one run's latent within 1e-4 of KSamplerAdvanced "
          "step 0-1 on Krea 2 Shift with the plain prompt -> steps 1-3 on the style LoRA with the style image",
          results["style_window"][0], f"{gaps.get('style_window')}")
    pose_kept = results["pose"][1]
    check("Krea 2 Sampler: pose at cfg 1, control_end 1, equal to Krea 2 Shift -> Krea 2 Ostris Edit Model Patch "
          "(kv_cache) -> pose LoRA -> Image Resize (crop) -> Pose Detection -> Ostris encode (pose map) -> "
          "ConditioningZeroOut -> KSampler -> decode -> DeGrid", results["pose"][0], f"{sorted(pose_kept)}")
    check("Krea 2 Sampler: with pose on, its model, positive and negative outputs sample as the plain chain (Krea 2 "
          "Shift -> CLIPTextEncode -> ConditioningZeroOut)",
          "node_detail" in pose_kept and torch.equal(pose_kept["node_detail"], pose_kept.get("chain_detail")),
          f"{sorted(pose_kept)}")
    check("Krea 2 Sampler: with pose on to the last step the positive text is encoded once with positive unlinked, "
          "twice with it linked (the link stamp reaches the CONDITIONING output)",
          counts["alone"] == (True, 1) and counts["linked"] == (True, 2), f"{counts}")


async def krea2_projector():
    """Krea 2 Projector Scale inside ComfyUI, through validate_prompt + PromptExecutor, on a tiny Krea 2 in float32 with
    rank-1 LoRAs on its projector (cfg 1, 3 steps): the latent within float32 rounding (1e-5 of its largest value) of KSampler
    on a checkpoint whose projector weight is set by hand, with no node and no LoRA:
      - a LoRA merged before the node (LoraLoaderModelOnly), the node at 3.0, a LoRA merged after it: 3 x (W + both
        deltas);
      - the LoRA after the node in bypass mode (Quantized Lora Loader) instead: the same;
      - a Beinsezii-style projector LoRA (diffusers keys, lora_A the model's own projector weight, lora_B 100) at 0.02,
        no node: 3 x W, the node's 3.0;
      - the node at 3.0 with start 0.35 and end 0.65 (step 2 of 3 only) in one KSampler: three KSamplerAdvanced runs,
        step 2 on the 3 x W checkpoint and steps 1 and 3 on the plain one;
      - the loaded model's projector holds no forward hook after the runs."""
    import comfy.sd
    import comfy.utils
    import folder_paths
    import torch
    from safetensors.torch import save_file

    width = tiny_krea2("tiny_krea2_projector.safetensors")
    path = folder_paths.get_full_path_or_raise("diffusion_models", "tiny_krea2_projector.safetensors")
    state = comfy.utils.load_torch_file(path)
    own = state["txtfusion.projector.weight"]
    root = tempfile.mkdtemp(prefix="bcnodes_krea2_projector_")
    os.makedirs(os.path.join(root, "loras"))
    folder_paths.add_model_folder_path("loras", os.path.join(root, "loras"))
    generator = torch.Generator().manual_seed(11)
    deltas = {}
    for name in ("pj_before", "pj_after"):
        down, up = torch.randn(1, own.shape[1], generator=generator) * 0.3, torch.randn(1, 1, generator=generator)
        save_file({"diffusion_model.txtfusion.projector.lora_A.weight": down,
                   "diffusion_model.txtfusion.projector.lora_B.weight": up},
                  os.path.join(root, "loras", f"{name}.safetensors"))
        deltas[name] = up @ down
    save_file({"transformer.text_fusion.projector.lora_A.weight": own.clone(),
               "transformer.text_fusion.projector.lora_B.weight": torch.tensor([[100.0]])},
              os.path.join(root, "loras", "pj_beinsezii.safetensors"))
    for name, weight in (("pj_ref_lora", 3.0 * (own + deltas["pj_before"] + deltas["pj_after"])), ("pj_ref_3", 3.0 * own)):
        save_file({**state, "txtfusion.projector.weight": weight},
                  os.path.join(os.path.dirname(path), f"tiny_krea2_{name}.safetensors"))

    kept, loaded = {}, []  # loaded: each loaded model's projector module (not the model: ComfyUI frees it)

    class Unet:
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "load"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"name": ("STRING", {"default": ""})}}

        def load(self, name):
            model = comfy.sd.load_diffusion_model(folder_paths.get_full_path("diffusion_models", name),
                                                  model_options={"dtype": torch.float32})
            loaded.append(model.model.diffusion_model.txtfusion.projector)
            return (model,)

    class Cond:
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ([[torch.randn(1, 8, width, generator=torch.Generator().manual_seed(4)), {}]],)

    class Keep:
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"key": ("STRING", {"default": ""}), "samples": ("LATENT",)}}

        def keep(self, key, samples):
            kept[key] = samples["samples"].clone()
            return {}

    NODE_CLASS_MAPPINGS.update({"BCTest_PJUnet": Unet, "BCTest_PJCond": Cond, "BCTest_PJKeep": Keep})

    def sampled(key, unet, chain):
        """Unet -> `chain` (node id -> node, each taking the model of the one before it; the first: ["1", 0]) ->
        KSampler -> kept[key]."""
        prompt = {"1": N("BCTest_PJUnet", name=unet), "2": N("BCTest_PJCond"),
                  "3": N("EmptyHunyuanLatentVideo", width=64, height=64, length=1, batch_size=1)}
        model = ["1", 0]
        for i, (class_type, inputs) in enumerate(chain, 10):
            prompt[str(i)] = N(class_type, model=model, **inputs)
            model = [str(i), 0]
        prompt["8"] = N("KSampler", model=model, seed=5, steps=3, cfg=1.0, sampler_name="euler", scheduler="simple",
                        positive=["2", 0], negative=["2", 0], latent_image=["3", 0], denoise=1.0)
        prompt["9"] = N("BCTest_PJKeep", key=key, samples=["8", 0])
        return prompt

    def split(key):
        """Steps 1 and 3 of the KSampler run on the plain model, step 2 on the 3 x W checkpoint, in three
        KSamplerAdvanced runs -> kept[key]."""
        def advanced(model, latent, start, end, first, last):
            return N("KSamplerAdvanced", model=model, add_noise="enable" if first else "disable", noise_seed=5, steps=3,
                     cfg=1.0, sampler_name="euler", scheduler="simple", positive=["2", 0], negative=["2", 0],
                     latent_image=latent, start_at_step=start, end_at_step=end,
                     return_with_leftover_noise="disable" if last else "enable")

        return {"1": N("BCTest_PJUnet", name=tiny), "4": N("BCTest_PJUnet", name="tiny_krea2_pj_ref_3.safetensors"),
                "2": N("BCTest_PJCond"), "3": N("EmptyHunyuanLatentVideo", width=64, height=64, length=1, batch_size=1),
                "a": advanced(["1", 0], ["3", 0], 0, 1, True, False), "b": advanced(["4", 0], ["a", 0], 1, 2, False, False),
                "c": advanced(["1", 0], ["b", 0], 2, 10000, False, True), "9": N("BCTest_PJKeep", key=key, samples=["c", 0])}

    tiny = "tiny_krea2_projector.safetensors"
    scale = ("BC_Krea2ProjectorScale", {"strength": 3.0, "start": 0.0, "end": 1.0})
    runs = {
        "merged": sampled("merged", tiny, [("LoraLoaderModelOnly", {"lora_name": "pj_before.safetensors", "strength_model": 1.0}),
                                           scale,
                                           ("LoraLoaderModelOnly", {"lora_name": "pj_after.safetensors", "strength_model": 1.0})]),
        "bypass": sampled("bypass", tiny, [("LoraLoaderModelOnly", {"lora_name": "pj_before.safetensors", "strength_model": 1.0}),
                                           scale,
                                           ("BC_QuantizedLoraLoader", {"lora_name": "pj_after.safetensors", "strength": 1.0})]),
        "ref_lora": sampled("ref_lora", "tiny_krea2_pj_ref_lora.safetensors", []),
        "beinsezii": sampled("beinsezii", tiny, [("LoraLoaderModelOnly", {"lora_name": "pj_beinsezii.safetensors",
                                                                          "strength_model": 0.02})]),
        "ref_3": sampled("ref_3", "tiny_krea2_pj_ref_3.safetensors", []),
        "window": sampled("window", tiny, [("BC_Krea2ProjectorScale", {"strength": 3.0, "start": 0.35, "end": 0.65})]),
        "split": split("split"),
        "plain": sampled("plain", tiny, []),
    }
    failed = []
    for label, prompt in runs.items():
        out, valid = await run(prompt, f"krea2_projector {label}")
        if out is None or label not in kept:
            failed.append((label, valid[1] if out is None else "no latent"))

    def close(a, b):
        return a in kept and b in kept and gap(a, b) <= 1e-5 * float(kept[b].abs().max())

    def gap(a, b):
        return float((kept[a] - kept[b]).abs().max()) if a in kept and b in kept else None

    check("Krea 2 Projector Scale: every run went through", not failed, f"{failed}")
    check("Krea 2 Projector Scale: LoRA merged before (1.0), the node at 3.0, LoRA merged after (1.0) = the projector "
          "weight 3 x (W + both deltas)", close("merged", "ref_lora"), f"{gap('merged', 'ref_lora')}")
    check("Krea 2 Projector Scale: the LoRA after it in bypass mode (Quantized Lora Loader) is scaled too",
          close("bypass", "ref_lora"), f"{gap('bypass', 'ref_lora')}")
    check("Krea 2 Projector Scale: the reference differs from the plain model's projector (the check means something)",
          gap("ref_lora", "ref_3") is not None and gap("ref_lora", "ref_3") > 1e-3, f"{gap('ref_lora', 'ref_3')}")
    check("Krea 2 Projector Scale: Beinsezii's LoRA layout at 0.02 = the projector weight 3 x W (strength 3.0)",
          close("beinsezii", "ref_3"), f"{gap('beinsezii', 'ref_3')}")
    check("Krea 2 Projector Scale: start 0.35 / end 0.65 of 3 steps at 3.0 in one KSampler = three KSamplerAdvanced runs "
          "(step 2 on the 3 x W checkpoint, steps 1 and 3 on the plain one)", close("window", "split"),
          f"{gap('window', 'split')}")
    check("Krea 2 Projector Scale: the window's run differs from the whole run at 3.0 and from the plain model's (the "
          "check means something)", all(gap("window", b) is not None and gap("window", b) > 1e-3 for b in ("ref_3", "plain")),
          f"{gap('window', 'ref_3')}, {gap('window', 'plain')}")
    check("Krea 2 Projector Scale: no forward hook left on any loaded model's projector",
          bool(loaded) and not any(projector._forward_hooks for projector in loaded))


async def krea2_identity_edit():
    """Krea 2 Edit Model Patch on core's Krea 2 against the original's forward (krea2_edit_forward of
    tests/_krea2edit_original.py, lbouaraba/comfyui-krea2edit v2.0.0) on a tiny Krea 2, each output within 1e-4 of its
    scale in float32 (the model loaded in float32), 2e-2 in half precision (the INT8 model and the graph run in the
    device's dtype): core's token order is [text | target | refs], the original's [text | refs | target], so the sums
    run in another order:
      - core's forward with the patch's wrapper equals the original's forward: one latent reference of the target's
        size; a 5-D latent reference of another size (the crop path, bilinear); two images on the pixel path (a
        stand-in VAE), fit (stride 1 at the centre offset, half a token on one side) scene aligned + person beside, and
        crop (legacy) scene bag of features + person aligned; ref_boost 3 with a mask on the last reference and
        ref_boost_a 0.5; a batch of two latents with one reference; a batch of two images on the pixel path with two
        latents (each its own: the original pairs a reference's rows with the call's); a 5-D latent; the reference
        counts (the output without the patch differs); a boost mask that covers no token by more than half is an error
        (the original's boost with it changes nothing);
      - a LoRA through core's loader (model only), merged: the original's forward on the merged model; the same model
        partially loaded (every LoRA'd linear cast per call, its LoRA applied per call): the original's forward in
        that state, and the merged result within 1e-3 (core's per-call LoRA sums in another order);
      - INT8 ConvRot block linears (comfy-kitchen, group 16): core QuantizedTensors, the original's forward on the same
        model, two references beside with a boost;
      - through validate_prompt + PromptExecutor: UNETLoader -> Krea 2 Shift (turbo) -> Krea 2 Control LoRA Loader
        (0.7) -> Krea 2 Control Apply (0.8) -> Krea 2 Edit Model Patch (beside, ref_boost 2) -> KSampler (3 steps):
        every model call equals the original's forward on the control LoRA built by hand (the block LoRA merged, the
        control half x 0.8 on the target's tokens only);
      - a reference latent in the conditioning (ReferenceLatent) stops naming it;
      - core's memory estimate through prepare_sampling (load_models_gpu recording what it is asked): it grows with one
        and two references and equals core's own for the same references given by ReferenceLatent on the positive and
        the negative; the pixel path's references counted at their fitted size without a VAE encode; the model's own
        memory_required back after it;
      - Krea 2 Edit Grounded Encode through core's Krea 2 tokenizer: the original's token ids, its images within 1e-6
        (one image resized to grounding_px, two images, a custom system prompt, grounding_px 0, no image); a system
        prompt with braces, where the original fails, tokenized as text."""
    import importlib.util

    import comfy.latent_formats
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.sampler_helpers
    import comfy.sd
    import comfy.utils
    import folder_paths
    import torch
    import torch.nn.functional as F
    from comfy.quant_ops import QuantizedTensor
    from comfy_kitchen.tensor import TensorWiseINT8Layout
    from safetensors.torch import save_file

    oracle = os.path.join(PACK, "tests", "_krea2edit_original.py")
    spec = importlib.util.spec_from_file_location("krea2edit_original", oracle)
    if spec is None or spec.loader is None:  # a .py path always gets a source loader; None means a broken checkout
        raise ImportError(f"cannot load {oracle}")
    orig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orig)
    aligned, beside, bag = orig.REF_POSITIONS

    width = tiny_krea2("tiny_krea2_identity_edit.safetensors")
    path = folder_paths.get_full_path_or_raise("diffusion_models", "tiny_krea2_identity_edit.safetensors")
    base = comfy.sd.load_diffusion_model(path, model_options={"dtype": torch.float32})
    patch = NODE_CLASS_MAPPINGS["BC_Krea2EditModelPatch"]().patch
    process = comfy.latent_formats.Wan21().process_in
    g = torch.Generator().manual_seed(7)
    context, t = torch.randn(1, 8, width, generator=g), torch.tensor([0.6])
    noisy, scene, person = (torch.randn(1, 16, 12, 16, generator=g) for _ in range(3))
    small = torch.randn(1, 16, 1, 10, 9, generator=g)
    images = (torch.rand(1, 80, 150, 3, generator=g), torch.rand(1, 120, 60, 3, generator=g))
    sparse = (torch.rand(1, 96, 128, generator=g) > 0.6).float()  # about 0.4 of every token: no token above 1/2
    mask = torch.zeros(1, 96, 128)
    mask[:, 20:60, 40:100] = 1.0  # a block over whole tokens and parts of others (area-averaged against 1/2)

    class Vae:
        """A stand-in VAE: each 8 x 8 block's mean, its three channels repeated to 16, 5-D as core's Wan 2.1 VAE; counts
        its encodes."""

        encodes = 0

        def encode(self, pixels):
            self.encodes += 1
            return F.avg_pool2d(pixels.movedim(-1, 1), 8).repeat(1, 6, 1, 1)[:, :16, None]

    vae = Vae()

    def options(patcher):
        """The transformer options a sampler hands the model: the patcher's, its wrappers merged in (sampler_helpers)."""
        return {**patcher.model_options["transformer_options"], "wrappers": patcher.wrappers}

    def call(patcher, x, ts, ctx, src=None, **kw):
        """The patcher's diffusion model at (x, ts, ctx), on its device in its inference dtype as core's _apply_model
        hands them: core's forward with the patcher's wrappers, or with `src` the original's forward with those
        references and settings. -> float32 on the CPU."""
        mm.load_models_gpu([patcher])
        dit, device, dtype = patcher.model.diffusion_model, patcher.load_device, patcher.model.get_dtype_inference()
        x, ts, ctx = x.to(device, dtype), ts.to(device), ctx.to(device, dtype)
        with torch.no_grad():
            if src is None:
                out = dit(x, ts, ctx, transformer_options=options(patcher))
            else:
                out = orig.krea2_edit_forward(dit, x, ts, ctx, src, {}, **kw)
        return out.float().cpu()

    def tolerance(dtype):
        return 1e-4 if dtype == torch.float32 else 2e-2

    def close(got, want, patcher=base, tol=None):
        dtype = patcher.model.get_dtype_inference()
        scale = float(want.abs().max())
        err = float((got - want).abs().max()) if got.shape == want.shape else float("inf")
        return err <= (tolerance(dtype) if tol is None else tol) * scale, f"{err} {scale} {dtype}"

    def pixel(image, mode):
        return process(orig._fit_encode_image(image, vae, 12, 16, {}, ("k",), mode))

    two = dict(vae=vae, source_image=images[0], source_image_b=images[1])
    batch = torch.cat([images[0], images[0].flip(2)])  # two images in one input, mirrored: the pairing shows
    crop = dict(fit_mode="crop (legacy)")  # the latent path's
    cases = [
        ("one latent reference of the target's size", dict(crop, source_latent={"samples": scene}), (noisy, t, context),
         [process(scene)], dict(pos_mode="stride1")),
        ("a 5-D latent reference of another size (crop path)", dict(crop, source_latent={"samples": small}),
         (noisy, t, context), [process(small)], dict(pos_mode="stride1")),
        ("two images, fit: scene aligned + person beside", dict(two, target_latent={"samples": noisy},
                                                                 ref_position=beside),
         (noisy, t, context), [pixel(images[0], "fit"), pixel(images[1], "fit")],
         dict(ref_native=True, pos_mode="stride1", ref_position=beside)),
        ("two images, crop (legacy): scene bag of features + person aligned",
         dict(two, fit_mode="crop (legacy)", ref_position_a=bag), (noisy, t, context),
         [pixel(images[0], "crop (legacy)"), pixel(images[1], "crop (legacy)")], dict(ref_position_a=bag)),
        ("ref_boost 3 with a mask on the last reference, ref_boost_a 0.5",
         dict(crop, source_latent={"samples": scene}, source_latent_b={"samples": person}, ref_boost=3.0, ref_boost_a=0.5,
              ref_boost_mask=mask), (noisy, t, context), [process(scene), process(person)],
         dict(ref_boost=3.0, ref_boost_a=0.5, ref_boost_mask=mask, pos_mode="stride1")),
        ("a batch of two latents, one reference", dict(crop, source_latent={"samples": scene}),
         (torch.cat([noisy, -noisy]), t.repeat(2), context.repeat(2, 1, 1)), [process(scene)], dict(pos_mode="stride1")),
        ("a batch of two images on the pixel path, two latents: latent i with image i",
         dict(vae=vae, source_image=batch, target_latent={"samples": noisy}),
         (torch.cat([noisy, -noisy]), t.repeat(2), context.repeat(2, 1, 1)), [pixel(batch, "fit")],
         dict(ref_native=True, pos_mode="stride1")),
        ("a 5-D latent", dict(crop, source_latent={"samples": scene}), (noisy[:, :, None], t, context), [process(scene)],
         dict(pos_mode="stride1")),
    ]
    one = None
    for label, inputs, args, src, kw in cases:
        got = call(patch(base, **inputs)[0], *args)
        one = got if one is None else one
        ok, detail = close(got, call(base, *args, src, **kw))
        check(f"Krea 2 Edit Model Patch, {label}: core's forward with the patch equals the original's forward", ok, detail)
    assert one is not None  # the first case's output (cases is not empty)
    plain = call(base, noisy, t, context)
    check("Krea 2 Edit Model Patch: the reference counts (the output without the patch differs)",
          float((one - plain).abs().max()) > 1e-2 * float(plain.abs().max()))
    pair = dict(crop, source_latent={"samples": scene}, source_latent_b={"samples": person})
    refs = [process(scene), process(person)]
    try:
        call(patch(base, **pair, ref_boost=3.0, ref_boost_mask=sparse)[0], noisy, t, context)
        refused = ""
    except ValueError as error:
        refused = str(error)
    boosted = call(base, noisy, t, context, refs, ref_boost=3.0, ref_boost_mask=sparse, pos_mode="stride1")
    ok, detail = close(boosted, call(base, noisy, t, context, refs, pos_mode="stride1"))
    check("Krea 2 Edit Model Patch: a ref_boost_mask that covers no token by more than half is an error at the first "
          "model call (the original's boost with it changes nothing)",
          "ref_boost_mask selects no token of the last reference" in refused and ok, f"{refused!r} {detail}")

    def estimate(patcher, refs=()):
        """core's estimate for a run on noisy with a positive and a negative (`refs` as ReferenceLatent gives them):
        prepare_sampling as a sampler calls it, load_models_gpu recording what it is asked. -> (full, minimum)."""
        asked = {}

        def record(models, memory_required=0, minimum_memory_required=None, **kw):
            asked.update(full=memory_required, minimum=minimum_memory_required)

        with unittest.mock.patch.object(mm, "load_models_gpu", record):
            extra = {"reference_latents": list(refs)} if refs else {}
            conds = {k: comfy.sampler_helpers.convert_cond([[context, dict(extra)]]) for k in ("positive", "negative")}
            model_options = comfy.model_patcher.create_model_options_clone(patcher.model_options)
            comfy.sampler_helpers.prepare_model_patcher(patcher, conds, model_options)
            comfy.sampler_helpers.prepare_sampling(patcher, noisy.shape, conds, model_options)
        return asked["full"], asked["minimum"]

    no_refs = estimate(base)
    one_ref = estimate(patch(base, **crop, source_latent={"samples": scene})[0])
    two_refs = estimate(patch(base, **crop, source_latent={"samples": scene}, source_latent_b={"samples": person})[0])
    encodes = vae.encodes
    fitted = estimate(patch(base, **two, ref_position=beside)[0])  # fit: 64 x 128 px and 96 x 48 px
    check("Krea 2 Edit Model Patch: core's memory estimate grows with one and two references and equals core's own for "
          "the same references by ReferenceLatent; the pixel path's counted at their fitted size without an encode",
          all(a < b < c for a, b, c in zip(no_refs, one_ref, two_refs))
          and one_ref == estimate(base, [scene]) and two_refs == estimate(base, [scene, person])
          and fitted == estimate(base, [torch.zeros(1, 16, 8, 16), torch.zeros(1, 16, 12, 6)])
          and vae.encodes == encodes and "memory_required" not in base.model.__dict__,
          f"{no_refs} {one_ref} {two_refs} {fitted} {vae.encodes - encodes}")

    lora = {}
    for block in range(2):
        for name, (out, inp) in KREA2_TINY_LINEARS.items():
            lora[f"diffusion_model.blocks.{block}.{name}.lora_down.weight"] = torch.randn(4, inp, generator=g) * 0.1
            lora[f"diffusion_model.blocks.{block}.{name}.lora_up.weight"] = torch.randn(out, 4, generator=g) * 0.1
    with_lora = comfy.sd.load_lora_for_models(base, None, lora, 1.0, 0)[0]
    patched = patch(with_lora, **crop, source_latent={"samples": scene})[0]
    merged = call(patched, noisy, t, context)
    ok, detail = close(merged, call(with_lora, noisy, t, context, [process(scene)], pos_mode="stride1"))
    check("Krea 2 Edit Model Patch with a LoRA (core's loader, model only), merged: the original's forward on the merged "
          "model, unlike the model without it", ok and float((merged - one).abs().max()) > 1e-2 * float(one.abs().max()),
          detail)
    mm.unload_all_models()
    patched.patch_model(device_to=patched.load_device, lowvram_model_memory=1)
    try:
        dit, device, dtype = patched.model.diffusion_model, patched.load_device, patched.model.get_dtype_inference()
        cast = [m for m in dit.modules() if getattr(m, "comfy_cast_weights", False) and getattr(m, "weight_function", [])]
        x, ctx = noisy.to(device, dtype), context.to(device, dtype)
        with torch.no_grad():
            partial = dit(x, t.to(device), ctx, transformer_options=options(patched)).float().cpu()
            want = orig.krea2_edit_forward(dit, x, t.to(device), ctx, [process(scene)], {}, pos_mode="stride1")
    finally:
        patched.unpatch_model(patched.offload_device)
    ok, detail = close(partial, want.float().cpu())
    check("Krea 2 Edit Model Patch with the LoRA partially loaded (each LoRA'd linear cast per call, its LoRA applied "
          "per call): the original's forward in the same state, the LoRA in effect (the merged result within 1e-3)",
          ok and len(cast) == 16 and float((partial - merged).abs().max()) <= 1e-3 * float(merged.abs().max()),
          f"{detail} {len(cast)} {float((partial - merged).abs().max())}")

    marker = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}).encode()),
                          dtype=torch.uint8)
    sd = comfy.utils.load_torch_file(path)
    for block in range(2):
        for name in KREA2_TINY_LINEARS:
            key = f"blocks.{block}.{name}"
            qdata, params = TensorWiseINT8Layout.quantize(sd[f"{key}.weight"], is_weight=True, per_channel=True,
                                                          convrot=True, convrot_groupsize=16)
            sd.update({f"{key}.weight": qdata, f"{key}.weight_scale": params.scale.reshape(-1, 1).float(),
                       f"{key}.comfy_quant": marker.clone()})
    int8_path = os.path.join(os.path.dirname(path), "tiny_krea2_identity_edit_int8.safetensors")
    save_file(sd, int8_path)
    quantized = comfy.sd.load_diffusion_model(int8_path)
    mm.load_models_gpu([quantized])
    weights = [quantized.model.diffusion_model.get_submodule(f"blocks.{b}.{n}").weight
               for b in range(2) for n in KREA2_TINY_LINEARS]
    got = call(patch(quantized, **crop, source_latent={"samples": scene}, source_latent_b={"samples": person}, ref_boost=2.0,
                     ref_position=beside)[0], noisy, t, context)
    ok, detail = close(got, call(quantized, noisy, t, context, [process(scene), process(person)], ref_boost=2.0,
                                 ref_position=beside, pos_mode="stride1"), quantized,
                       tol=tolerance(torch.bfloat16))  # an int8 matmul quantizes its activations too (a step of 1/127)
    check("Krea 2 Edit Model Patch on INT8 ConvRot block linears (core QuantizedTensors): the original's forward on the "
          "same model", ok and all(isinstance(w, QuantizedTensor) and w._params.convrot for w in weights), detail)

    root = tempfile.mkdtemp(prefix="bcnodes_krea2_identity_edit_")
    os.makedirs(os.path.join(root, "loras"))
    folder_paths.add_model_folder_path("loras", os.path.join(root, "loras"))
    control_sd = tiny_krea2_control_lora(os.path.join(root, "loras", "tiny_krea2_identity_edit_control.safetensors"))
    latents = {"source": torch.randn(1, 16, 1, 12, 16, generator=g), "control": torch.randn(1, 16, 1, 12, 16, generator=g)}
    kept, calls = {}, []

    class Cond:
        """A test-only node: a fixed random Krea 2 text conditioning (8 tokens)."""
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ([[context.clone(), {}]],)

    class Latent:
        """A test-only node: the fixed random source or control latent."""
        RETURN_TYPES = ("LATENT",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"which": ("STRING", {"default": "source"})}}

        def make(self, which):
            return ({"samples": latents[which].clone()},)

    class Record:
        """A test-only node: a DIFFUSION_MODEL wrapper (outermost, put before the others) recording each call's x,
        timesteps, context and output."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            from comfy.patcher_extension import WrappersMP

            def record(executor, x, timesteps, ctx, *args, **kwargs):
                out = executor(x, timesteps, ctx, *args, **kwargs)
                calls.append(tuple(v.detach().cpu() for v in (x, timesteps, ctx, out)))
                return out

            patched = model.clone()
            patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "bctest_record", record)
            return (patched,)

    class Keep:
        """A test-only output node: keeps the latent by key."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"samples": ("LATENT",), "key": ("STRING", {"default": ""})}}

        def keep(self, samples, key):
            kept[key] = samples["samples"].clone()
            return {}

    test_nodes = {"BCTest_K2ECond": Cond, "BCTest_K2ELatent": Latent, "BCTest_K2ERecord": Record, "BCTest_K2EKeep": Keep}
    NODE_CLASS_MAPPINGS.update(test_nodes)

    def sampler(positive):
        return N("KSampler", model=["10", 0], seed=0, steps=3, cfg=1.0, sampler_name="euler", scheduler="simple",
                 positive=positive, negative=["2", 0], latent_image=["3", 0], denoise=1.0)

    graph = {
        "1": N("UNETLoader", unet_name="tiny_krea2_identity_edit.safetensors", weight_dtype="default"),
        "2": N("BCTest_K2ECond"),
        "3": N("EmptyHunyuanLatentVideo", width=128, height=96, length=1, batch_size=1),
        "4": N("BCTest_K2ELatent", which="source"),
        "5": N("BCTest_K2ELatent", which="control"),
        "6": N("BCTest_K2ERecord", model=["1", 0]),
        "7": N("BC_Krea2Shift", model=["6", 0], mode="turbo", mu=1.15),
        "8": N("BC_Krea2ControlLoRALoader", model=["7", 0], lora_name="tiny_krea2_identity_edit_control.safetensors",
               strength=0.7),
        "9": N("BC_Krea2ControlApply", model=["8", 0], control_latent=["5", 0], strength=0.8),
        "10": N("BC_Krea2EditModelPatch", model=["9", 0], source_latent=["4", 0], ref_boost=2.0, ref_position=beside,
                fit_mode="crop (legacy)"),
        "11": sampler(["2", 0]),
        "12": N("BCTest_K2EKeep", samples=["11", 0], key="graph"),
    }
    conflict = dict(graph, **{"13": N("ReferenceLatent", conditioning=["2", 0], latent=["4", 0]), "11": sampler(["13", 0])})
    try:
        out_graph, _ = await run(graph, "krea2-identity-edit")
        server = Server()
        out_conflict, _ = await run(conflict, "krea2-identity-edit-conflict", {"client_id": "test"}, server)
        errors = [data.get("exception_message", "") for event, data in server.events if event == "execution_error"]
    finally:
        for key in test_nodes:
            del NODE_CLASS_MAPPINGS[key]

    reference = krea2_control_reference("tiny_krea2_identity_edit.safetensors", control_sd, 0.7, 0.8)
    wide = reference.first

    class First(torch.nn.Module):
        """first for both widths: the target's [noisy, control] tokens through the 128-wide linear, the references'
        through its image half and bias (the control half reaches the target's tokens only)."""

        def forward(self, tokens):
            if tokens.shape[-1] == 128:
                return wide(tokens)
            return F.linear(tokens, wide.weight[:, :64], wide.bias)

    reference.first = First()
    src = [process(latents["source"])]
    ctrl = process(latents["control"]).reshape(1, 16, 12, 16)
    worst, scale = 0.0, 0.0
    with torch.no_grad():
        for x, ts, ctx, out in calls:
            want = orig.krea2_edit_forward(reference, torch.cat([x.float().reshape(1, 16, 12, 16), ctrl], 1), ts.float(),
                                           ctx.float(), src, {}, ref_boost=2.0, ref_position=beside, pos_mode="stride1")
            worst = max(worst, float((out.float().reshape(want.shape) - want).abs().max()))
            scale = max(scale, float(want.abs().max()))
    check("Krea 2 Edit Model Patch after Krea 2 Shift and the Krea 2 control LoRA, through the executor: every model call "
          "equals the original's forward with the control LoRA built by hand (the control half on the target only)",
          out_graph is not None and "graph" in kept and len(calls) == 3
          and worst <= tolerance(calls[0][0].dtype) * scale,
          f"{len(calls)} {worst} {scale}")
    check("Krea 2 Edit Model Patch: a reference latent in the conditioning (ReferenceLatent) stops naming it",
          out_conflict is None and any("the conditioning carries reference latents" in e for e in errors), f"{errors}")

    from comfy.text_encoders.krea2 import Krea2Tokenizer

    tokenizer = Krea2Tokenizer()
    clip = types.SimpleNamespace(tokenize=lambda text, **kw: tokenizer.tokenize_with_weights(text, **kw),
                                 encode_from_tokens_scheduled=lambda tokens: tokens)
    encode = NODE_CLASS_MAPPINGS["BC_Krea2EditGroundedEncode"]().encode
    original = orig.Krea2EditGroundedEncode().encode
    big, small = torch.rand(1, 1000, 501, 4, generator=g), torch.rand(1, 300, 200, 3, generator=g)

    def flat(tokens):
        return [t[0]["data"] if isinstance(t[0], dict) else t[0] for chunk in tokens["qwen3vl_4b"] for t in chunk]

    def same(a, b):
        """The same ids; the same images within 1e-6 (core's area resize sums by the tensor's memory layout: a frame
        and a batch of one differ in the last bit)."""
        a, b = flat(a), flat(b)
        return len(a) == len(b) and all(torch.allclose(x, y, atol=1e-6, rtol=0) if torch.is_tensor(x) else x == y
                                        for x, y in zip(a, b))

    prompts = [("make it night", big, None, 768, ""), ("put her into the scene", big, small, 768, "  Keep the face.  "),
               ("x", small, None, 0, ""), ("a cat", None, None, 768, "")]
    matched = [same(encode(clip, *p)[0], original(clip, *p)[0]) for p in prompts]
    braces = flat(encode(clip, "x", small, None, 768, "describe {the face}")[0])
    turn = flat(tokenizer.tokenize_with_weights("<|im_start|>system\ndescribe {the face}<|im_end|>"))
    check("Krea 2 Edit Grounded Encode through core's Krea 2 tokenizer: the original's tokens and images (one image "
          "resized, two images, a custom system prompt, grounding_px 0, no image); braces in the system prompt are "
          "text", all(matched) and braces[:len(turn)] == turn, f"{matched} {braces[:len(turn)]} {turn}")


def tiny_zimage(kind="ZImage"):
    """A tiny Z-Image on the CPU: core's ZImage config (or another of core's configs of the same model: `kind`) and
    Lumina 2 NextDiT with Z-Image's RoPE (axes 32 / 48 / 48 of one 128-wide head, theta 256, axes_lens 1536 / 512 /
    512) and modulation, dim 256, one layer of each kind, seeded random weights; a ModelPatcher."""
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models
    import torch

    config = getattr(comfy.supported_models, kind)({
        "image_model": "lumina2", "patch_size": 2, "in_channels": 16, "dim": 256, "n_layers": 1, "n_refiner_layers": 1,
        "n_heads": 2, "n_kv_heads": 2, "multiple_of": 32, "ffn_dim_multiplier": 8.0 / 3.0, "norm_eps": 1e-5, "qk_norm": True,
        "cap_feat_dim": 32, "axes_dims": [32, 48, 48], "axes_lens": [1536, 512, 512], "rope_theta": 256.0,
        "z_image_modulation": True, "time_scale": 1000.0, "pad_tokens_multiple": 32})
    config.set_inference_dtype(torch.float32, None)
    model = comfy.model_base.Lumina2(config, device="cpu")
    generator = torch.Generator().manual_seed(0)
    model.diffusion_model.load_state_dict({key: torch.randn(t.shape, generator=generator) * 0.05
                                           for key, t in model.diffusion_model.state_dict().items()})
    return comfy.model_patcher.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


QWEN_UNET = {"image_model": "qwen_image", "in_channels": 64, "out_channels": 16, "num_layers": 1, "attention_head_dim": 128,
             "num_attention_heads": 1, "joint_attention_dim": 32}


def seeded(module, seed=0):
    """`module` with seeded random weights (x 0.05), in float32 on the CPU."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    module.load_state_dict({key: torch.randn(t.shape, generator=generator) * 0.05 for key, t in module.state_dict().items()})
    return module


def tiny_qwen_image():
    """A tiny Qwen-Image on the CPU: core's QwenImage config and QwenImageTransformer2DModel with Qwen-Image's RoPE (axes
    16 / 56 / 56 of one 128-wide head, theta 10000), one block, captions of 32 features, seeded random weights; a
    ModelPatcher. Its latent is the Qwen VAE's: 16 channels with a frame axis."""
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models
    import torch

    config = comfy.supported_models.QwenImage(dict(QWEN_UNET))
    config.set_inference_dtype(torch.float32, None)
    model = comfy.model_base.QwenImage(config, device="cpu")
    seeded(model.diffusion_model)
    return comfy.model_patcher.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


class StandInVAE:
    """A stand-in VAE at 8 px per cell: decodes 3 latent channels through a sigmoid, encodes their inverse into 16
    channels. frames: the latent has a frame axis, (B, C, 1, h, w), and the decode one too, (B, 1, H, W, 3), as core's
    Wan 2.1 VAE gives Qwen-Image."""
    output_channels = 3

    def __init__(self, frames):
        self.frames = frames

    def decode(self, samples):
        import torch

        return torch.sigmoid(samples[:, :3]).repeat_interleave(8, -2).repeat_interleave(8, -1).movedim(1, -1).contiguous()

    def encode(self, pixels):
        import torch
        import torch.nn.functional as F

        x = torch.logit(F.avg_pool2d(pixels[..., :3].movedim(-1, 1), 8).clamp(1e-3, 1 - 1e-3))
        x = x.repeat(1, 6, 1, 1)[:, :16].contiguous()
        return x.unsqueeze(2) if self.frames else x

    def spacial_compression_encode(self):
        return 8

    def spacial_compression_decode(self):
        return 8

    def vae_output_dtype(self):
        import torch

        return torch.float32


def maker(name, rtype, value):
    """A test-only node class giving `value` as its one `rtype` output."""
    return type(name, (), {"RETURN_TYPES": (rtype,), "FUNCTION": "make", "CATEGORY": "testing",
                           "INPUT_TYPES": classmethod(lambda cls: {"required": {}}), "make": lambda self: (value,)})


TEST_NODES = ("BCTest_DModel", "BCTest_DCond", "BCTest_DVAE", "BCTest_DKeep", "BCTest_DControl", "BCTest_DPatch", "BCTest_DImage",
              "BCTest_DSigmas")


def dype_test_nodes(patcher, caption, vae, kept, control=None, patch=None, image=None):
    """Registers the test-only nodes of the DyPE sections: the model, a caption conditioning, the VAE, a control net, a
    model patch, an image, and BCTest_DKeep (an output node keeping a LATENT's samples or an IMAGE in `kept` under its
    tag). -> the base prompt (model "1", conditioning "2", VAE "3")."""
    class Keep:
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"tag": ("STRING", {"default": ""})}, "optional": {"latent": ("LATENT",), "image": ("IMAGE",)}}

        def keep(self, tag, latent=None, image=None):
            tensor = latent["samples"] if latent is not None else image
            if tensor is None:
                raise ValueError(f"BCTest_DKeep {tag!r}: link latent or image")
            kept[tag] = tensor.clone()
            return {}

    NODE_CLASS_MAPPINGS.update({
        "BCTest_DModel": maker("Model", "MODEL", patcher), "BCTest_DCond": maker("Cond", "CONDITIONING", [[caption, {}]]),
        "BCTest_DVAE": maker("VAE", "VAE", vae), "BCTest_DKeep": Keep, "BCTest_DControl": maker("Control", "CONTROL_NET", control),
        "BCTest_DPatch": maker("Patch", "MODEL_PATCH", patch), "BCTest_DImage": maker("Image", "IMAGE", image)})
    return {"1": N("BCTest_DModel"), "2": N("BCTest_DCond"), "3": N("BCTest_DVAE")}


def drop_test_nodes():
    for key in TEST_NODES:
        NODE_CLASS_MAPPINGS.pop(key, None)


def ksampler_node(model, latent, seed, denoise, positive=("2", 0), negative=("2", 0)):
    return N("KSampler", model=model, seed=seed, steps=2, cfg=1.0, sampler_name="dpmpp_sde", scheduler="beta",
             positive=list(positive), negative=list(negative), latent_image=latent, denoise=denoise)


def dual_sampler_node(blend, dype="auto", positive=("2", 0), negative=("2", 0), **kw):
    return N("BC_DualSampler", model=["1", 0], model_2=["1", 0], positive=list(positive), negative=list(negative),
             latent_image=["4", 0], vae=["3", 0], seed=3, steps_1=2, cfg_1=1.0, sampler_1="dpmpp_sde", scheduler_1="beta",
             steps_2=2, cfg_2=1.0, sampler_2="dpmpp_sde", scheduler_2="beta", denoise_2=0.45, upscale_method="bislerp",
             scale_by=2.0, blend_factor=blend, pixel_upscale_method="lanczos", second_seed="increment", dype=dype, **kw)


async def dype_models():
    """The DyPE sections: each model DyPE takes (dype_model), a model it does not (dype_unsupported), the
    ControlNets (dype_controlnets), Dual Sampler's start sigma under a per-run shift (dype_run_start) and its
    start_mode sigma and auto (dual_sampler_start_modes)."""
    await dype_model("Z-Image", tiny_zimage(), StandInVAE(frames=False), "rope_embedder")
    await dype_model("Qwen-Image", tiny_qwen_image(), StandInVAE(frames=True), "pe_embedder")
    await dype_unsupported()
    await dype_controlnets()
    await dype_run_start()
    await dual_sampler_start_modes()


async def dype_run_start():
    """Dual Sampler's DyPE start sigma under Qwen Image Shift, on tiny Qwen-Image: a 1024 x 1536 px first pass, the
    second at 2048 x 3072 px (dype auto). The second pass is stopped at its first model call (the model is not run at
    that size); there the start sigma DyPE uses must equal the sigma that call is given. dynamic (shift_terminal on):
    the run's own first sigma (the second pass is a refine pass: the shift at refine_rate 0.15 from refine_threshold's
    mu toward the second pass's latent's, then the terminal stretch), which core's KSampler
    schedule outside the run (shift 1, no stretch) does not give: the start sigma was read from that schedule before.
    fixed, shift 3, shift_terminal off: the same sigma as that schedule's first, as before. fixed with shift_terminal on:
    the run's stretched first sigma (that schedule does not give it either)."""
    import comfy.samplers
    import torch

    class Stop(Exception):
        pass

    qwen = tiny_qwen_image()
    seen = {}

    def stop_at_the_second_pass(module, args, kwargs):
        if args[0].shape[-1] * 8 == 2048:
            seen["call"] = float(args[1].flatten()[0])          # the call's timestep: its sigma (Qwen's multiplier 1)
            seen["start"] = module.pe_embedder.wrapper.step[2].start_sigma  # the DyPE window's Settings for the step
            raise Stop("stopped at the second pass's first model call")

    hook = qwen.model.diffusion_model.register_forward_pre_hook(stop_at_the_second_pass, with_kwargs=True)
    shift = NODE_CLASS_MAPPINGS["BC_QwenImageShift"]()
    try:
        for label, mode, terminal in (("dynamic", "dynamic", True), ("fixed 3, no terminal", "fixed", False),
                                      ("fixed 3, terminal", "fixed", True)):
            shifted = shift.patch(qwen, mode, 3.0, 1.0, terminal, 0.02, 256, 8192, 0.5, 0.9)[0]
            grid = comfy.samplers.KSampler(shifted, steps=2, device="cpu", sampler="dpmpp_sde", scheduler="beta",
                                           denoise=0.45).sigmas.tolist()
            before = grid[0]  # how the start sigma was read before
            seen.clear()
            kept = {}
            base = dype_test_nodes(shifted, torch.zeros(1, 8, 32), StandInVAE(frames=True), kept)
            try:
                drop_dead_models()
                await run({**base, "4": N("EmptySD3LatentImage", width=1024, height=1536, batch_size=1),
                           "5": dual_sampler_node(0.0, "auto"), "k": N("BCTest_DKeep", tag="latent", latent=["5", 2])},
                          f"dype-run-start-{mode}-{terminal}")
            finally:
                drop_test_nodes()
            ok = "call" in seen and seen["start"] == seen["call"]
            if mode == "dynamic":
                # a refine pass (denoise 0.45 on new noise) of 24576 tokens: refine_rate 0.15 from 10816 tokens' mu
                firsts = {}
                for rate in (0.15, 1.0):
                    s = math.exp(0.5 + 0.4 * (10816 + rate * (24576 - 10816) - 256) / 7936)
                    t = [s * x / (1 + (s - 1) * x) for x in grid]
                    firsts[rate] = 1 - (1 - t[0]) / ((1 - t[-2]) / (1 - 0.02))
                check(f"Dual Sampler under Qwen Image Shift {label}: the start sigma at 2048 x 3072 is the second pass's "
                      "first model call's, the refine pass's shift (refine_rate 0.15, not the latent's own), not the "
                      "schedule core's KSampler gives outside the run",
                      ok and seen["call"] != before and abs(seen["call"] - firsts[0.15]) < 1e-6
                      and abs(seen["call"] - firsts[1.0]) > 1e-3, f"{seen} {firsts} schedule outside the run {before}")
            elif terminal:
                check(f"Dual Sampler under Qwen Image Shift {label}: the start sigma at 2048 x 3072 is the second pass's "
                      "first model call's, not the schedule core's KSampler gives outside the run",
                      ok and seen["call"] != before, f"{seen} schedule outside the run {before}")
            else:
                check(f"Dual Sampler under Qwen Image Shift {label}: the start sigma at 2048 x 3072 is the second pass's "
                      "first model call's, the same as before", ok and seen["call"] == before, f"{seen} before {before}")
    finally:
        hook.remove()


async def dype_model(name, patcher, vae, attribute):
    """DyPE Patcher and Dual Sampler inside ComfyUI on a tiny `name` (CPU), through validate_prompt + PromptExecutor,
    with test-only nodes giving the model, a caption conditioning and a stand-in VAE (a fixed decode / encode at 8 px
    per cell; Qwen-Image's latent with its frame axis):
    - DyPE Patcher enable on a latent at the model's base_resolution (Z-Image 1024, Qwen-Image 1328 px): the latent
      bit-identical to the unpatched model's;
    - enable on a 2048 px latent: a different latent, the model's own rotary embedder (core's EmbedND) on it after the
      run, and the unpatched model's run after it bit-identical to the one before (nothing left on the model);
    - Dual Sampler (1024 x 64 px, x2: DyPE on in the second pass) against the core chain KSampler -> Upscale Latent By
      -> KSampler(DyPE Patcher at the second pass's first sigma) -> VAE Decode x2: bit-identical images and latent at
      blend_factor 0; at 1 against VAE Decode -> ImageScale lanczos -> VAE Encode; at 0.5 against core's Latent Blend
      of the two; with dype disable another second latent (DyPE was on); dype auto with scale_by not over
      dype_auto_scale the disable run's second latent."""
    import comfy.samplers
    import torch

    caption = torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(1))
    kept = {}
    base = dype_test_nodes(patcher, caption, vae, kept)

    async def one_pass(width, mode=None):
        kept.clear()
        patch = {} if mode is None else {"5": N("BC_DyPEPatcher", model=["1", 0], mode=mode, dype_start_sigma=1.0)}
        out, _ = await run({**base, "4": N("EmptySD3LatentImage", width=width, height=64, batch_size=1), **patch,
                            "6": ksampler_node(["5" if patch else "1", 0], ["4", 0], 3, 1.0),
                            "7": N("BCTest_DKeep", tag="latent", latent=["6", 0])}, f"dype-{name}-{width}-{mode}")
        return kept.get("latent") if out is not None else None

    try:
        base_px = {"Z-Image": 1024, "Qwen-Image": 1328}[name]
        plain, at_base = await one_pass(base_px), await one_pass(base_px, "enable")
        check(f"DyPE Patcher {name}: enable on a {base_px} px latent (base_resolution) leaves the model's output "
              "bit-identical", plain is not None and at_base is not None and torch.equal(plain, at_base))
        before, dyped = await one_pass(2048), await one_pass(2048, "enable")
        embedder = type(getattr(patcher.model.diffusion_model, attribute)).__name__
        after = await one_pass(2048)
        check(f"DyPE Patcher {name}: on a 2048 px latent the output changes, and the model's own embedder is back after "
              "the run", before is not None and dyped is not None and not torch.equal(before, dyped) and embedder == "EmbedND",
              embedder)
        check(f"DyPE Patcher {name}: the unpatched model's next run is bit-identical to its run before DyPE (nothing left "
              "on it)", after is not None and torch.equal(before, after))

        start = float(comfy.samplers.KSampler(patcher, steps=2, device="cpu", sampler="dpmpp_sde", scheduler="beta", denoise=0.45).sigmas[0])

        def chain(blend):
            prompt = {**base, "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                      "5": ksampler_node(["1", 0], ["4", 0], 3, 1.0),
                      "6": N("LatentUpscaleBy", samples=["5", 0], upscale_method="bislerp", scale_by=2.0),
                      "9": N("VAEDecode", samples=["5", 0], vae=["3", 0]),
                      "11": N("ImageScale", image=["9", 0], upscale_method="lanczos", width=2048, height=128, crop="disabled"),
                      "12": N("VAEEncode", pixels=["11", 0], vae=["3", 0]),
                      "13": N("LatentBlend", samples1=["12", 0], samples2=["6", 0], blend_factor=blend),
                      "7": N("BC_DyPEPatcher", model=["1", 0], mode="enable", dype_start_sigma=start),
                      "8": ksampler_node(["7", 0], [{0.0: "6", 1.0: "12"}.get(blend, "13"), 0], 4, 0.45),
                      "10": N("VAEDecode", samples=["8", 0], vae=["3", 0]),
                      "k1": N("BCTest_DKeep", tag="first", image=["9", 0]), "k2": N("BCTest_DKeep", tag="second", image=["10", 0]),
                      "k3": N("BCTest_DKeep", tag="latent", latent=["8", 0])}
            if blend == 0.0:
                for unused in ("11", "12", "13"):
                    del prompt[unused]
            elif blend == 1.0:
                del prompt["6"], prompt["13"]
            return prompt

        def dual(blend, dype="auto", **kw):
            return {**base, "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                    "5": dual_sampler_node(blend, dype, **kw),
                    "k1": N("BCTest_DKeep", tag="first", image=["5", 0]), "k2": N("BCTest_DKeep", tag="second", image=["5", 1]),
                    "k3": N("BCTest_DKeep", tag="latent", latent=["5", 2])}

        got = {}
        for blend in (0.0, 1.0, 0.5):
            kept.clear()
            out_a, _ = await run(chain(blend), f"dype-{name}-chain-{blend}")
            want = dict(kept)
            kept.clear()
            out_b, _ = await run(dual(blend), f"dype-{name}-dual-{blend}")
            got = dict(kept)
            same = out_a is not None and out_b is not None and set(want) == set(got) == {"first", "second", "latent"} and all(
                torch.equal(want[k], got[k]) for k in want)
            check(f"Dual Sampler {name}: blend_factor {blend} bit-identical to the core chain (first and second image, "
                  "latent)", same, f"{ {k: (tuple(want[k].shape), tuple(got[k].shape)) for k in want if k in got} }")
        latent = got.get("latent")
        check(f"Dual Sampler {name}: the second latent is 2048 x 128 px (x2, a multiple of 16), in the model's layout",
              latent is not None and tuple(latent.shape[-2:]) == (16, 256) and latent.ndim == (5 if vae.frames else 4),
              f"{None if latent is None else tuple(latent.shape)}")
        kept.clear()
        one_model = dual(0.5)
        del one_model["5"]["inputs"]["model_2"]
        out, _ = await run(one_model, f"dype-{name}-dual-one-model")
        check(f"Dual Sampler {name}: model_2 not linked, model runs both passes (bit-identical to model_2 = model)",
              out is not None and set(kept) == set(got) == {"first", "second", "latent"} and all(
                  torch.equal(kept[k], got[k]) for k in got), f"{sorted(kept)}")
        kept.clear()
        out, _ = await run(dual(0.5, "disable"), f"dype-{name}-dual-off")
        off = kept.get("latent")
        check(f"Dual Sampler {name}: DyPE was on in the second pass (dype disable gives another second latent)",
              out is not None and off is not None and latent is not None and not torch.equal(off, latent))
        kept.clear()
        out, _ = await run(dual(0.5, dype_auto_scale=2.0), f"dype-{name}-dual-auto-off")
        check(f"Dual Sampler {name}: dype auto with scale_by 2.0 not over dype_auto_scale 2.0 is disable (the same "
              "second latent)", out is not None and off is not None and "latent" in kept and torch.equal(kept["latent"], off))
    finally:
        drop_test_nodes()


async def dype_unsupported():
    """Dual Sampler and DyPE Patcher on a model DyPE does not take (core's Lumina 2 config on the tiny NextDiT): any mode
    but disable stops with the error naming the models DyPE takes, Dual Sampler before its first pass (the model never
    runs); disable runs as the model is. And a DyPE Config set for another model: the error names both."""
    import torch

    patcher = tiny_zimage("Lumina2")
    calls = []
    hook = patcher.model.diffusion_model.register_forward_pre_hook(lambda module, args: calls.append(1))
    kept = {}
    base = dype_test_nodes(patcher, torch.zeros(1, 8, 32), StandInVAE(frames=False), kept)

    async def errors(prompt, label):
        server = Server()
        out, _ = await run(prompt, label, extra_data={"client_id": "test"}, server=server)
        return out, [data.get("exception_message", "") for event, data in server.events if event == "execution_error"]

    try:
        prompt = {**base, "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1), "5": dual_sampler_node(0.0),
                  "k": N("BCTest_DKeep", tag="latent", latent=["5", 2])}
        out, errs = await errors(prompt, "dype-unsupported-dual")
        check("Dual Sampler: dype auto on a model DyPE does not take stops before the first pass, naming the models",
              out is None and not calls and any("DyPE supports Z-Image, Qwen-Image models; this one is Lumina2" in e for e in errs),
              f"{errs} model calls {len(calls)}")
        prompt["5"]["inputs"]["dype"] = "disable"
        kept.clear()
        out, errs = await errors(prompt, "dype-unsupported-dual-off")
        check("Dual Sampler: dype disable on that model runs both passes", out is not None and "latent" in kept and calls,
              f"{errs}")
        prompt["5"]["inputs"].update(dype="auto", dype_auto_scale=2.0)
        kept.clear()
        out, errs = await errors(prompt, "dype-unsupported-dual-auto-off")
        check("Dual Sampler: dype auto with scale_by not over dype_auto_scale on that model is disable: both passes run",
              out is not None and "latent" in kept, f"{errs}")
        out, errs = await errors({**base, "5": N("BC_DyPEPatcher", model=["1", 0], mode="enable", dype_start_sigma=1.0),
                                  "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                                  "6": ksampler_node(["5", 0], ["4", 0], 3, 1.0),
                                  "k": N("BCTest_DKeep", tag="latent", latent=["6", 0])}, "dype-unsupported-patcher")
        check("DyPE Patcher: enable on a model DyPE does not take is an error naming the models", out is None and any(
            "DyPE supports Z-Image, Qwen-Image models" in e for e in errs), f"{errs}")
    finally:
        hook.remove()
        drop_test_nodes()

    base = dype_test_nodes(tiny_zimage(), torch.zeros(1, 8, 32), StandInVAE(frames=False), kept)
    try:
        out, errs = await errors({**base, "c": N("BC_DyPEConfig", model="Qwen-Image", method="vision_yarn", base_resolution=1328,
                                                 dype_scale=2.0, dype_exponent=1.0, yarn_alt_scaling=False, edited=""),
                                  "5": N("BC_DyPEPatcher", model=["1", 0], mode="enable", dype_start_sigma=1.0, dype_config=["c", 0]),
                                  "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                                  "6": ksampler_node(["5", 0], ["4", 0], 3, 1.0),
                                  "k": N("BCTest_DKeep", tag="latent", latent=["6", 0])}, "dype-config-mismatch")
        check("DyPE Patcher: a DyPE Config set for Qwen-Image on a Z-Image model is an error naming both", out is None and any(
            "DyPE Config is set for Qwen-Image, the model is Z-Image" in e for e in errs), f"{errs}")
    finally:
        drop_test_nodes()


async def dual_sampler_start_modes():
    """Dual Sampler's start_mode sigma and auto inside ComfyUI (validate_prompt + PromptExecutor):
    - tiny Z-Image, sigma 0.4 with steps_2 (auto_steps off), DyPE on: bit-identical (both images, the latent) to the core
      chain KSampler -> Upscale Latent By -> DyPE Patcher (dype_start_sigma: the cut's first sigma) -> SamplerCustom on
      the schedule the node cuts (core's beta schedule of 256 steps on the model's model_sampling, its sigma at full
      noise left out, cut at 0.4 into 2 steps by libs/start_sigma.cut_schedule) -> VAE Decode x2;
    - tiny Z-Image, auto at blend_factor 0.5 (the round trip through the pixel way too): the run completes and logs a
      start sigma within [auto_min, auto_max];
    - tiny Qwen-Image under Qwen Image Shift dynamic, sigma 0.4 on the beta scheduler, a 2x second pass at 2048 x 3072:
      Qwen Image Shift takes that pass as a refine pass (its log), and the pass's first model call, where it is
      stopped, is at sigma 0.4 with DyPE's start sigma the same."""
    import importlib

    import comfy.samplers
    import torch

    pkg = NODE_CLASS_MAPPINGS["BC_DualSampler"].__module__.rsplit(".", 2)[0]
    cut_schedule = importlib.import_module(pkg + ".libs.start_sigma").cut_schedule
    patcher = tiny_zimage()
    sampling = patcher.get_model_object("model_sampling")
    full = comfy.samplers.calculate_sigmas(sampling, "beta", 256)
    table = full[int((full >= (float(sampling.sigmas[-1]) + float(sampling.sigmas[-2])) / 2).sum()):]
    cut = cut_schedule(table, 0.4, 2)
    caption = torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(1))
    kept = {}
    base = dype_test_nodes(patcher, caption, StandInVAE(frames=False), kept)
    NODE_CLASS_MAPPINGS["BCTest_DSigmas"] = maker("Sigmas", "SIGMAS", cut)
    lines, root_logger = Lines(), logging.getLogger()
    level = root_logger.level
    root_logger.addHandler(lines)
    root_logger.setLevel(logging.INFO)
    try:
        chain = {**base, "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                 "5": ksampler_node(["1", 0], ["4", 0], 3, 1.0),
                 "6": N("LatentUpscaleBy", samples=["5", 0], upscale_method="bislerp", scale_by=2.0),
                 "7": N("BC_DyPEPatcher", model=["1", 0], mode="enable", dype_start_sigma=float(cut[0])),
                 "s": N("BCTest_DSigmas"), "ks": N("KSamplerSelect", sampler_name="dpmpp_sde"),
                 "8": N("SamplerCustom", model=["7", 0], add_noise=True, noise_seed=4, cfg=1.0, positive=["2", 0],
                        negative=["2", 0], sampler=["ks", 0], sigmas=["s", 0], latent_image=["6", 0]),
                 "9": N("VAEDecode", samples=["5", 0], vae=["3", 0]), "10": N("VAEDecode", samples=["8", 0], vae=["3", 0]),
                 "k1": N("BCTest_DKeep", tag="first", image=["9", 0]), "k2": N("BCTest_DKeep", tag="second", image=["10", 0]),
                 "k3": N("BCTest_DKeep", tag="latent", latent=["8", 0])}
        kept.clear()
        out_a, _ = await run(chain, "start-sigma-chain")
        want = dict(kept)

        def dual(blend, **kw):
            return {**base, "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                    "5": dual_sampler_node(blend, "auto", **kw),
                    "k1": N("BCTest_DKeep", tag="first", image=["5", 0]), "k2": N("BCTest_DKeep", tag="second", image=["5", 1]),
                    "k3": N("BCTest_DKeep", tag="latent", latent=["5", 2])}

        kept.clear()
        out_b, _ = await run(dual(0.0, start_mode="sigma", start_sigma=0.4, auto_steps=False), "start-sigma-dual")
        got = dict(kept)
        check("Dual Sampler start_mode sigma: bit-identical to the core chain with SamplerCustom on the cut schedule (first "
              "and second image, latent)", out_a is not None and out_b is not None
              and set(want) == set(got) == {"first", "second", "latent"} and all(torch.equal(want[k], got[k]) for k in want),
              f"{sorted(want)} {sorted(got)} cut {cut.tolist()}")

        lines.lines.clear()
        kept.clear()
        out, _ = await run(dual(0.5, start_mode="auto"), "start-auto-dual")
        starts = [float(line.rsplit("-> start sigma ", 1)[1].split(",")[0]) for line in lines.lines
                  if "Dual Sampler auto:" in line and "-> start sigma " in line]
        check("Dual Sampler start_mode auto (pixel way's round trip included): runs, its start sigma within [0.15, 0.75]",
              out is not None and "latent" in kept and len(starts) == 1 and 0.15 <= starts[0] <= 0.75,
              f"{starts} {[line for line in lines.lines if 'Dual Sampler' in line]}")
    finally:
        root_logger.removeHandler(lines)
        root_logger.setLevel(level)
        drop_test_nodes()

    class Stop(Exception):
        pass

    qwen = tiny_qwen_image()
    seen = {}

    def stop_at_the_second_pass(module, args, kwargs):
        if args[0].shape[-1] * 8 == 2048:
            seen["call"] = float(args[1].flatten()[0])          # the call's timestep: its sigma (Qwen's multiplier 1)
            seen["start"] = module.pe_embedder.wrapper.step[2].start_sigma
            raise Stop("stopped at the second pass's first model call")

    hook = qwen.model.diffusion_model.register_forward_pre_hook(stop_at_the_second_pass, with_kwargs=True)
    shifted = NODE_CLASS_MAPPINGS["BC_QwenImageShift"]().patch(qwen, "dynamic", 3.0, 1.0, True, 0.02, 256, 8192, 0.5, 0.9)[0]
    lines = Lines()
    root_logger.addHandler(lines)
    root_logger.setLevel(logging.INFO)
    base = dype_test_nodes(shifted, torch.zeros(1, 8, 32), StandInVAE(frames=True), {})
    try:
        drop_dead_models()
        await run({**base, "4": N("EmptySD3LatentImage", width=1024, height=1536, batch_size=1),
                   "5": dual_sampler_node(0.0, "auto", start_mode="sigma", start_sigma=0.4),
                   "k": N("BCTest_DKeep", tag="latent", latent=["5", 2])}, "start-sigma-qwen-shift")
    finally:
        hook.remove()
        root_logger.removeHandler(lines)
        root_logger.setLevel(level)
        drop_test_nodes()
    second = [line for line in lines.lines if "Qwen Image Shift: latent 256x384" in line]
    check("Dual Sampler start_mode sigma under Qwen Image Shift dynamic (beta): the second pass is a refine pass, its "
          "first model call at sigma 0.4, DyPE's start sigma the same",
          len(second) == 1 and "refine: yes" in second[0] and "call" in seen and abs(seen["call"] - 0.4) < 1e-6
          and seen["start"] == seen["call"], f"{second} {seen}")


def drop_dead_models():
    """Collects an earlier run's freed patchers (they sit in reference cycles until a collection) and drops the entries
    of core's loaded models that core's LoadedModel.is_dead() then calls dead (the patcher freed, the model still
    held)."""
    import gc

    import comfy.model_management as mm

    gc.collect()
    mm.current_loaded_models[:] = [m for m in mm.current_loaded_models if not m.is_dead()]


class RopeLog:
    """Which rotary embedder computes inside a module's forward: while on, core's EmbedND.forward logs "core" and the
    pack's DyPE embedder (libs/dype/embed.py, every model's) "dype". watch(module) records, for each forward of
    `module`, (the latent's width in cells, the set of kinds computed during it)."""

    def __init__(self):
        import importlib

        import comfy.ldm.flux.layers

        pkg = NODE_CLASS_MAPPINGS["BC_DyPEPatcher"].__module__.rsplit(".", 2)[0]
        self.classes = {"core": comfy.ldm.flux.layers.EmbedND, "dype": importlib.import_module(f"{pkg}.libs.dype.embed").DyPEEmbedND}
        self.held = {kind: cls.forward for kind, cls in self.classes.items()}
        self.open = []    # the kind lists of the forwards in progress
        self.calls = []   # (module label, width in cells, kinds)
        self.hooks = []
        self.patches = []  # the logged forwards in place, while on

    def __enter__(self):
        for kind, cls in self.classes.items():
            def logged(this, *args, _forward=self.held[kind], _kind=kind, **kwargs):
                for kinds in self.open:
                    kinds.add(_kind)
                return _forward(this, *args, **kwargs)
            self.patches.append(unittest.mock.patch.object(cls, "forward", logged))
            self.patches[-1].start()
        return self

    def __exit__(self, *exc):
        for patch in self.patches:
            patch.stop()
        self.patches.clear()
        for hook in self.hooks:
            hook.remove()

    def watch(self, module, label):
        def enter(m, args, kwargs):
            x = kwargs.get("x", args[0] if args else None)
            self.open.append(set())
            self.calls.append((label, None if x is None else int(x.shape[-1]), self.open[-1]))

        def leave(m, args, output):
            self.open.pop()

        self.hooks += [module.register_forward_pre_hook(enter, with_kwargs=True), module.register_forward_hook(leave, always_call=True)]

    def of(self, label):
        return [(width, kinds) for name, width, kinds in self.calls if name == label]


async def dype_controlnets():
    """ControlNets with DyPE on (DyPE Patcher enable, a 2048 x 64 px latent) inside ComfyUI, each checked by the rotary
    embedder that computes during it (RopeLog): on tiny Qwen-Image core's Fun ControlNet (QwenFunControlNet: the
    diffusion model's embedder, through Apply ControlNet with the stand-in VAE), the InstantX ControlNet (its own
    embedder) and DiffSynth's block-wise model patch (QwenImageDiffsynthControlnet: inside the model); on tiny Z-Image
    DiffSynth's Fun ControlNet model patch (ZImageFunControlnet: the model's rotations). Each computes with DyPE's
    embedder in every step, with core's EmbedND without DyPE (enable on a latent at base_resolution), and the embedders are core's
    after the run. Dual Sampler with the Fun ControlNet: core's in the first pass (1024 px), DyPE's in the second
    (2048 px). An area-conditioned crop (Conditioning Set Area, 1024 of the 2048 px on Z-Image, enable): its model
    calls compute with core's (not larger than base_resolution), the full latent's with DyPE's.

    Before each run the loaded-model entries core's own is_dead() calls dead are dropped: an earlier run's chained
    clones (DiffSynth's, then DyPE's on it) are freed together, so core cannot switch their entry to a parent, and
    core's ControlNet hint re-encode (loaded_models(only_currently_used=True) -> load_models_gpu) would meet it as
    None."""
    import comfy.controlnet
    import comfy.latent_formats
    import comfy.ldm.lumina.controlnet
    import comfy.ldm.qwen_image.controlnet
    import comfy.model_patcher
    import comfy.ops
    import torch

    from comfy_extras.nodes_model_patch import QwenImageBlockWiseControlNet

    ops, cpu = comfy.ops.disable_weight_init, torch.device("cpu")
    image = torch.rand(1, 64, 512, 3, generator=torch.Generator().manual_seed(2))

    def qwen_control(kind, log):
        if kind == "fun":
            model = seeded(comfy.ldm.qwen_image.controlnet.QwenImageFunControlNetModel(
                control_in_features=132, inner_dim=128, num_attention_heads=1, attention_head_dim=128, num_control_blocks=1,
                main_model_double=1, injection_layers=(0,), dtype=torch.float32, device=cpu, operations=ops), 3)
            log.watch(model, "control")
            return comfy.controlnet.QwenFunControlNet(model, compression_ratio=1, latent_format=comfy.latent_formats.Wan21(),
                                                      concat_mask=False, load_device=cpu, manual_cast_dtype=None, extra_conds=[])
        model = seeded(comfy.ldm.qwen_image.controlnet.QwenImageControlNetModel(
            extra_condition_channels=0, dtype=torch.float32, device=cpu, operations=ops, **QWEN_UNET), 4)
        log.watch(model, "control")
        return comfy.controlnet.ControlNet(model, compression_ratio=1, latent_format=comfy.latent_formats.Wan21(), concat_mask=False,
                                           load_device=cpu, manual_cast_dtype=None, extra_conds=[])

    async def sample(label, patcher, vae, width, mode, apply, control=None, patch=None):
        """One KSampler run of `patcher` under DyPE Patcher (mode) with the ControlNet `apply` puts on: "cn" core's
        Apply ControlNet on the conditioning, "qwen" / "zimage" core's DiffSynth node on the model."""
        drop_dead_models()
        kept = {}
        base = dype_test_nodes(patcher, torch.zeros(1, 8, 32), vae, kept, control=control, patch=patch, image=image)
        try:
            prompt = {**base, "i": N("BCTest_DImage"), "4": N("EmptySD3LatentImage", width=width, height=64, batch_size=1),
                      "k": N("BCTest_DKeep", tag="latent", latent=["6", 0])}
            model, cond = ["1", 0], (["2", 0], ["2", 0])
            if apply == "cn":
                prompt["a"] = N("ControlNetApplyAdvanced", positive=["2", 0], negative=["2", 0], control_net=["BCc", 0],
                                image=["i", 0], strength=1.0, start_percent=0.0, end_percent=1.0, vae=["3", 0])
                prompt["BCc"] = N("BCTest_DControl")
                cond = (["a", 0], ["a", 1])
            else:
                prompt["p"] = N("BCTest_DPatch")
                if apply == "qwen":
                    prompt["m"] = N("QwenImageDiffsynthControlnet", model=["1", 0], model_patch=["p", 0], vae=["3", 0],
                                    image=["i", 0], strength=1.0)
                else:
                    prompt["m"] = N("ZImageFunControlnet", model=["1", 0], model_patch=["p", 0], vae=["3", 0], strength=1.0,
                                    image=["i", 0])
                model = ["m", 0]
            prompt["5"] = N("BC_DyPEPatcher", model=model, mode=mode, dype_start_sigma=1.0)
            prompt["6"] = ksampler_node(["5", 0], ["4", 0], 3, 1.0, *cond)
            out, _ = await run(prompt, label)
            return out is not None and "latent" in kept
        finally:
            drop_test_nodes()

    def kinds_of(calls):
        return sorted({kind for _, kinds in calls for kind in kinds}) if calls else None

    qwen = tiny_qwen_image()
    for kind, what in (("fun", "Fun ControlNet (the diffusion model's embedder)"), ("instantx", "InstantX ControlNet (its own embedder)")):
        for width, mode, want in ((2048, "enable", ["dype"]), (1328, "enable", ["core"])):
            with RopeLog() as log:
                control = qwen_control(kind, log)
                ran = await sample(f"dype-qwen-{kind}-{width}", qwen, StandInVAE(frames=True), width, mode, "cn", control=control)
            got = kinds_of(log.of("control"))
            check(f"DyPE Qwen-Image {what}: on a {width} px latent ({mode}) it computes with {want[0]}", ran and got == want,
                  f"ran {ran} computed {got} in {len(log.of('control'))} calls")
        held = control.control_model.pe_embedder if kind == "instantx" else qwen.model.diffusion_model.pe_embedder
        check(f"DyPE Qwen-Image {what}: the embedder is core's after the runs", type(held).__name__ == "EmbedND",
              type(held).__name__)

    blockwise = seeded(QwenImageBlockWiseControlNet(num_layers=1, in_dim=64, additional_in_dim=0, dim=128, device=cpu,
                                                    dtype=torch.float32, operations=ops), 5)
    held_block = blockwise.control_block
    patched_calls = []
    blockwise.control_block = lambda img, cond, block_id: (patched_calls.append(1), held_block(img, cond, block_id))[1]
    patch = comfy.model_patcher.CoreModelPatcher(blockwise, load_device=cpu, offload_device=cpu)
    for width, mode, want in ((2048, "enable", ["dype"]), (1328, "enable", ["core"])):
        patched_calls.clear()
        with RopeLog() as log:
            log.watch(qwen.model.diffusion_model, "model")
            ran = await sample(f"dype-qwen-diffsynth-{width}", qwen, StandInVAE(frames=True), width, mode, "qwen", patch=patch)
        got = kinds_of(log.of("model"))
        check(f"DyPE Qwen-Image DiffSynth ControlNet: on a {width} px latent ({mode}) the model it runs in computes with "
              f"{want[0]}", ran and patched_calls and got == want, f"ran {ran} patch calls {len(patched_calls)} computed {got}")

    zimage = tiny_zimage()
    fun = seeded(comfy.ldm.lumina.controlnet.ZImage_Control(dim=256, n_heads=2, n_kv_heads=2, multiple_of=32,
                                                             ffn_dim_multiplier=8.0 / 3.0, norm_eps=1e-5, qk_norm=True,
                                                             n_control_layers=1, control_in_dim=16, dtype=torch.float32,
                                                             device=cpu, operations=ops), 6)
    patch = comfy.model_patcher.CoreModelPatcher(fun, load_device=cpu, offload_device=cpu)
    for width, mode, want in ((2048, "enable", ["dype"]), (1024, "enable", ["core"])):
        with RopeLog() as log:
            log.watch(zimage.model.diffusion_model, "model")
            log.watch(fun, "control")
            ran = await sample(f"dype-zimage-diffsynth-{width}", zimage, StandInVAE(frames=False), width, mode, "zimage", patch=patch)
        got = kinds_of(log.of("model"))
        check(f"DyPE Z-Image DiffSynth Fun ControlNet: on a {width} px latent ({mode}) the model it runs in computes with "
              f"{want[0]}", ran and log.of("control") and got == want, f"ran {ran} control calls {len(log.of('control'))} "
              f"computed {got}")

    drop_dead_models()
    kept = {}
    with RopeLog() as log:
        control = qwen_control("fun", log)
        base = dype_test_nodes(qwen, torch.zeros(1, 8, 32), StandInVAE(frames=True), kept, control=control, image=image)
        try:
            prompt = {**base, "i": N("BCTest_DImage"), "BCc": N("BCTest_DControl"),
                      "a": N("ControlNetApplyAdvanced", positive=["2", 0], negative=["2", 0], control_net=["BCc", 0], image=["i", 0],
                             strength=1.0, start_percent=0.0, end_percent=1.0, vae=["3", 0]),
                      "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                      "5": dual_sampler_node(0.0, "auto", positive=("a", 0), negative=("a", 1)),
                      "k": N("BCTest_DKeep", tag="latent", latent=["5", 2])}
            out, _ = await run(prompt, "dype-qwen-fun-dual")
        finally:
            drop_test_nodes()
    by_width = {}
    for width, kinds in log.of("control"):
        by_width.setdefault(width, set()).update(kinds)
    check("Dual Sampler Qwen-Image Fun ControlNet: core's embedder in the first pass (1024 px), DyPE's in the second "
          "(2048 px)", out is not None and by_width == {128: {"core"}, 256: {"dype"}}, f"{by_width}")

    drop_dead_models()
    kept = {}
    base = dype_test_nodes(zimage, torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(1)), StandInVAE(frames=False), kept)
    try:
        prompt = {**base, "s": N("ConditioningSetArea", conditioning=["2", 0], width=1024, height=64, x=0, y=0, strength=1.0),
                  "c": N("ConditioningCombine", conditioning_1=["2", 0], conditioning_2=["s", 0]),
                  "4": N("EmptySD3LatentImage", width=2048, height=64, batch_size=1),
                  "5": N("BC_DyPEPatcher", model=["1", 0], mode="enable", dype_start_sigma=1.0),
                  "6": ksampler_node(["5", 0], ["4", 0], 3, 1.0, ["c", 0], ["2", 0]),
                  "k": N("BCTest_DKeep", tag="latent", latent=["6", 0])}
        with RopeLog() as log:
            log.watch(zimage.model.diffusion_model, "model")
            out, _ = await run(prompt, "dype-zimage-area")
    finally:
        drop_test_nodes()
    by_width = {}
    for width, kinds in log.of("model"):
        by_width.setdefault(width, set()).update(kinds)
    check("DyPE Z-Image area conditioning: the 1024 px crop's model calls compute with core's embedder, the 2048 px "
          "latent's with DyPE's", out is not None and by_width == {128: {"core"}, 256: {"dype"}}, f"{by_width}")


def detailer_zimage_patch():
    """The detailer's cut of Z-Image's Fun ControlNet (pipelines/detailer/conditioning.crop_model) on a model
    patched by core's own ZImageFunControlnet node, with an inpaint image and a mask: a Union 2.1-shaped
    ZImage_Control (inpaint channels) built on the meta device, no weights (the node reads its class and
    additional_in_dim; a call past the last control block returns before the model runs), a stand-in VAE, and
    a stand-in model holding Z-Image's model sampling (the node reads the patch's sigma range from it).
    Core's patch is found although core loads its module under the file's path; on a clone, its hint,
    inpaint image and mask are cut to the crop, its sigma range kept, and core's own call encodes the cut at
    the crop's sampling size; the model connected keeps its lists, its patch and the patch's encode."""
    import importlib

    import comfy.ldm.lumina.controlnet
    import comfy.model_patcher
    import comfy.model_sampling
    import comfy.ops
    import torch

    pkg = NODE_CLASS_MAPPINGS["BC_Detailer"].__module__.rsplit(".", 2)[0]
    cond = importlib.import_module(f"{pkg}.pipelines.detailer.conditioning")
    crop = importlib.import_module(f"{pkg}.pipelines.detailer.region").Crop(32, 16, 96, 80, 512, 512)

    class VAE:
        def __init__(self):
            self.encoded = []

        def encode(self, pixels):
            self.encoded.append(tuple(pixels.shape))
            return torch.zeros(pixels.shape[0], 16, pixels.shape[1] // 8, pixels.shape[2] // 8)

        def spacial_compression_encode(self):
            return 8

    control = comfy.ldm.lumina.controlnet.ZImage_Control(dim=64, n_heads=2, n_kv_heads=2, n_control_layers=3, additional_in_dim=17,
                                                         refiner_control=True, device="meta", operations=comfy.ops.manual_cast)
    base = torch.nn.Linear(1, 1)
    # Z-Image's sampling settings (comfy/supported_models.py ZImage): end_percent 0.5 -> the sigma range (1.0, 0.75)
    base.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow(types.SimpleNamespace(sampling_settings={"multiplier": 1.0, "shift": 3.0}))
    model = comfy.model_patcher.ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
    image, mask, vae = torch.rand(1, 96, 128, 3), torch.zeros(1, 96, 128), VAE()
    mask[:, 20:60, 40:90] = 1.0
    patched = NODE_CLASS_MAPPINGS["ZImageFunControlnet"]().diffsynth_controlnet(
        model, types.SimpleNamespace(model=control), vae, image=image, strength=0.8, inpaint_image=image, mask=mask, end_percent=0.5)[0]
    lists = patched.model_options["transformer_options"]["patches"]
    patch = lists["double_block"][0]
    held = (patch.image, patch.inpaint_image, patch.mask, patch.encoded_image)
    entries = {name: list(entry) for name, entry in lists.items()}

    out = cond.crop_model(patched, crop, 128, 96)
    cut_lists = out.model_options["transformer_options"]["patches"]
    cut = cut_lists["double_block"][0]
    check("Detailer Z-Image ControlNet: core's patch found and copied on a clone, one copy in both of core's lists",
          out is not patched and type(cut) is type(patch) and cut is not patch and cut_lists["noise_refiner"] == [cut]
          and len(cut_lists["double_block"]) == 1, f"{ {k: [type(p).__name__ for p in v] for k, v in cut_lists.items()} }")
    check("Detailer Z-Image ControlNet: the hint, the inpaint image and core's mask cut to the crop, no encode kept",
          torch.equal(cut.image, image[:, 16:80, 32:96]) and torch.equal(cut.inpaint_image, image[:, 16:80, 32:96])
          and cut.mask.shape == (1, 1, 1, 64, 64) and torch.equal(cut.mask, patch.mask[..., 16:80, 32:96])
          and cut.encoded_image is None and cut.temp_data is None,
          f"{tuple(cut.image.shape)} {tuple(cut.mask.shape)} {cut.encoded_image is None}")
    check("Detailer Z-Image ControlNet: the cut keeps the patch's sigma range (start_percent / end_percent)",
          cut.sigma_range == patch.sigma_range == (1.0, 0.75), f"{cut.sigma_range} {patch.sigma_range}")

    vae.encoded.clear()
    latent = torch.zeros(1, 16, crop.height // 8, crop.width // 8)
    cut({"x": latent, "img": None, "img_input": None, "txt": None, "pe": None, "vec": None, "block_index": 30, "block_type": "double",
         "transformer_options": {"sigmas": torch.tensor([0.9])}})  # a sigma inside the range: core's call runs
    check("Detailer Z-Image ControlNet: core's call encodes the cut hint and inpaint image at the crop's sampling size",
          vae.encoded == [(1, 512, 512, 3)] * 2 and tuple(cut.encoded_image.shape) == (1, 33, 64, 64), f"{vae.encoded}")
    check("Detailer Z-Image ControlNet: the model connected keeps its lists, its patch and the patch's hint and encode",
          {name: list(entry) for name, entry in lists.items()} == entries and lists["double_block"][0] is patch
          and all(a is b for a, b in zip((patch.image, patch.inpaint_image, patch.mask, patch.encoded_image), held))
          and tuple(patch.encoded_image.shape) == (1, 33, 12, 16), f"{tuple(patch.encoded_image.shape)}")


def detailer_qwen_fun_controlnet():
    """The detailer's cut of a ControlNet in the conditioning (pipelines/detailer/conditioning.crop_conditioning)
    on Qwen-Image's Fun ControlNet as core's Apply ControlNet (ControlNetApplyAdvanced) puts it there: a
    QwenFunControlNet configured as core's loader configures it (load_controlnet_qwen_fun), its control model
    an empty torch module (no weights) that core wraps in its patcher as it wraps a loaded one, and a
    stand-in VAE that records what it is given and stops get_control before the control model would run.
    Each link is copied through core's own copy(), so the copy keeps its class and settings and drops the
    hint core cached for another latent size; the hint is cut to the crop, and core scales the cut to the
    crop's sampling size before its VAE encode."""
    import importlib

    import comfy.controlnet
    import comfy.latent_formats
    import comfy.utils
    import torch

    pkg = NODE_CLASS_MAPPINGS["BC_Detailer"].__module__.rsplit(".", 2)[0]
    cond = importlib.import_module(f"{pkg}.pipelines.detailer.conditioning")
    crop = importlib.import_module(f"{pkg}.pipelines.detailer.region").Crop(32, 16, 96, 80, 512, 512)

    class Stop(Exception):
        pass

    class VAE:
        def __init__(self):
            self.encoded = []

        def encode(self, pixels):
            self.encoded.append(pixels.clone())
            raise Stop  # the control model (no weights) would run next

        def spacial_compression_encode(self):
            return 8

    vae = VAE()
    control = comfy.controlnet.QwenFunControlNet(torch.nn.Module(), compression_ratio=1, latent_format=comfy.latent_formats.Wan21(),
                                                 concat_mask=False, load_device=torch.device("cpu"), extra_conds=[])
    image = torch.rand(1, 96, 128, 3)
    positive, negative = nodes.ControlNetApplyAdvanced().apply_controlnet([[torch.zeros(1, 2, 4), {}]], [[torch.zeros(1, 2, 4), {}]],
                                                                          control, image, 1.0, 0.0, 1.0, vae=vae)
    applied = positive[0][1]["control"]
    applied.cond_hint = torch.zeros(1, 16, 1, 12, 16)  # the hint core cached in a run at the image's own size
    held = (applied.cond_hint_original, applied.cond_hint, dict(positive[0][1]), dict(negative[0][1]))

    done = {}
    cut_positive = cond.crop_conditioning(positive, crop, 128, 96, done)
    cut_negative = cond.crop_conditioning(negative, crop, 128, 96, done)
    cut = cut_positive[0][1]["control"]
    check("Detailer Qwen Fun ControlNet: the copy keeps core's class", type(cut) is comfy.controlnet.QwenFunControlNet
          and cut is not applied, f"{type(cut).__name__}")
    check("Detailer Qwen Fun ControlNet: the positive and the negative share one copy, as Apply ControlNet shares one link",
          cut_negative[0][1]["control"] is cut)
    check("Detailer Qwen Fun ControlNet: the copy keeps the VAE, the latent format and the mask settings",
          cut.vae is vae and cut.latent_format is applied.latent_format and cut.concat_mask is False and cut.extra_concat_orig == []
          and cut.extra_conds == [] and cut.compression_ratio == 1 and cut.upscale_algorithm == applied.upscale_algorithm
          and (cut.strength, cut.timestep_percent_range) == (1.0, (0.0, 1.0)), f"{cut.vae} {cut.concat_mask} {cut.extra_concat_orig}")
    check("Detailer Qwen Fun ControlNet: the copy has no cached hint", cut.cond_hint is None)
    check("Detailer Qwen Fun ControlNet: the hint cut to the crop", tuple(cut.cond_hint_original.shape) == (1, 3, 64, 64)
          and torch.equal(cut.cond_hint_original, image.movedim(-1, 1)[..., 16:80, 32:96]), f"{tuple(cut.cond_hint_original.shape)}")

    cut.control_model = types.SimpleNamespace(dtype=torch.float32)  # get_control reads its dtype before the hint
    try:
        cut.get_control(torch.zeros(1, 16, crop.height // 8, crop.width // 8), torch.tensor([0.5]), {"c_crossattn": torch.zeros(1, 2, 4)},
                        [1], {})
    except Stop:
        pass
    want = comfy.utils.common_upscale(cut.cond_hint_original, crop.width, crop.height, cut.upscale_algorithm, "center").movedim(1, -1)
    check("Detailer Qwen Fun ControlNet: core's get_control hands the VAE the cut hint at the crop's sampling size",
          len(vae.encoded) == 1 and torch.equal(vae.encoded[0], want), f"{[tuple(e.shape) for e in vae.encoded]}")
    check("Detailer Qwen Fun ControlNet: the conditioning and the ControlNet connected are left as they are",
          positive[0][1] == held[2] and negative[0][1] == held[3] and positive[0][1]["control"] is applied
          and applied.cond_hint_original is held[0] and applied.cond_hint is held[1] and applied.previous_controlnet is None)


def detailer_model(blocks=0, shift=3.0):
    """A ModelPatcher over a stand-in model for the detailer's model-patch sections, no weights: a flow model
    sampling at `shift` (the nodes read their sigma range from it) and a diffusion model with `blocks`
    transformer blocks (Qwen-Image 2.1's Fun ControlNet reads their count)."""
    import comfy.model_patcher
    import comfy.model_sampling
    import torch

    base = torch.nn.Module()
    settings = types.SimpleNamespace(sampling_settings={"multiplier": 1.0, "shift": shift})
    base.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow(settings)
    diffusion_model = torch.nn.Module()
    diffusion_model.transformer_blocks = torch.nn.ModuleList(torch.nn.Identity() for _ in range(blocks))
    base.diffusion_model = diffusion_model
    return comfy.model_patcher.ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))


def detailer_qwen21_patch():
    """The detailer's cut of Qwen-Image 2.1's Fun ControlNet (pipelines/detailer/conditioning.crop_model) on a
    model patched by core's own ZImageFunControlnet node, with an inpaint image and a mask: a
    QwenImage21FunControl built on the meta device, no weights (the node reads its class, the registration
    its count of control blocks), a stand-in VAE, and a stand-in model with Qwen-Image 2.1's model sampling
    and four blocks. Core registers the patch as its bound DIFFUSION_MODEL wrapper and a block patch on
    every second block; on a clone, both reach one copy whose hint, inpaint image and mask are cut to the
    crop (core scales them as they are), its strength, sigma range and blocks kept; core's model_patches_to
    runs on the clone, and core's own wrapper computes the control from the cut at the crop's sampling size;
    the model connected keeps its wrapper, its block patches and its patch, which computed nothing."""
    import importlib

    import comfy.ldm.qwen_image21.model
    import comfy.ops
    import comfy.patcher_extension
    import torch

    pkg = NODE_CLASS_MAPPINGS["BC_Detailer"].__module__.rsplit(".", 2)[0]
    cond = importlib.import_module(f"{pkg}.pipelines.detailer.conditioning")
    crop = importlib.import_module(f"{pkg}.pipelines.detailer.region").Crop(32, 16, 96, 80, 512, 512)

    class VAE:
        def __init__(self):
            self.encoded = []

        def encode(self, pixels):
            self.encoded.append(tuple(pixels.shape))
            return torch.zeros(pixels.shape[0], 64, pixels.shape[1] // 16, pixels.shape[2] // 16)

        def spacial_compression_encode(self):
            return 16

    control = comfy.ldm.qwen_image21.model.QwenImage21FunControl(num_blocks=2, inner_dim=64, attention_head_dim=32, device="meta",
                                                                 operations=comfy.ops.manual_cast)
    model = detailer_model(blocks=4, shift=0.69)  # Qwen-Image 2.1's sampling settings (comfy/supported_models.py QwenImage21)
    image, mask, vae = torch.rand(1, 96, 128, 3), torch.zeros(1, 96, 128), VAE()
    mask[:, 20:60, 40:90] = 1.0
    patched = NODE_CLASS_MAPPINGS["ZImageFunControlnet"]().diffsynth_controlnet(
        model, types.SimpleNamespace(model=control), vae, image=image, strength=0.8, inpaint_image=image, mask=mask, end_percent=0.5)[0]
    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    wrappers = list(patched.wrappers[kind][None])
    patch = wrappers[0].__self__
    dit = patched.model_options["transformer_options"]["patches_replace"]["dit"]
    held, images = dict(dit), (patch.image, patch.inpaint_image, patch.mask)

    out = cond.crop_model(patched, crop, 128, 96)
    cut_wrappers = out.wrappers[kind][None]
    cut = cut_wrappers[0].__self__
    cut_dit = out.model_options["transformer_options"]["patches_replace"]["dit"]
    check("Detailer Qwen-Image 2.1 ControlNet: core's patch found behind its wrapper and copied on a clone; the wrapper and both "
          "block patches reach the copy",
          out is not patched and type(cut) is type(patch) and cut is not patch and len(cut_wrappers) == 1
          and cut_wrappers[0].__func__ is type(patch).diffusion_model_wrapper and sorted(cut_dit) == [("single_block", 0), ("single_block", 2)]
          and all(type(b) is type(held[k]) and b is not held[k] and b.control_patch is cut and b.block_index == k[1] and b.previous is None
                  for k, b in cut_dit.items()), f"{type(cut).__name__} { {k: type(b).__name__ for k, b in cut_dit.items()} }")
    check("Detailer Qwen-Image 2.1 ControlNet: the hint, the inpaint image and the mask cut to the crop, no control kept",
          torch.equal(cut.image, image[:, 16:80, 32:96]) and torch.equal(cut.inpaint_image, image[:, 16:80, 32:96])
          and torch.equal(cut.mask, mask[:, 16:80, 32:96]) and cut.control is None, f"{tuple(cut.image.shape)} {tuple(cut.mask.shape)}")
    check("Detailer Qwen-Image 2.1 ControlNet: the cut keeps the patch's strength, sigma range (end_percent) and blocks",
          (cut.strength, cut.sigma_range, cut.injection_layers) == (0.8, patch.sigma_range, [0, 2]) and patch.sigma_range[0] == 1.0
          and 0.0 < patch.sigma_range[1] < 1.0, f"{cut.sigma_range} {cut.injection_layers}")

    out.model_patches_to(torch.device("cpu"))
    vae.encoded.clear()
    latent = torch.zeros(1, 64, crop.height // 16, crop.width // 16)
    ran = cut_wrappers[0](lambda *args: "ran", latent, None, None, None, None, {"sigmas": torch.tensor([0.9])})  # inside the range
    check("Detailer Qwen-Image 2.1 ControlNet: core's wrapper computes the control from the cut hint and inpaint image at the crop's "
          "sampling size", ran == "ran" and vae.encoded == [(1, 512, 512, 3)] * 2 and tuple(cut.control.shape) == (1, 129, 32, 32),
          f"{vae.encoded} {None if cut.control is None else tuple(cut.control.shape)}")
    check("Detailer Qwen-Image 2.1 ControlNet: the model connected keeps its wrapper, its block patches and its patch, which "
          "computed nothing", patched.wrappers[kind][None] == wrappers and dit == held and all(b.control_patch is patch for b in dit.values())
          and all(a is b for a, b in zip((patch.image, patch.inpaint_image, patch.mask), images)) and patch.control is None)


def detailer_areas():
    """The detailer's areas (pipelines/detailer/conditioning.place_areas) through core's own area code: core's
    Conditioning (Set Area), Conditioning (Set Area Percentage) and Conditioning (Set Area Percentage Video) on a
    1024 x 768 px image, each resolved and narrowed by core (samplers.resolve_areas_and_cond_masks_multidim,
    get_area_and_mult) on the whole image's latent (8 px a cell; 5-D for the video node) and, placed, on the 4-D and
    5-D latents of a 320 x 240 px crop sampled at 1024 x 768 px by a 16x VAE (5 image px a cell): in the crop core
    samples the image pixels it samples in the whole image, cut to the crop, within half a cell of the crop's latent.
    Core cannot take a 2-D percentage on a 5-D latent itself (its resolve indexes past the area); placed, it can."""
    import importlib

    import comfy.samplers
    import torch

    pkg = NODE_CLASS_MAPPINGS["BC_Detailer"].__module__.rsplit(".", 2)[0]
    cond = importlib.import_module(f"{pkg}.pipelines.detailer.conditioning")
    crop = importlib.import_module(f"{pkg}.pipelines.detailer.region").Crop(200, 100, 520, 340, 1024, 768)
    base = [[torch.zeros(1, 2, 4), {}]]
    made = {  # each: the image's rows 64-256 / 192-576 px, columns 320-576 / 256-512 px
        "Conditioning (Set Area)": NODE_CLASS_MAPPINGS["ConditioningSetArea"]().append(base, 256, 192, 320, 64, 1.0)[0],
        "Conditioning (Set Area Percentage)":
            NODE_CLASS_MAPPINGS["ConditioningSetAreaPercentage"]().append(base, 0.25, 0.5, 0.25, 0.25, 1.0)[0],
        "Conditioning (Set Area Percentage Video)":
            NODE_CLASS_MAPPINGS["ConditioningSetAreaPercentageVideo"]().append(base, 0.25, 0.5, 1.0, 0.25, 0.25, 0.0, 1.0)[0],
    }

    def window(extra, dims):
        """(top, bottom, left, right): the cells of a latent of `dims` core samples the entry on."""
        conds = [dict(extra, model_conds={}, uuid=uuid.uuid4())]
        comfy.samplers.resolve_areas_and_cond_masks_multidim(conds, dims, "cpu")
        a = comfy.samplers.get_area_and_mult(conds[0], torch.zeros(1, 4, *dims), torch.tensor([0.5])).area
        n = len(a) // 2
        return a[2 * n - 2], a[2 * n - 2] + a[n - 2], a[2 * n - 1], a[2 * n - 1] + a[n - 1]

    for name, conditioning in made.items():
        whole = [side * 8 for side in window(conditioning[0][1], (1, 96, 128) if "Video" in name else (96, 128))]
        want = (max(whole[0], crop.y0), min(whole[1], crop.y1), max(whole[2], crop.x0), min(whole[3], crop.x1))
        for dims in ((48, 64), (1, 48, 64)):
            (placed,) = cond.place_areas(conditioning, crop, 1024, 768, dims, "positive")
            cells = window(placed[1], dims)
            got = (crop.y0 + cells[0] * 5, crop.y0 + cells[1] * 5, crop.x0 + cells[2] * 5, crop.x0 + cells[3] * 5)
            check(f"Detailer areas: {name} placed on a {len(dims) + 2}-D latent of a crop: core samples the image's area cut to "
                  "the crop, within half a cell", max(abs(a - b) for a, b in zip(got, want)) <= 2.5
                  and placed[1]["strength"] == 1.0, f"whole {whole} crop {cells} -> {got} want {want}")


def detailer_controlnet_kinds():
    """The detailer's cut (pipelines/detailer/conditioning.crop_conditioning) of every ControlBase class of core's
    comfy/controlnet.py, each built without weights (the three ControlNet kinds on an empty torch module, which
    core wraps in its patcher as it wraps a loaded one) and applied by core's Apply ControlNet with a strength, a
    step range and a mask as an extra concat (as Apply ControlNet Inpainting hands one on): each copy, made by
    core's own copy(), keeps its class and settings, with its hint and its mask cut to the crop; the ControlNet
    connected keeps its own. Core has no other ControlBase class."""
    import importlib

    import comfy.controlnet as cn
    import comfy.latent_formats
    import torch

    pkg = NODE_CLASS_MAPPINGS["BC_Detailer"].__module__.rsplit(".", 2)[0]
    cond = importlib.import_module(f"{pkg}.pipelines.detailer.conditioning")
    crop = importlib.import_module(f"{pkg}.pipelines.detailer.region").Crop(32, 16, 96, 80, 512, 512)

    def subclasses(c):
        return {s for k in c.__subclasses__() for s in {k, *subclasses(k)}}

    cpu = torch.device("cpu")
    made = [cn.ControlNet(torch.nn.Module(), load_device=cpu),
            cn.QwenFunControlNet(torch.nn.Module(), compression_ratio=1, latent_format=comfy.latent_formats.Wan21(), load_device=cpu,
                                 extra_conds=[]),
            cn.ControlNetSD35(torch.nn.Module(), compression_ratio=1, latent_format=comfy.latent_formats.SD3(), concat_mask=True,
                              load_device=cpu),
            cn.ControlLora({"input_hint_block.0.weight": torch.zeros(16, 3, 3, 3)}),
            cn.T2IAdapter(None, 3, 8, "nearest-exact", device=cpu)]
    found = {k for k in subclasses(cn.ControlBase) if k.__module__ == "comfy.controlnet"}
    check("Detailer ControlNets: core's comfy/controlnet.py has these five ControlBase classes and no other",
          found == {type(c) for c in made}, f"{sorted(k.__name__ for k in found)}")
    image, mask, vae = torch.rand(1, 96, 128, 3), torch.rand(1, 1, 96, 128), object()
    settings = ("strength", "timestep_percent_range", "compression_ratio", "upscale_algorithm", "latent_format", "vae", "concat_mask",
                "global_average_pooling", "strength_type", "preprocess_image", "control_model", "control_weights", "t2i_model", "channels_in")
    for control in made:
        positive, _ = nodes.ControlNetApplyAdvanced().apply_controlnet([[torch.zeros(1, 2, 4), {}]], [[torch.zeros(1, 2, 4), {}]], control,
                                                                       image, 0.7, 0.1, 0.9, vae=vae, extra_concat=[mask])
        applied = positive[0][1]["control"]
        cut = cond.crop_conditioning(positive, crop, 128, 96, {})[0][1]["control"]
        check(f"Detailer ControlNets: {type(control).__name__} copied with its class and settings, its hint and mask cut to the crop",
              type(cut) is type(applied) and cut is not applied and all(getattr(cut, k, None) is getattr(applied, k, None) for k in settings)
              and (cut.strength, cut.timestep_percent_range) == (0.7, (0.1, 0.9))
              and torch.equal(cut.cond_hint_original, image.movedim(-1, 1)[..., 16:80, 32:96]) and len(cut.extra_concat_orig) == 1
              and torch.equal(cut.extra_concat_orig[0], mask[..., 16:80, 32:96])
              and applied.cond_hint_original.shape[-2:] == (96, 128) and applied.extra_concat_orig[0] is mask,
              f"{type(cut).__name__} {[k for k in settings if getattr(cut, k, None) is not getattr(applied, k, None)]}")


def detailer_model_patch_kinds():
    """The detailer's cut (pipelines/detailer/conditioning.crop_model) of core's other model-patch ControlNets,
    each core's own class on a model as its node patches it, no weights (stand-ins for the ControlNet model and
    the VAE): DiffSynthCnetPatch (Apply Qwen Image DiffSynth ControlNet, with a mask), WanUni3CCnetPatch (built
    and registered as Apply Wan Uni3C ControlNet does, which needs a Uni3C model), AnimaLLLitePatch with its
    attention and MLP patches (Apply Anima LLLite, with a mask) and MiniMaxH3FunControlPatch with its wrapper
    and block patches (Apply MiniMax H3 Fun ControlNet). On a clone, one copy, reached from everywhere the node
    put the patch, holds core's images and masks cut to the crop with what core computed from them dropped and
    every other setting kept; core's model_patches_to runs on the clone, and the DiffSynth copy encodes the
    cut at the crop's sampling size on its first call. SUPIRPatch, as Apply SUPIR Patch registers it, is an
    error that names it."""
    import importlib
    import sys

    import comfy.ldm.supir.supir_patch
    import comfy.patcher_extension
    import torch

    pkg = NODE_CLASS_MAPPINGS["BC_Detailer"].__module__.rsplit(".", 2)[0]
    cond = importlib.import_module(f"{pkg}.pipelines.detailer.conditioning")
    crop = importlib.import_module(f"{pkg}.pipelines.detailer.region").Crop(32, 16, 96, 80, 512, 512)
    extras = sys.modules[NODE_CLASS_MAPPINGS["QwenImageDiffsynthControlnet"].__module__]

    class VAE:
        """Qwen-Image's VAE as the patches see it: 8x, a (B, 16, 1, h, w) latent."""

        def __init__(self):
            self.encoded = []

        def encode(self, pixels):
            self.encoded.append(tuple(pixels.shape))
            return torch.zeros(pixels.shape[0], 16, 1, pixels.shape[1] // 8, pixels.shape[2] // 8)

        def spacial_compression_encode(self):
            return 8

    image, video, mask, vae = torch.rand(1, 96, 128, 3), torch.rand(2, 96, 128, 3), torch.zeros(1, 96, 128), VAE()
    mask[:, 20:60, 40:90] = 1.0
    box, box_hwc = (..., slice(16, 80), slice(32, 96)), (slice(None), slice(16, 80), slice(32, 96))

    # DiffSynth: the mask scaled onto the latent as it is (same aspect here), the hint encoded when applied
    diffsynth = types.SimpleNamespace(model=types.SimpleNamespace(additional_in_dim=4, process_input_latent_image=lambda x: x,
                                                                  control_block=lambda img, hint, index: torch.zeros_like(img)))
    patched = NODE_CLASS_MAPPINGS["QwenImageDiffsynthControlnet"]().diffsynth_controlnet(detailer_model(), diffsynth, vae, image, 0.8,
                                                                                                mask=mask, end_percent=0.5)[0]
    patch = patched.model_options["transformer_options"]["patches"]["double_block"][0]
    out = cond.crop_model(patched, crop, 128, 96)
    cut = out.model_options["transformer_options"]["patches"]["double_block"][0]
    out.model_patches_to(torch.device("cpu"))
    vae.encoded.clear()
    cut({"x": torch.zeros(1, 16, 1, crop.height // 8, crop.width // 8), "img": torch.zeros(1, 32, 8), "block_index": 0,
         "transformer_options": {"sigmas": torch.tensor([0.9])}})
    check("Detailer DiffSynth ControlNet: core's patch copied on a clone, its hint and mask cut, strength and sigma range kept",
          type(cut) is extras.DiffSynthCnetPatch and cut is not patch and torch.equal(cut.image, image[box_hwc])
          and torch.equal(cut.mask, patch.mask[box]) and (cut.strength, cut.sigma_range) == (0.8, patch.sigma_range))
    check("Detailer DiffSynth ControlNet: core's call encodes the cut hint at the crop's sampling size; the model connected keeps "
          "its patch and its encode", vae.encoded == [(1, 512, 512, 3)] and tuple(cut.encoded_image.shape) == (1, 17, 1, 64, 64)
          and patched.model_options["transformer_options"]["patches"]["double_block"] == [patch]
          and tuple(patch.encoded_image.shape) == (1, 17, 1, 12, 16)
          and patch.encoded_image_size == (96, 128), f"{vae.encoded} {tuple(cut.encoded_image.shape)}")

    # Wan's Uni3C
    patched = detailer_model().clone()
    patch = extras.WanUni3CCnetPatch(types.SimpleNamespace(), video, vae, None, 0.8, 1.0, 0.25)
    patched.set_model_double_block_patch(patch)
    out = cond.crop_model(patched, crop, 128, 96)
    cut = out.model_options["transformer_options"]["patches"]["double_block"][0]
    out.model_patches_to(torch.device("cpu"))
    check("Detailer Uni3C ControlNet: core's patch copied on a clone, its render video cut, nothing encoded kept, settings kept",
          type(cut) is extras.WanUni3CCnetPatch and cut is not patch and torch.equal(cut.render_video, video[box_hwc])
          and cut.prepared_render is None and (cut.strength, cut.sigma_start, cut.sigma_end, cut.vae) == (0.8, 1.0, 0.25, vae)
          and patch.render_video is video)

    # Anima's LLLite: the patch and the three that read what it computes by the patch object
    import comfy.ldm.anima.lllite as lllite

    anima = types.SimpleNamespace(model=types.SimpleNamespace(cond_in_channels=4))  # an inpaint LLLite: hint and mask
    patched = NODE_CLASS_MAPPINGS["AnimaLLLiteApply"]().apply_patch(detailer_model(), anima, image, 0.8, 0.0, 0.5, mask=mask)[0]
    lists = patched.model_options["transformer_options"]["patches"]
    patch = lists["post_input"][0]
    out = cond.crop_model(patched, crop, 128, 96)
    cut_lists = out.model_options["transformer_options"]["patches"]
    cut = cut_lists["post_input"][0]
    out.model_patches_to(torch.device("cpu"))
    check("Detailer Anima LLLite: core's patch copied on a clone, its hint and mask cut, settings kept",
          type(cut) is lllite.AnimaLLLitePatch and cut is not patch and torch.equal(cut.image, image[box_hwc])
          and torch.equal(cut.mask, mask[box])
          and (cut.strength, cut.sigma_start, cut.sigma_end) == (0.8, patch.sigma_start, patch.sigma_end))
    check("Detailer Anima LLLite: its attention and MLP patches copied, each reaching the copy; the model connected keeps its own",
          all(type(cut_lists[n][0]) is type(lists[n][0]) and cut_lists[n][0].patch is cut and lists[n][0].patch is patch
              for n in ("attn1_patch", "attn2_patch", "mlp_patch")) and cut_lists["attn1_patch"][0].targets is lists["attn1_patch"][0].targets)

    # MiniMax H3's Fun ControlNet: a wrapper and a block patch per injection layer
    minimax = NODE_CLASS_MAPPINGS["MiniMaxH3FunControlNetApply"]
    patched = minimax.execute(detailer_model(), types.SimpleNamespace(model=types.SimpleNamespace(injection_layers=(0, 5))), vae, 0.8, 0.0, 0.5,
                              control_video=video, mask=mask, source_video=video).args[0]
    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    patch = patched.wrappers[kind][None][0].__self__
    out = cond.crop_model(patched, crop, 128, 96)
    cut = out.wrappers[kind][None][0].__self__
    blocks = out.model_options["transformer_options"]["patches_replace"]["dit"]
    out.model_patches_to(torch.device("cpu"))
    check("Detailer MiniMax H3 ControlNet: core's patch copied on a clone, its wrapper and block patches reaching the copy, its "
          "videos and mask cut, nothing computed kept, settings kept",
          type(cut) is type(patch) and cut is not patch and sorted(blocks) == [("double_block", 0), ("double_block", 5)]
          and all(b.control_patch is cut for b in blocks.values()) and torch.equal(cut.control_video, patch.control_video[box])
          and torch.equal(cut.source_video, patch.source_video[box]) and torch.equal(cut.mask, mask[box]) and cut.control_latent is None
          and (cut.strength, cut.sigma_start, cut.sigma_end) == (0.8, patch.sigma_start, patch.sigma_end)
          and all(b.control_patch is patch for b in patched.model_options["transformer_options"]["patches_replace"]["dit"].values()))

    # SUPIR: the whole image's latent
    patched = detailer_model().clone()
    comfy.ldm.supir.supir_patch.SUPIRPatch(types.SimpleNamespace(), [], torch.zeros(1, 4, 12, 16), 1.0, 1.0).register(patched)
    try:
        cond.crop_model(patched, crop, 128, 96)
        error = ""
    except ValueError as e:
        error = str(e)
    check("Detailer SUPIR: core's SUPIRPatch on the model is an error that names it", "SUPIRPatch" in error and "cannot use" in error, error)


def detailer_model_record():
    """The model the Detailer samples a region with is one clone below the model connected, so ComfyUI's record of it
    (comfy.model_management.LoadedModel) survives an interrupt. ComfyUI's executor leaves an interrupted node's frames
    in a reference cycle, so the sampled patcher is freed by the garbage collector, and the record follows a freed
    patcher to its parent only while that parent lives: the model connected does (ComfyUI's cache holds it), a clone
    the Detailer made dies in the same collection, and the record is then dead (every later model load warns "memory
    leak with model ..." and runs a full collection). Core's own ModelPatcher, LoadedModel, Differential Diffusion and
    DiffSynth ControlNet node (a model-patch ControlNet: each crop gets a clone of its own) on CPU, no weights; the
    sampler is a stand-in that takes the record and raises core's interrupt. A model without a model-patch ControlNet
    samples the run's Differential Diffusion clone, one with it the crop's own. Control: a clone of the run's
    Differential Diffusion clone, the structure the Detailer had, loses the record."""
    import gc
    import importlib

    import comfy.model_management as mm
    import torch

    pkg = NODE_CLASS_MAPPINGS["BC_Detailer"].__module__.rsplit(".", 2)[0]
    core = importlib.import_module(f"{pkg}.pipelines.detailer.core")
    cond = importlib.import_module(f"{pkg}.pipelines.detailer.conditioning")
    crop = importlib.import_module(f"{pkg}.pipelines.detailer.region").Crop(32, 16, 96, 80, 512, 512)

    class VAE:
        """Qwen-Image's VAE as the patch and the inpaint conditioning see it: 8x, a (B, 16, 1, h, w) latent."""

        def encode(self, pixels):
            return torch.zeros(pixels.shape[0], 16, 1, pixels.shape[1] // 8, pixels.shape[2] // 8)

        def spacial_compression_encode(self):
            return 8

    def tracked_after_an_interrupt(sample, connected):
        """(the model the record tracks once the sampling `sample()` runs is interrupted and its frames are freed by
        the garbage collector, whether the model sampled was a clone of `connected`)."""
        seen = {}

        def interrupted(model, *args, **kwargs):  # libs/sampling.ksampler's place: core's sampler loads `model`
            seen["record"], seen["below"] = mm.LoadedModel(model), model.parent is connected
            raise mm.InterruptProcessingException()

        held, core.ksampler = core.ksampler, interrupted
        try:
            sample()
        except mm.InterruptProcessingException as e:
            cycle = [e]  # the traceback and its frames in a reference cycle, as ComfyUI's executor leaves them
            cycle.append(cycle)
            del cycle
        finally:
            core.ksampler = held
        gc.collect()
        return seen["record"].model, seen["below"]

    image, mask = torch.rand(1, 96, 128, 3), torch.zeros(1, 96, 128)
    mask[:, 40:60, 50:70] = 1.0
    s = core.Settings(vae=VAE(), positive=[[torch.zeros(1, 2, 4), {}]], negative=[[torch.zeros(1, 2, 4), {}]], seed=0, steps=1,
                      cfg=1.0, sampler_name="euler", scheduler="simple", denoise=0.5, size=64, crop_size=128)
    diffsynth = types.SimpleNamespace(model=types.SimpleNamespace(additional_in_dim=4, process_input_latent_image=lambda x: x))
    patched = NODE_CLASS_MAPPINGS["QwenImageDiffsynthControlnet"]().diffsynth_controlnet(detailer_model(), diffsynth, VAE(),
                                                                                                image, 0.8)[0]
    for label, connected in (("a model without a model-patch ControlNet (the run's Differential Diffusion clone)", detailer_model()),
                             ("a model with core's DiffSynth ControlNet (the crop's own Differential Diffusion clone)", patched)):
        tracked, below = tracked_after_an_interrupt(lambda: core.run(image, mask, connected, s, 64), connected)
        check(f"Detailer, {label}: one clone below the model connected; after an interrupt ComfyUI's record of it follows it "
              "to the model connected", below and tracked is connected, f"{below} {tracked}")

    def clone_of_the_runs_clone():
        sampler = core.differential(patched)
        core.ksampler(cond.crop_model(sampler, crop, 128, 96))

    tracked, below = tracked_after_an_interrupt(clone_of_the_runs_clone, patched)
    check("Detailer, control: a clone of the run's Differential Diffusion clone loses ComfyUI's record after an interrupt",
          not below and tracked is None, f"{below} {tracked}")


class KandinskyConfig(TypedDict):
    """A Kandinsky ImageSR transformer config: the keys of the official transformer_config.json
    (models/kandinsky_imagesr/config.py OFFICIAL_CONFIG)."""

    attention_type: str
    axes_dims: list[int]
    baked_latent_size: int
    baked_visual_modulation: bool
    baked_timesteps: list[float]
    ff_dim: int
    in_visual_dim: int
    model_dim: int
    num_visual_blocks: int
    out_visual_dim: int
    patch_size: list[int]
    time_dim: int
    visual_cond: bool


KANDINSKY_TINY: KandinskyConfig = {
    "attention_type": "regular", "axes_dims": [8, 12, 12], "baked_latent_size": 8, "baked_visual_modulation": True,
    "baked_timesteps": [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18,
                        0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38],
    "ff_dim": 128, "in_visual_dim": 16, "model_dim": 64, "num_visual_blocks": 2, "out_visual_dim": 16,
    "patch_size": [1, 2, 2], "time_dim": 32, "visual_cond": False,
}
KANDINSKY_QUANTIZED = ("self_attention.to_query", "self_attention.to_key", "self_attention.to_value",
                       "self_attention.out_layer", "feed_forward.in_layer", "feed_forward.out_layer")


def kandinsky_state(config, seed):
    """A Kandinsky ImageSR transformer state dict of `config` with the official file's names and dtypes (the
    INT8 ConvRot export's header, less its int8 layers): seeded random values."""
    import math

    import torch

    generator = torch.Generator().manual_seed(seed)
    dim, ff, time_dim, rows = config["model_dim"], config["ff_dim"], config["time_dim"], len(config["baked_timesteps"])
    patch = math.prod(config["patch_size"])

    def rand(*shape, scale, dtype=torch.bfloat16, offset=0.0):
        return (torch.randn(*shape, generator=generator) * scale + offset).to(dtype)

    sd = {"visual_embeddings.in_layer.weight": rand(dim, config["in_visual_dim"] * patch, scale=0.15),
          "visual_embeddings.in_layer.bias": rand(dim, scale=0.1)}
    for i in range(config["num_visual_blocks"]):
        p = f"visual_transformer_blocks.{i}."
        for name in ("to_query", "to_key", "to_value", "out_layer"):
            sd[f"{p}self_attention.{name}.weight"] = rand(dim, dim, scale=dim ** -0.5)
            sd[f"{p}self_attention.{name}.bias"] = rand(dim, scale=0.05)
        for name in ("query_norm", "key_norm"):
            sd[f"{p}self_attention.{name}.weight"] = rand(sum(config["axes_dims"]), scale=0.1, offset=1.0)
        sd[f"{p}feed_forward.in_layer.weight"] = rand(ff, dim, scale=dim ** -0.5)
        sd[f"{p}feed_forward.out_layer.weight"] = rand(dim, ff, scale=ff ** -0.5)
        sd[f"{p}visual_modulation_table"] = rand(rows, 6 * dim, scale=0.2)
        sd[f"{p}xattn_bias_table"] = rand(rows, dim, scale=0.1, dtype=torch.float32)
    sd["out_layer.modulation.out_layer.weight"] = rand(2 * dim, time_dim, scale=time_dim ** -0.5, dtype=torch.float32)
    sd["out_layer.modulation.out_layer.bias"] = rand(2 * dim, scale=0.1, dtype=torch.float32)
    sd["out_layer.out_layer.weight"] = rand(config["out_visual_dim"] * patch, dim, scale=dim ** -0.5)
    sd["out_layer.out_layer.bias"] = rand(config["out_visual_dim"] * patch, scale=0.05)
    sd["time_embed_table"] = rand(rows, time_dim, scale=1.0, dtype=torch.float32)
    return sd


def kandinsky_official(sd, config, latent, index, dtype):
    """KandinskyImageSRBakedTransformer3DModel.forward (kandinskylab/kandinsky-image-sr baked_transformer.py, baked
    modulation) and the diffusers Kandinsky 5 layers it uses, written out in plain torch from the file's tensors as
    they run under bfloat16 CUDA autocast: linear and SDPA on `dtype` copies of their arguments (bfloat16 in use),
    layer_norm and the rest as the code writes them, the residual stream in `dtype`. latent (B, C, H, W) float32 ->
    the velocity (B, C, H, W) float32, as the official pipeline reads it (prediction.squeeze(1).permute(0, 3, 1, 2))."""
    import math

    import torch
    import torch.nn.functional as F

    def linear(x, name):
        bias = sd.get(f"{name}.bias")
        return F.linear(x.to(dtype), sd[f"{name}.weight"].to(dtype), None if bias is None else bias.to(dtype))

    dim, heads = config["model_dim"], config["model_dim"] // sum(config["axes_dims"])
    pt, ph, pw = config["patch_size"]
    hidden = latent.permute(0, 2, 3, 1).unsqueeze(1).to(dtype)  # (B, 1, H, W, C)
    b, t, h, w, c = hidden.shape
    hidden = hidden.view(b, t // pt, pt, h // ph, ph, w // pw, pw, c).permute(0, 1, 3, 5, 2, 4, 6, 7).flatten(4, 7)
    visual = linear(hidden, "visual_embeddings.in_layer")  # Kandinsky5VisualEmbeddings
    shape = visual.shape[:-1]
    # Kandinsky5RoPE3D: args_i = outer(arange(max_pos), get_freqs(axes_dim // 2)), indexed by position / scale 1
    args = []
    for axis, count in zip(config["axes_dims"], shape[1:]):
        freqs = torch.exp(-math.log(10000.0) * torch.arange(start=0, end=axis // 2, dtype=torch.float32) / (axis // 2))
        args.append(torch.outer(torch.arange(128, dtype=torch.float32), freqs)[torch.arange(count)])
    _, duration, height, width = shape
    rope_args = torch.cat([args[0].view(1, duration, 1, 1, -1).repeat(b, 1, height, width, 1),
                           args[1].view(1, 1, height, 1, -1).repeat(b, duration, 1, width, 1),
                           args[2].view(1, 1, 1, width, -1).repeat(b, duration, height, 1, 1)], dim=-1)
    rope = torch.stack([torch.cos(rope_args), -torch.sin(rope_args), torch.sin(rope_args), torch.cos(rope_args)], dim=-1)
    rope = rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4).flatten(1, 3)  # fractal_flatten, no block mask
    visual = visual.flatten(1, 3)

    def rotary(x):  # Kandinsky5AttnProcessor.apply_rotary: its .to(torch.bfloat16) is the stream's dtype in use
        x_ = x.reshape(*x.shape[:-1], -1, 1, 2).to(torch.float32)
        return (rope * x_).sum(dim=-1).reshape(*x.shape).to(dtype).type_as(x)

    def modulate(x, shift, scale):
        return (F.layer_norm(x.float(), (dim,), eps=1e-5) * (scale.float() + 1.0) + shift.float()).type_as(x)

    for i in range(config["num_visual_blocks"]):
        p = f"visual_transformer_blocks.{i}."
        modulation = sd[f"{p}visual_modulation_table"].index_select(0, torch.tensor([index])).unsqueeze(1)
        attention_params, ff_params = modulation.chunk(2, dim=-1)
        shift, scale, gate = torch.chunk(attention_params, 3, dim=-1)
        out = modulate(visual, shift, scale)
        q, k, v = (linear(out, f"{p}self_attention.{n}") for n in ("to_query", "to_key", "to_value"))
        q, k, v = (x.reshape(*x.shape[:-1], heads, -1) for x in (q, k, v))
        q = F.rms_norm(q.float(), (q.shape[-1],), sd[f"{p}self_attention.query_norm.weight"].float()).type_as(q)
        k = F.rms_norm(k.float(), (k.shape[-1],), sd[f"{p}self_attention.key_norm.weight"].float()).type_as(k)
        q, k = rotary(q), rotary(k)
        out = F.scaled_dot_product_attention(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3))
        out = linear(out.permute(0, 2, 1, 3).flatten(-2, -1), f"{p}self_attention.out_layer")
        visual = (visual.float() + gate.float() * out.float()).type_as(visual)
        bias = sd[f"{p}xattn_bias_table"].index_select(0, torch.tensor([index])).unsqueeze(1)
        visual = (visual.float() + bias).type_as(visual)
        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = modulate(visual, shift, scale)
        out = linear(F.gelu(linear(out, f"{p}feed_forward.in_layer")), f"{p}feed_forward.out_layer")
        visual = (visual.float() + gate.float() * out.float()).type_as(visual)
    visual = visual.reshape(*shape, -1)  # fractal_unflatten
    time_embed = sd["time_embed_table"].index_select(0, torch.tensor([index]))
    shift, scale = torch.chunk(linear(F.silu(time_embed), "out_layer.modulation.out_layer").unsqueeze(1), 2, dim=-1)
    visual = (F.layer_norm(visual.float(), (dim,), eps=1e-5) * (scale.float()[:, None, None] + 1.0)
              + shift.float()[:, None, None]).type_as(visual)
    x = linear(visual, "out_layer.out_layer")
    x = x.view(*x.shape[:4], -1, pt, ph, pw).permute(0, 1, 5, 2, 6, 3, 7, 4).flatten(1, 2).flatten(2, 3).flatten(3, 4)
    return x.squeeze(1).permute(0, 3, 1, 2).float()


def kandinsky_imagesr():
    """Kandinsky Image Upscale's transformer on ComfyUI core and ComfyUI's device, tiny seeded configs (2 blocks of 64,
    heads of 32, 8x8 latents) saved as safetensors the way the official files are (names, dtypes, the config in the
    header); the official forward written out runs on the CPU:

    - a bfloat16 file loads through the pack's loader on the operations core picks for it (disable_weight_init: bfloat16
      weights computing in bfloat16), in one CoreModelPatcher kept for the same path; ComfyUI's load_models_gpu loads
      it; its velocity matches the official forward written out (kandinsky_official, bfloat16) within bfloat16 rounding,
      and the same weights in float32 (core's manual_cast, on the CPU) match the official forward in float32 within
      1e-5;
    - an INT8 ConvRot file (its block linears quantized by comfy-kitchen with ConvRot, group 16, marked with comfy_quant
      as the official export) loads on core's mixed-precision ops: every block linear a core QuantizedTensor with
      ConvRot and its group, the rest bfloat16; its velocity matches the official forward on the dequantized weights
      (within 5 %: where the device runs int8 matmuls the activations are quantized too);
    - a file without the config in its header loads with the official config (here the tiny one stands in for it), and
      one whose weights do not fit is refused naming the file;
    - an attention override in transformer_options (what attention "sage" sets) gets every attention call, in core's
      (B, heads, tokens, head_dim) layout, and its output is used;
    - unload drops both slots, counting the transformer's bytes."""
    import importlib
    import json
    import types

    import comfy.model_management as mm
    import comfy.ops
    import torch
    from comfy.quant_ops import QuantizedTensor
    from comfy_kitchen.tensor import TensorWiseINT8Layout
    from safetensors.torch import save_file

    pkg = NODE_CLASS_MAPPINGS["BC_KandinskyImageUpscale"].__module__.rsplit(".", 2)[0]
    loader, config_module, net = (importlib.import_module(f"{pkg}.models.kandinsky_imagesr.{name}")
                                  for name in ("loader", "config", "net"))
    root = tempfile.mkdtemp(prefix="bcnodes_kandinsky_")
    config = KANDINSKY_TINY
    header = {config_module.CONFIG_KEY: json.dumps(config)}
    sd = kandinsky_state(config, seed=7)
    path = os.path.join(root, "tiny_bf16.safetensors")
    save_file(sd, path, metadata=header)
    latent = torch.randn(1, 16, 8, 8, generator=torch.Generator().manual_seed(8))
    index = config_module.timestep_index(config["baked_timesteps"], 0.244)

    def velocity(model, dtype, device, options=None):
        x = latent.unsqueeze(2).to(device=device, dtype=dtype)
        return model(x, index, transformer_options=options).squeeze(2).float().cpu()

    def close(ours, reference, tolerance):
        error = float((ours - reference).abs().max() / reference.abs().max())
        return error <= tolerance, f"{error:.3g}"

    patcher = loader.dit(path)
    model = patcher.model
    kept = loader.dit(path) is patcher
    mm.load_models_gpu([patcher])
    managed = any(lm.model is patcher for lm in mm.current_loaded_models)
    linear = model.visual_transformer_blocks[0].self_attention.to_query
    check("KandinskyImageSR bf16 file: the operations core picks (disable_weight_init, bfloat16), one patcher kept for "
          "the path, in ComfyUI's loaded models",
          type(linear) is comfy.ops.disable_weight_init.Linear and linear.weight.dtype == torch.bfloat16 and kept
          and managed, f"{type(linear)} {linear.weight.dtype} {kept} {managed}")
    ours, reference = velocity(model, torch.bfloat16, patcher.load_device), kandinsky_official(sd, config, latent, index, torch.bfloat16)
    ok, error = close(ours, reference, 0.02)
    check("KandinskyImageSR bf16: the velocity matches the official forward in bfloat16", ok, error)

    full = net.KandinskyImageSR(config, comfy.ops.manual_cast, dtype=torch.float32).eval().requires_grad_(False)
    full.load_state_dict(sd)
    ok, error = close(velocity(full, torch.float32, "cpu"), kandinsky_official(sd, config, latent, index, torch.float32), 1e-5)
    check("KandinskyImageSR float32: the velocity matches the official forward in float32", ok, error)

    calls = []

    def override(func, q, k, v, heads, **kwargs):
        calls.append((tuple(q.shape), heads, kwargs.get("skip_reshape")))
        return func(q, k, v, heads, **kwargs)

    routed = velocity(model, torch.bfloat16, patcher.load_device, {"optimized_attention_override": override})
    tokens, head_dim = 16, sum(config["axes_dims"])
    check("KandinskyImageSR: an attention override gets every attention call in core's (B, heads, tokens, head_dim) "
          "layout, its output used", calls == [((1, 2, tokens, head_dim), 2, True)] * 2 and torch.equal(routed, ours),
          f"{calls}")

    marker = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}).encode()),
                          dtype=torch.uint8)
    quantized, dequantized = dict(sd), dict(sd)
    for i in range(config["num_visual_blocks"]):
        for name in KANDINSKY_QUANTIZED:
            key = f"visual_transformer_blocks.{i}.{name}"
            qdata, params = TensorWiseINT8Layout.quantize(sd[f"{key}.weight"], is_weight=True, per_channel=True,
                                                          convrot=True, convrot_groupsize=16)
            quantized.update({f"{key}.weight": qdata, f"{key}.weight_scale": params.scale.reshape(-1, 1).float(),
                              f"{key}.comfy_quant": marker.clone()})
            dequantized[f"{key}.weight"] = TensorWiseINT8Layout.dequantize(qdata, params)
    int8_path = os.path.join(root, "tiny_int8_convrot.safetensors")
    save_file(quantized, int8_path, metadata=header)
    patcher = loader.dit(int8_path)
    mm.load_models_gpu([patcher])
    blocks = patcher.model.visual_transformer_blocks
    weights = [blocks[i].get_submodule(name).weight for i in range(len(blocks)) for name in KANDINSKY_QUANTIZED]
    plain = patcher.model.visual_embeddings.in_layer.weight
    check("KandinskyImageSR INT8 ConvRot file: every block linear a core QuantizedTensor with ConvRot, group 16; the "
          "rest bfloat16",
          all(isinstance(w, QuantizedTensor) and w._params.convrot and w._params.convrot_groupsize == 16 for w in weights)
          and len(weights) == 12 and not isinstance(plain, QuantizedTensor) and plain.dtype == torch.bfloat16,
          f"{[type(w).__name__ for w in weights]} {plain.dtype}")
    ok, error = close(velocity(patcher.model, torch.bfloat16, patcher.load_device),
                      kandinsky_official(dequantized, config, latent, index, torch.bfloat16), 0.05)
    check("KandinskyImageSR INT8 ConvRot: the velocity matches the official forward on the dequantized weights", ok, error)

    bare = os.path.join(root, "tiny_no_header.safetensors")
    save_file(sd, bare)
    wrong = os.path.join(root, "tiny_wrong.safetensors")
    save_file(kandinsky_state({**config, "ff_dim": 96}, seed=7), wrong)
    held = dict(config_module.OFFICIAL_CONFIG)
    config_module.OFFICIAL_CONFIG.clear()
    config_module.OFFICIAL_CONFIG.update(config)
    try:
        bare_patcher = loader.dit(bare)
        mm.load_models_gpu([bare_patcher])
        same_velocity = torch.equal(velocity(bare_patcher.model, torch.bfloat16, bare_patcher.load_device), ours)
        try:
            loader.dit(wrong)
            refused = ""
        except ValueError as e:
            refused = str(e)
    finally:
        config_module.OFFICIAL_CONFIG.clear()
        config_module.OFFICIAL_CONFIG.update(held)
    check("KandinskyImageSR: a file without the config header loads with the official config (the same velocity)",
          same_velocity)
    check("KandinskyImageSR: a file whose weights do not fit is refused naming it",
          refused.startswith("tiny_wrong.safetensors is not a Kandinsky ImageSR 2.0 transformer"), refused)

    patcher = loader.dit(path)
    expected = loader.module_bytes(patcher.model)
    loader._Loaded.vae_path, loader._Loaded.vae = "/vae/flux.safetensors", types.SimpleNamespace(
        first_stage_model=torch.nn.Linear(4, 4, bias=False))
    freed = loader.unload()
    check("KandinskyImageSR: unload drops the transformer and the VAE, counting their bytes",
          freed == {"tiny_bf16.safetensors": expected, "flux.safetensors": 64} and loader._Loaded.dit is None
          and loader._Loaded.vae is None and loader.unload() == {}, f"{freed}")


def lm_core():
    """The LM runtime against core's own Qwen code, no weights:

    - tokenization: for ordinary text (no `embedding:`, no `\\(`, no combining marks) the token structure
      models/common/lm/core_backend.tokenize builds equals what core's Qwen3.5 (qwen35_9b) and Qwen3-VL
      (qwen3vl_8b) tokenizers return from tokenize_with_weights, for prompts of every template, thinking
      on and off, with a prefill and 0 / 1 / 3 images: the same ids, weights 1.0, and image entries
      holding the very frames in order. With combining marks ours gives the official Qwen3.5 ids (literals
      from the official tokenizer.json) where core's differ; Qwen3-VL's tokenizer is used as it is. On
      `\\(` and `embedding:` core changes the ids; ours keeps the HF tokenizer's own. A stray
      <|image_pad|> in the text, which core leaves as an id with no image, is refused;
    - LoRA (libs/lm_lora): core's CLIP models built on the meta device give the real key maps. Every PEFT
      key form (ForCausalLM and ForConditionalGeneration module names, `.default` factors, embed_tokens,
      lm_head, the vision tower) lands on its weight; weight_shapes covers every weight the key map
      addresses; an adapter of Qwen3.5-9B's structure (200 modules) passes check_base on qwen35_9b and is
      refused on qwen35_4b and qwen35_27b (every name there, no shape fits) and on qwen3vl_8b (72 modules
      missing, where core alone would apply 120 of the 200); on qwen35_4b, whose core build ties lm_head to
      embed_tokens (no lm_head weight), a LoRA on embed_tokens or lm_head is refused for the tie; core's
      load_lora reads every tensor of the plan, alpha included;
    - the cuDNN attention fallback's footing in core: its SDPA wrapper reads SDPA_BACKEND_PRIORITY at call
      time, and the executor's cleanup it calls exists."""
    import importlib
    import types

    import comfy.lora
    import comfy.lora_convert
    import comfy.text_encoders.qwen35 as qwen35
    import comfy.text_encoders.qwen3vl as qwen3vl
    import torch

    pkg = NODE_CLASS_MAPPINGS["BC_ImageResize"].__module__.rsplit(".", 2)[0]

    def pack(name):
        return importlib.import_module(f"{pkg}.{name}")

    core_backend, chat, lm_lora = pack("models.common.lm.core_backend"), pack("models.qwen_lm.chat"), pack("libs.lm_lora")
    family = pack("models.qwen_lm").FAMILY
    catalog = pack("models.common.lm.catalog").load_catalog(family.catalog_path, [], family.templates,
                                                           default_backend=family.default_backend)
    PromptParts = pack("models.common.lm.family").PromptParts
    tokenizers = {"qwen35_9b": qwen35.tokenizer(model_type="qwen35_9b")(embedding_directory=None),
                  "qwen3vl_8b": qwen3vl.tokenizer(model_type="qwen3vl_8b")(embedding_directory=None)}

    def ours(tok, prompt, images):
        return core_backend.tokenize(types.SimpleNamespace(tokenizer=tok), prompt, images)

    def entry_equal(x, y):
        if isinstance(x, dict):
            return (isinstance(y, dict) and x.keys() == y.keys() == {"type", "data", "original_type"}
                    and x["type"] == y["type"] == "image" and x["original_type"] == y["original_type"]
                    and x["data"].data_ptr() == y["data"].data_ptr() and x["data"].shape == y["data"].shape)
        return type(x) is type(y) and x == y

    def same(a, b):
        """Equal token structures: one key, the same rows of (id or image entry, weight)."""
        return a.keys() == b.keys() and all(
            len(a[k]) == len(b[k]) and all(len(r) == len(s) and all(entry_equal(x[0], y[0]) and x[1:] == y[1:] for x, y in zip(r, s))
                                           for r, s in zip(a[k], b[k])) for k in a)

    texts = ["Describe this.", "  Two spaces, a tab\tand\nnew\n\nlines.  \n", 'JSON: {"a": [1, 2.5e-3], "b": null}',
             "def f(x):\n    return x ** 2  # code \\d+ C:\\path", "Unicode: çğıöşü İ 日本語 中文 العربية 👩‍👩‍👧 é",
             "(weight:1.2) [brackets] <angle> 100% & 'q'"]
    total = equal = 0
    for model_name, tok_name in (("Qwen3.5-9B", "qwen35_9b"), ("Qwen3.8-27B", "qwen35_9b"), ("Qwen3-VL-8B Instruct", "qwen3vl_8b")):
        model, tok = catalog[model_name], tokenizers[tok_name]
        for system in ("", "You are a helpful assistant.", texts[1]):
            for user in texts:
                for prefill in ("", '{"name": "', "  Sure,\n"):
                    for n in (0, 1, 3):
                        for thinking in ((False, True) if model.thinking else (False,)):
                            if thinking and prefill:
                                continue
                            prompt = chat.build_prompt(model, PromptParts(system=system, user=user, assistant=prefill, n_images=n, thinking=thinking))
                            images = torch.rand((n, 4, 5, 3)) if n else None
                            frames = [] if images is None else [images[i:i + 1] for i in range(n)]
                            total += 1
                            equal += same(ours(tok, prompt, images), tok.tokenize_with_weights(prompt, False, images=frames))
    check(f"LM: the token structure of {total} ordinary prompts (no combining marks) equals core's tokenize_with_weights "
          "(Qwen3.5 / 3.8 on qwen35_9b's tokenizer, Qwen3-VL on qwen3vl_8b's; 0 / 1 / 3 images)", equal == total,
          f"{equal} of {total}")

    # Core's Qwen3.5 tokenizer splits words with Qwen2's regex (no \p{M}); ours with the official one, so a word with
    # combining marks gets the official ids. The ids below come from the official tokenizer.json of Qwen/Qwen3.5-9B
    # (Qwen/Qwen3.8-27B's gives the same).
    official = {
        "नमस्ते दुनिया, यह एक परीक्षण है।": [58069, 84237, 150104, 153348, 184642, 235886, 11, 175089, 171549, 155171, 42201,
                                       242749, 170046, 154845],
        "สวัสดีครับ ภาษาไทย": [34469, 168607, 153295, 212495, 149826],
        "مَرْحَبًا بِالْعَالَم": [9873, 164865, 28850, 150765, 150021, 222153, 187581, 155815, 152397],
        "আমি বাংলায় গান গাই": [168955, 148653, 59283, 166781, 148787, 152485, 149321, 152485, 172980],
        "<|im_start|>user\nவணக்கம் உலகம்<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n":
            [248045, 846, 198, 149608, 150229, 152246, 150075, 160321, 149255, 148574, 150075, 248046, 198, 248045, 74455,
             198, 248068, 271, 248069, 271],
        "Describe a cat on a sofa. It's 12:30, isn't it?": [72240, 264, 7993, 383, 264, 30051, 13, 1049, 579, 220, 16, 17,
                                                            25, 18, 15, 11, 4290, 914, 424, 30],
        "Şu görseli ayrıntılı anlat, lütfen. İĞÜŞÖÇ ığüşöç": [168981, 84, 29200, 5259, 11942, 215583, 398, 50420, 204408, 11,
                                                         324, 2314, 8665, 268, 13, 37146, 169384, 50724, 168981, 61222,
                                                         44382, 220, 89393, 153675, 2862, 3031],
    }
    tok = tokenizers["qwen35_9b"]
    got = {text: [t for t, _ in ours(tok, text, None)[tok.clip_name][0]] for text in official}
    check("LM: Qwen3.5 / 3.8: ours gives the official tokenizer.json ids (Hindi, Thai, Arabic, Bengali, a Tamil chat "
          "prompt, English, Turkish)", got == official, f"{[t for t in official if got[t] != official[t]]}")
    marked = list(official)[:5]
    differ, vl_equal = 0, 0
    for text in marked:
        for model_name, tok_name in (("Qwen3.5-9B", "qwen35_9b"), ("Qwen3-VL-8B Instruct", "qwen3vl_8b")):
            prompt = chat.build_prompt(catalog[model_name], PromptParts(system="", user=text, assistant="", n_images=0, thinking=False))
            tok = tokenizers[tok_name]
            same_as_core = same(ours(tok, prompt, None), tok.tokenize_with_weights(prompt, False))
            differ += tok_name == "qwen35_9b" and not same_as_core
            vl_equal += tok_name == "qwen3vl_8b" and same_as_core
    check("LM: with combining marks core's Qwen3.5 tokenize departs from the official ids; Qwen3-VL's (no "
          "pretokenize_regex, Qwen2's split is official there) is used as it is", differ == vl_equal == len(marked),
          f"{differ} {vl_equal} of {len(marked)}")

    model = catalog["Qwen3.5-9B"]
    for label, user in (("\\( \\)", "Keep \\(x\\) as written."), ("embedding:", "Use embedding:foo here.")):
        kept = changed = True
        for tok_name, tok in tokenizers.items():
            prompt = chat.build_prompt(model, PromptParts(system="", user=user, assistant="", n_images=0, thinking=False))
            canonical = getattr(tok, tok.clip).tokenizer(prompt)["input_ids"]
            kept &= [t for t, _ in ours(tok, prompt, None)[tok.clip_name][0]] == canonical
            changed &= [t for t, _ in tok.tokenize_with_weights(prompt, False)[tok.clip_name][0]] != canonical
        check(f"LM: on {label} core's tokenize changes the ids; ours keeps the HF tokenizer's", kept and changed, f"{kept} {changed}")
    tok = tokenizers["qwen35_9b"]
    # build_prompt refuses a typed pad (chat._check); one is written in here to test the backend's own guard
    prompt = chat.build_prompt(model, PromptParts(system="", user="see", assistant="", n_images=1, thinking=False)).replace(
        "see<|im_end|>", "see <|image_pad|><|im_end|>")
    image = torch.rand((1, 4, 5, 3))
    stray = sum(1 for t, _ in tok.tokenize_with_weights(prompt, False, images=[image])[tok.clip_name][0] if t == 248056)
    try:
        ours(tok, prompt, image)
        refused = ""
    except ValueError as e:
        refused = str(e)
    check("LM: a stray <|image_pad|> in a prompt is refused by the backend too (core leaves it as an id with no image)",
          stray == 1 and "2 <|image_pad|> token(s) for 1 image(s)" in refused, f"{stray} {refused!r}")

    built = {}
    for name, te in (("qwen35_9b", qwen35.te(model_type="qwen35_9b", mtp=True)), ("qwen35_4b", qwen35.te(model_type="qwen35_4b", mtp=True)),
                     ("qwen35_27b", qwen35.te(model_type="qwen35_27b", mtp=True)), ("qwen3vl_8b", qwen3vl.te(model_type="qwen3vl_8b"))):
        with torch.device("meta"):
            clip_model = te(device="meta", dtype=torch.bfloat16)
        built[name] = (comfy.lora.model_lora_keys_clip(clip_model, {}), core_backend.weight_shapes(clip_model), clip_model)
    check("LM: weight_shapes holds every weight core's key map addresses, with the state dict's shapes",
          all(set(km.values()) <= ws.keys() and all(ws[k] == tuple(v.shape) for k, v in m.state_dict().items() if k.endswith(".weight"))
              for km, ws, m in built.values()))

    def source(tensors):
        return lm_lora.LoraSource("synthetic", tensors, {}, {"r": 2, "lora_alpha": 4, "peft_type": "LORA"}, "adapter_config.json")

    def pair(name, out_in, a="lora_A.weight", b="lora_B.weight"):
        out, inn = out_in
        return {f"{name}.{a}": torch.zeros(2, inn), f"{name}.{b}": torch.zeros(out, 2)}

    # PEFT module name -> the state-dict key it must patch, per model
    forms = {
        "qwen35_9b": {"base_model.model.model.layers.0.linear_attn.in_proj_qkv": "model.layers.0.linear_attn.in_proj_qkv",
                      "base_model.model.model.language_model.layers.3.self_attn.q_proj": "model.layers.3.self_attn.q_proj",
                      "base_model.model.model.language_model.layers.5.mlp.down_proj": "model.layers.5.mlp.down_proj",
                      "base_model.model.lm_head": "model.lm_head",
                      "base_model.model.model.visual.blocks.0.attn.qkv": "visual.blocks.0.attn.qkv",
                      "base_model.model.model.visual.merger.linear_fc1": "visual.merger.linear_fc1"},
        "qwen3vl_8b": {"base_model.model.model.layers.0.self_attn.k_proj": "model.layers.0.self_attn.k_proj",
                       "base_model.model.model.language_model.layers.35.mlp.up_proj": "model.layers.35.mlp.up_proj",
                       "base_model.model.lm_head": "model.lm_head",
                       "base_model.model.model.visual.blocks.26.mlp.linear_fc2": "visual.blocks.26.mlp.linear_fc2",
                       "base_model.model.model.visual.deepstack_merger_list.0.linear_fc1": "visual.deepstack_merger_list.0.linear_fc1"},
    }
    for name, names in forms.items():
        km, ws, _ = built[name]
        target = {peft: f"{name}.transformer.{module}.weight" for peft, module in names.items()}
        tensors = {}
        for i, (peft, key) in enumerate(target.items()):
            a, b = ("lora_A.default.weight", "lora_B.default.weight") if i % 2 else ("lora_A.weight", "lora_B.weight")
            tensors.update(pair(peft, ws[key], a, b))
        for embed in ("base_model.model.model.embed_tokens", "base_model.model.model.language_model.embed_tokens"):
            vocab, hidden = ws[f"{name}.transformer.model.embed_tokens.weight"]
            plan = lm_lora.plan_lora(source({**tensors, f"{embed}.lora_embedding_A": torch.zeros(2, vocab),
                                             f"{embed}.lora_embedding_B": torch.zeros(hidden, 2)}))
            try:
                lm_lora.check_base(plan, km, ws)
                landed = {km.get(m) for m in plan.modules}
            except lm_lora.LoraError as e:
                landed = str(e)
            check(f"LM: {name}: the PEFT key forms ({embed.split('.')[-2]}.embed_tokens among them) land on their weights and pass check_base",
                  landed == set(target.values()) | {f"{name}.transformer.model.embed_tokens.weight"}, f"{landed}")

    # qwen35_4b has no lm_head weight: core's logits (and MTP head) use embed_tokens.weight, so a LoRA on either
    # would patch both; told from the weight shapes
    km4, ws4, _ = built["qwen35_4b"]
    vocab, hidden = ws4["qwen35_4b.transformer.model.embed_tokens.weight"]
    layer = pair("base_model.model.model.language_model.layers.3.self_attn.q_proj", ws4["qwen35_4b.transformer.model.layers.3.self_attn.q_proj.weight"])
    verdicts = {}
    for label, extra in (("none", {}), ("embed_tokens", {"base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(2, vocab),
                                                         "base_model.model.model.embed_tokens.lora_embedding_B": torch.zeros(hidden, 2)}),
                         ("language_model.embed_tokens", {"base_model.model.model.language_model.embed_tokens.lora_embedding_A": torch.zeros(2, vocab),
                                                          "base_model.model.model.language_model.embed_tokens.lora_embedding_B": torch.zeros(hidden, 2)}),
                         ("lm_head", pair("base_model.model.lm_head", (vocab, hidden)))):
        try:
            lm_lora.check_base(lm_lora.plan_lora(source({**layer, **extra})), km4, ws4)
            verdicts[label] = "pass"
        except lm_lora.LoraError as e:
            verdicts[label] = str(e)
    check("LM: qwen35_4b (tied head): a LoRA on embed_tokens or lm_head is refused for the tie, one without them passes",
          verdicts["none"] == "pass" and all(verdicts[k].startswith("this model ties lm_head to embed_tokens") and "another base" not in verdicts[k]
                                             for k in ("embed_tokens", "language_model.embed_tokens", "lm_head")), f"{verdicts}")

    # Qwen3.5-9B's adapter structure: 24 linear-attention layers x 3, 8 full-attention layers x 4, 32 MLPs x 3
    km9, ws9, _ = built["qwen35_9b"]
    modules = [f"layers.{i}.{kind}.{p}" for i in range(32)
               for kind, projections in ((("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")) if i % 4 == 3 else
                                          ("linear_attn", ("in_proj_qkv", "in_proj_z", "out_proj"))), ("mlp", ("gate_proj", "up_proj", "down_proj")))
               for p in projections]
    tensors = {}
    for module in modules:
        tensors.update(pair(f"base_model.model.model.language_model.{module}", ws9[f"qwen35_9b.transformer.model.{module}.weight"]))
    plan = lm_lora.plan_lora(source(tensors))
    verdicts, counts = {}, {}
    for name, (km, ws, _) in built.items():
        try:
            lm_lora.check_base(plan, km, ws)
            verdicts[name] = "pass"
        except lm_lora.LoraError as e:
            verdicts[name] = str(e)
        named = [m for m in plan.modules if m in km]
        delta = {m: (plan.tensors[f"{m}.lora_B.weight"].shape[0], plan.tensors[f"{m}.lora_A.weight"].shape[1]) for m in named}
        counts[name] = (len(named), sum(1 for m in named if ws[km[m]] == delta[m]))  # (names core finds, shapes that fit)
    check("LM: a Qwen3.5-9B adapter (200 modules) passes check_base on qwen35_9b only; on qwen3vl_8b core alone would apply 120",
          len(plan.modules) == 200 and verdicts["qwen35_9b"] == "pass"
          and counts == {"qwen35_9b": (200, 200), "qwen35_4b": (200, 0), "qwen35_27b": (200, 0), "qwen3vl_8b": (128, 120)}
          and all("200 of 200" in verdicts[n] for n in ("qwen35_4b", "qwen35_27b")) and "72 of 200" in verdicts["qwen3vl_8b"],
          f"{len(plan.modules)} {counts} {verdicts}")
    lines = Lines()
    logging.getLogger().addHandler(lines)
    try:
        patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(dict(plan.tensors)), km9)
    finally:
        logging.getLogger().removeHandler(lines)
    check("LM: core's load_lora reads every tensor of the plan (alpha 4 for rank 2: scale 2)",
          len(patches) == 200 and not any("not loaded" in line for line in lines.lines)
          and all(p.weights[2] == 4.0 for p in patches.values()), f"{len(patches)} {lines.lines[:3]}")

    # The cuDNN attention fallback (core_backend.generate_ids) relies on core's SDPA wrapper reading the module global
    # at every call, and calls the executor's own after-node cleanup between the attempts.
    import inspect

    import comfy.memory_management
    import comfy.model_management
    import comfy.model_prefetch
    import comfy.ops
    check("LM: core's SDPA wrapper reads comfy.ops.SDPA_BACKEND_PRIORITY at call time; the cleanup the cuDNN fallback "
          "calls exists",
          "with sdpa_kernel(SDPA_BACKEND_PRIORITY, set_priority=True)" in inspect.getsource(comfy.ops)
          and callable(getattr(comfy.model_prefetch, "cleanup_prefetch_queues", None))
          and callable(getattr(comfy.model_management, "reset_cast_buffers", None))
          and isinstance(getattr(comfy.memory_management, "aimdo_enabled", None), bool))


async def lm_nodes():
    """Qwen LM and LM Config inside ComfyUI, the "core" LM backend replaced by a recording stand-in (no
    weights): GET /bcnodes/lm/catalog is on the server and answers per family; the Qwen-LM folder is
    registered with the .safetensors filter; a prompt LM Config -> Qwen LM -> Preview Any validates and runs,
    the backend gets the official Qwen3.5 rendering, the config's edited fields over the model's defaults and
    a seed of 2**64 - 1, and the same prompt queued again comes from the cache (seed fixed: the backend is not
    called again); thinking on a model without it fails the run with the template's message; an LM Config field
    fed by a link (a PrimitiveFloat) is applied with edited empty, the node reading the link from its hidden
    PROMPT."""
    import importlib

    import folder_paths
    import server as comfy_server

    pkg = NODE_CLASS_MAPPINGS["BC_QwenLM"].__module__.rsplit(".", 2)[0]
    registry = importlib.import_module(f"{pkg}.models.common.registry")
    handler = next((r.handler for r in comfy_server.PromptServer.instance.routes
                    if r.method == "GET" and r.path == "/bcnodes/lm/catalog"), None)
    body = json.loads((await handler(None)).body) if handler else {}
    family = body.get("families", {}).get("qwen_lm", {})
    check("LM: GET /bcnodes/lm/catalog answers per family (name, node, error, models with thinking / mtp / "
          "precisions / defaults, loras) and names the config and loader nodes",
          body.get("config_node") == "BC_LMConfig" and body.get("loader_node") == "BC_LMLoader"
          and family.get("name") == "Qwen LM" and family.get("node") == "BC_QwenLM" and family.get("error") is None
          and family.get("models", {}).get("Qwen3.8-27B", {}).get("precisions") == ["BF16", "INT8 ConvRot", "W4A8"]
          and list(family["models"]["Qwen3-VL-8B Instruct"]["defaults"]) == ["thinking_off"]
          and family.get("loras", [None])[0] == "None", f"{str(body)[:300]}")
    paths, exts = folder_paths.folder_names_and_paths.get("Qwen-LM", ([], set()))
    check("LM: the Qwen-LM folder is registered (models/Qwen-LM) with the .safetensors filter",
          os.path.join(folder_paths.models_dir, "Qwen-LM") in paths and exts == {".safetensors"}, f"{paths} {exts}")

    qwen = tempfile.mkdtemp(prefix="bcnodes_qwen_lm_")
    open(os.path.join(qwen, "Qwen3.5-9B_int8_convrot.safetensors"), "wb").close()
    folder_paths.add_model_folder_path("Qwen-LM", qwen, is_default=True)
    calls = []

    class StandIn:
        name = "core"

        def load(self, path, lora):
            calls.append(("load", path, lora))
            return "handle"

        def generate(self, handle, prompt, images, params):
            calls.append(("generate", prompt, params))
            return " A red cube.\n"

        def unload(self):
            return {}

    real = registry.get(registry.LM_BACKEND, "core")
    registry._FAMILIES[registry.LM_BACKEND]["core"] = StandIn()
    try:
        def lm_prompt(model, thinking):
            return {
                "1": N("BC_LMConfig", do_sample=True, temperature=0.3, top_k=20, top_p=0.8, min_p=0.0, repetition_penalty=1.0,
                       presence_penalty=1.5, mtp="off", edited="temperature, mtp"),
                "2": N("BC_QwenLM", model=model, precision="INT8 ConvRot", lora="None", lora_strength=1.0, thinking=thinking,
                       max_new_tokens=32768, seed=2 ** 64 - 1, keep_model_loaded=True, system="You are a helpful assistant.",
                       user="Describe this.", assistant="", config=["1", 0]),
                "3": N("PreviewAny", source=["2", 0]),
                "4": N("PreviewAny", source=["2", 1]),
            }
        out, executed = await run_twice(lm_prompt("Qwen3.5-9B", False), "lm")
        generated = [c for c in calls if c[0] == "generate"]
        params = generated[0][2] if generated else None
        check("LM: LM Config -> Qwen LM validates and runs; text and thinking reach the outputs",
              out is not None and out["3"]["text"] == ["A red cube."] and out["4"]["text"] == [""], f"{out}")
        check("LM: the backend gets the official Qwen3.5 rendering and the file from the Qwen-LM folder",
              calls and calls[0][1] == os.path.join(qwen, "Qwen3.5-9B_int8_convrot.safetensors") and calls[0][2] is None
              and generated and generated[0][1] == "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
              "Describe this.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", f"{calls}")
        check("LM: the config's edited fields over the model's defaults, seed 2**64 - 1",
              params is not None and (params.temperature, params.mtp, params.top_p, params.presence_penalty, params.seed,
                                      params.max_new_tokens) == (0.3, "off", 0.8, 1.5, 2 ** 64 - 1, 32768), f"{params}")
        check("LM: the same prompt queued again comes from the cache (the backend is not called again)",
              executed == [] and len(generated) == 1, f"{executed} {len(generated)}")
        out, valid = await run(lm_prompt("Qwen3-VL-8B Instruct", True), "lm-thinking")
        check("LM: thinking on a model without it fails the run", out is None and valid[0] and len(generated) == 1, f"{valid[1]}")
        linked = lm_prompt("Qwen3.5-9B", False)
        linked["5"] = N("PrimitiveFloat", value=0.42)
        linked["1"]["inputs"].update(temperature=["5", 0], edited="")  # a field fed by a link, edited empty
        out, valid = await run(linked, "lm-linked")
        params = [c for c in calls if c[0] == "generate"][-1][2]
        check("LM: a linked LM Config field is applied with edited empty; the other fields keep the model's defaults",
              out is not None and (params.temperature, params.top_p, params.top_k, params.presence_penalty, params.mtp)
              == (0.42, 0.8, 20, 1.5, "auto"), f"{valid[1] if not valid[0] else params}")
    finally:
        registry._FAMILIES[registry.LM_BACKEND]["core"] = real
        folder_paths.folder_names_and_paths["Qwen-LM"][0].remove(qwen)


async def claude_nodes():
    """Claude and Claude Config inside ComfyUI, the SDK client replaced by a recording stand-in (no network, no
    key): the Anthropic key goes through the downloader's token route and only its presence comes back; a prompt
    Claude Config -> Claude with image_1 and image_2 (a slot the node does not declare, as web/js/claude.js adds it)
    validates and runs; the stand-in gets every frame labelled in slot order before the prompt, the config's
    fields, no system field for an empty system prompt and no fallback with on_refusal error; text and thinking
    reach the outputs; queued again with the seed fixed, the answer comes from the cache."""
    import importlib

    import server as comfy_server

    routes = {(r.method, r.path): r.handler for r in comfy_server.PromptServer.instance.routes}
    post = routes.get(("POST", "/bcnodes/downloader/tokens"))

    class KeyRequest:
        async def json(self):
            return {"anthropic": "sk-ant-runtime"}

    body = json.loads((await post(KeyRequest())).body) if post else {}
    check("Claude: the token route stores the Anthropic key and answers only that one is stored",
          body.get("tokens", {}).get("anthropic") is True and "sk-ant-runtime" not in json.dumps(body), f"{body}")

    pkg = NODE_CLASS_MAPPINGS["BC_Claude"].__module__.rsplit(".", 2)[0]
    claude = importlib.import_module(f"{pkg}.pipelines.claude.messages")
    calls = []
    final = types.SimpleNamespace(
        content=[types.SimpleNamespace(type="thinking", thinking="Two colours.", signature="s"),
                 types.SimpleNamespace(type="text", text="A red image and two green ones.")],
        model="claude-haiku-5-5", stop_reason="end_turn", stop_details=None,
        usage=types.SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0,
                                    cache_creation_input_tokens=0))

    class StandIn:
        request_id = "req_runtime"

        def __init__(self):
            self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(stream=self.stream))

        def stream(self, **params):
            calls.append(params)
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __iter__(self):
            yield types.SimpleNamespace(type="message_start")

        def get_final_message(self):
            return final

    real = claude.make_client
    claude.make_client = lambda config: StandIn()
    try:
        out, executed = await run_twice({
            "1": N("EmptyImage", width=64, height=48, batch_size=1, color=0xFF0000),
            "2": N("EmptyImage", width=32, height=32, batch_size=2, color=0x00FF00),
            "3": N("BC_ClaudeConfig", model_id="", stop_sequences="END", on_refusal="error", speed="standard",
                   image_format="png", timeout=600, max_retries=2),
            "4": N("BC_Claude", prompt="Describe.", model="Haiku 5.5", max_tokens=1000, effort="low", seed=0,
                   system_prompt="", config=["3", 0], image_1=["1", 0], image_2=["2", 0]),
            "5": N("PreviewAny", source=["4", 0]),
            "6": N("PreviewAny", source=["4", 1]),
        }, "claude")
        params = calls[0] if calls else {}
        content = params.get("messages", [{}])[0].get("content", [])
        check("Claude: Claude Config -> Claude with a grown image_2 validates and runs; text and thinking reach the "
              "outputs", out is not None and out["5"]["text"] == ["A red image and two green ones."]
              and out["6"]["text"] == ["Two colours."], f"{out}")
        check("Claude: every frame labelled in slot order before the prompt; the config's fields; no system, no "
              "fallback, no tools",
              [b.get("text") for b in content if b["type"] == "text"] == ["Image 1:", "Image 2:", "Image 3:", "Describe."]
              and [b["type"] for b in content].count("image") == 3 and params.get("model") == "claude-haiku-5-5"
              and params.get("stop_sequences") == ["END"] and params.get("output_config") == {"effort": "low"}
              and not {"system", "fallbacks", "tools", "temperature"} & set(params), f"{str(params)[:400]}")
        check("Claude: the same prompt queued again comes from the cache (no second request)",
              executed == [] and len(calls) == 1, f"{executed} {len(calls)}")
    finally:
        claude.make_client = real


async def claude_chat_routes():
    """Claude Chat's routes from the real PromptServer's route table, served by aiohttp's test server, the SDK client
    replaced by a stand-in (no network): create, list (with the settings' choices), send (the NDJSON events as they
    come: thinking, text, done; the turn saved with the thinking signature), get, update, a bad setting (400), a
    second turn sending the history first, an error in the send worker (an error event and a console line, the
    traceback for an unexpected one), delete."""
    import importlib

    import anthropic.types.beta as bt
    import server as comfy_server
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    pkg = NODE_CLASS_MAPPINGS["BC_Claude"].__module__.rsplit(".", 2)[0]
    messages = importlib.import_module(f"{pkg}.pipelines.claude.messages")
    calls = []

    class StandIn:
        def __init__(self):
            self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(stream=self.stream))

        def stream(self, **params):
            calls.append(params)
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __iter__(self):
            yield types.SimpleNamespace(type="content_block_delta",
                                        delta=types.SimpleNamespace(type="thinking_delta", thinking="Hmm."))
            yield types.SimpleNamespace(type="content_block_delta", delta=types.SimpleNamespace(type="text_delta", text="Hi."))

        def get_final_message(self):
            return types.SimpleNamespace(
                content=[bt.BetaThinkingBlock(type="thinking", thinking="Hmm.", signature="sig"),
                         bt.BetaTextBlock(type="text", text="Hi.")],
                model="claude-opus-5-5", stop_reason="end_turn", stop_details=None,
                usage=types.SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0,
                                            cache_creation_input_tokens=10))

    app = web.Application()
    app.router.add_routes([r for r in comfy_server.PromptServer.instance.routes if r.path.startswith("/bcnodes/claude/")])
    client = TestClient(TestServer(app))
    await client.start_server()
    real = messages.make_client
    messages.make_client = lambda config: StandIn()
    try:
        created = await (await client.post("/bcnodes/claude/chats", json={"system": "Be brief."})).json()
        sid = created.get("id", "")
        listed = await (await client.get("/bcnodes/claude/chats")).json()
        check("Claude Chat: a session is created and listed with the settings' choices",
              created.get("system") == "Be brief." and [s["id"] for s in listed.get("sessions", [])][:1] == [sid]
              and listed.get("models", [None])[0] == "Opus 5.5" and listed.get("max_tokens") == 128000, f"{listed}")
        res = await client.post(f"/bcnodes/claude/chats/{sid}/send", json={"text": "Hello", "images": []})
        lines = [json.loads(line) for line in (await res.text()).splitlines() if line.strip()]
        check("Claude Chat: a turn streams its events as NDJSON (thinking, text, done)",
              res.headers.get("Content-Type", "").startswith("application/x-ndjson")
              and [e["type"] for e in lines] == ["thinking", "text", "done"] and lines[1]["text"] == "Hi.", f"{lines}")
        saved = await (await client.get(f"/bcnodes/claude/chats/{sid}")).json()
        check("Claude Chat: the turn is saved, the assistant's thinking signature kept, the title from the message",
              saved.get("title") == "Hello" and saved["messages"][1]["content"][0] == {
                  "type": "thinking", "thinking": "Hmm.", "signature": "sig"}, f"{str(saved)[:300]}")
        changed = await (await client.post(f"/bcnodes/claude/chats/{sid}", json={"effort": "low"})).json()
        bad = await client.post(f"/bcnodes/claude/chats/{sid}", json={"effort": "huge"})
        check("Claude Chat: a setting changes; an unknown value is a 400 that names the choices",
              changed.get("effort") == "low" and bad.status == 400 and "no effort" in (await bad.json())["error"],
              f"{changed.get('effort')} {bad.status}")
        # read the whole stream: the turn runs on a worker thread after the response has started
        await (await client.post(f"/bcnodes/claude/chats/{sid}/send", json={"text": "Again", "images": []})).text()
        check("Claude Chat: the second turn sends the saved history first, then the new message",
              len(calls) == 2 and calls[1]["messages"][:2] == saved["messages"]
              and calls[1]["messages"][2]["content"] == [{"type": "text", "text": "Again"}]
              and calls[1]["output_config"] == {"effort": "low"} and calls[1]["cache_control"] == {"type": "ephemeral"},
              f"{str(calls[1:])[:300]}")

        class Records(logging.Handler):
            def __init__(self):
                super().__init__()
                self.records = []

            def emit(self, record):
                self.records.append(record)

        def broken(config):
            raise RuntimeError("a bug in the turn")

        console = Records()
        logging.getLogger().addHandler(console)
        try:
            empty = await (await client.post(f"/bcnodes/claude/chats/{sid}/send", json={"text": " ", "images": []})).text()
            messages.make_client = broken
            failed = await (await client.post(f"/bcnodes/claude/chats/{sid}/send", json={"text": "Hi", "images": []})).text()
        finally:
            messages.make_client = lambda config: StandIn()
            logging.getLogger().removeHandler(console)
        empty, failed = ([json.loads(line) for line in text.splitlines() if line.strip()] for text in (empty, failed))
        warned = [r for r in console.records if "Claude Chat" in r.getMessage() and "message is empty" in r.getMessage()]
        traced = [r for r in console.records if "Claude Chat" in r.getMessage() and r.exc_info
                  and "a bug in the turn" in str(r.exc_info[1])]
        check("Claude Chat: an error in the send worker is an error event and a console line (the traceback for an "
              "unexpected one)",
              [e["type"] for e in empty] == ["error"] and "message is empty" in empty[0]["error"]
              and [e["type"] for e in failed] == ["error"] and "a bug in the turn" in failed[0]["error"]
              and len(warned) == 1 and not warned[0].exc_info and len(traced) == 1,
              f"{empty} {failed} {[r.getMessage() for r in console.records]}")
        gone = await client.post(f"/bcnodes/claude/chats/{sid}/delete", json={})
        missing = await client.get(f"/bcnodes/claude/chats/{sid}")
        check("Claude Chat: a deleted session is gone (400)", gone.status == 200 and missing.status == 400,
              f"{gone.status} {missing.status}")
    finally:
        messages.make_client = real
        await client.close()


async def preflight_nodes():
    """The PreFlight nodes inside ComfyUI, the "core" LM backend replaced by a recording stand-in that answers
    with an observation (no weights): EmptyImage + LM Loader -> PreFlight Observe -> PreFlight Report -> Show Text
    validates and runs, the backend gets the frames then the prompt and greedy params (seed 42, 300 tokens) and
    unloads once with the loader's keep_model_loaded off, the prediction lands in
    <user dir>/BCNodes/preflight/feedback.jsonl (its observation stamped with the loader's model), the
    record list goes to the browsers (bcnodes.preflight.records) and GET /bcnodes/preflight/records answers it,
    the image passes through; the same prompt queued again comes from the cache (no second model run, nothing
    logged again). PreFlight Outcome logs on every queue, by the list's label and by record_id_override with a
    label the list does not hold (it validates). PreFlight Calibrate -> Show Text runs once, comes from the cache
    while the store is unchanged and runs again after an outcome is logged."""
    import importlib

    import folder_paths
    import server as comfy_server

    pkg = NODE_CLASS_MAPPINGS["BC_PreFlightObserve"].__module__.rsplit(".", 2)[0]
    registry = importlib.import_module(f"{pkg}.models.common.registry")
    observe = importlib.import_module(f"{pkg}.pipelines.preflight.observe")
    store = os.path.join(folder_paths.get_user_directory(), "BCNodes", "preflight", "feedback.jsonl")
    answer = json.dumps({"subject_appears_under_18": False, "garment": "bikini", "setting": "beach_pool",
                         "framing": "full_body", "pose": "neutral", "see_through_or_wet": False, "exposure": "mild",
                         "nudity_or_sexual_act": False, "motion_flags": "none", "visible_text": "", "confidence": "high"})

    qwen = tempfile.mkdtemp(prefix="bcnodes_preflight_")
    open(os.path.join(qwen, "Qwen3.5-9B_int8_convrot.safetensors"), "wb").close()
    folder_paths.add_model_folder_path("Qwen-LM", qwen, is_default=True)
    calls = []

    class StandIn:
        name = "core"

        def load(self, path, lora):
            calls.append(("load", path, lora))
            return "handle"

        def generate(self, handle, prompt, images, params):
            calls.append(("generate", prompt, images, params))
            return answer

        def unload(self):
            calls.append(("unload",))
            return {}

    ps = comfy_server.PromptServer.instance
    sent = []
    real_send = ps.send_sync

    def send_sync(event, data, sid=None):
        if event == "bcnodes.preflight.records":
            sent.append(data)
        else:
            real_send(event, data, sid)

    async def queue(ex, server, prompt):
        """One queue on `ex`: (outputs or None, node ids executed, validation tuple)."""
        prompt_id = str(uuid.uuid4())
        valid = await execution.validate_prompt(prompt_id, prompt, None)
        if not valid[0]:
            return None, None, valid
        server.events.clear()
        await ex.execute_async(copy.deepcopy(prompt), prompt_id, {"client_id": "test"}, valid[2])
        if not ex.success:
            errors = [m for m in ex.status_messages if m[0] == "execution_error"]
            print(f"  [preflight] execution failed: {json.dumps(errors, default=str)[:600]}")
            return None, None, valid
        return ex.history_result["outputs"], executed_nodes(server), valid

    def executor():
        server = Server()
        return execution.PromptExecutor(server, cache_type=execution.CacheType.CLASSIC,
                                         cache_args={"lru": 0, "ram": 0, "ram_inactive": 0}), server

    def lines():
        with open(store, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    real = registry.get(registry.LM_BACKEND, "core")
    registry._FAMILIES[registry.LM_BACKEND]["core"] = StandIn()
    ps.send_sync = send_sync
    try:
        flow = {
            "1": N("EmptyImage", width=96, height=64, batch_size=3, color=0x808080),
            "8": N("BC_LMLoader", family="Qwen LM", model="Qwen3.5-9B", precision="INT8 ConvRot", lora="None",
                   lora_strength=1.0, keep_model_loaded=False),
            "2": N("BC_PreFlightObserve", image=["1", 0], lm=["8", 0], max_frames=6),
            "3": N("BC_PreFlightReport", observations_json=["2", 0], caption="summer drop", log_prediction=True,
                   image=["1", 0]),
            "4": N("BC_ShowText", text=["3", 1]),
            "5": N("PreviewAny", source=["3", 2]),
            "6": N("BC_MathExpression", expression="a.width", a=["3", 3]),
            "7": N("PreviewAny", source=["6", 0]),
        }
        ex, server = executor()
        out, executed, valid = await queue(ex, server, flow)
        rid = out["5"]["text"][0] if out else ""
        summary = out["4"]["text"][0] if out else ""
        check("PreFlight: Observe -> Report -> Show Text validates and runs; the summary holds the verdicts and the record",
              out is not None and len(rid) == 8 and summary.startswith("Instagram:") and summary.endswith("record: " + rid)
              and out["6"]["value"] == [96], f"{valid[1] if not valid[0] else out}")
        generated = [c for c in calls if c[0] == "generate"]
        params = generated[0][3] if generated else None
        check("PreFlight: the backend gets the 3 frames then the prompt (no system turn, thinking off), greedy, seed 42, "
              "300 tokens, and unloads once (the loader's keep_model_loaded off)",
              len(generated) == 1 and params is not None and generated[0][2].shape[0] == 3
              and generated[0][1] == ("<|im_start|>user\n" + "<|vision_start|><|image_pad|><|vision_end|>" * 3
                                      + observe.prompts.OBSERVATION_PROMPT
                                      + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
              and (params.do_sample, params.presence_penalty, params.repetition_penalty, params.seed, params.max_new_tokens)
              == (False, 0.0, 1.0, 42, 300) and [c[0] for c in calls] == ["load", "generate", "unload"],
              f"{[c[0] for c in calls]} {params}")
        check("PreFlight: the prediction is in <user dir>/BCNodes/preflight/feedback.jsonl, its observation stamped",
              os.path.isfile(store) and [r["id"] for r in lines()] == [rid]
              and {k: lines()[0]["observations"]["meta"][k] for k in ("model_name", "precision", "lora")}
              == {"model_name": "Qwen3.5-9B", "precision": "INT8 ConvRot", "lora": "None"}, f"{store}")
        check("PreFlight: the record list goes to the browsers once, the new prediction first",
              len(sent) == 1 and sent[0]["records"][0].startswith(rid + " "), f"{sent}")
        handler = next((r.handler for r in ps.routes if r.method == "GET" and r.path == "/bcnodes/preflight/records"), None)
        body = json.loads((await handler(None)).body) if handler else {}
        check("PreFlight: GET /bcnodes/preflight/records answers the same list", body == sent[0] if sent else False, f"{body}")
        out, executed, _ = await queue(ex, server, flow)
        check("PreFlight: the same prompt queued again comes from the cache (no model run, nothing logged again)",
              out is not None and executed == [] and len([c for c in calls if c[0] == "generate"]) == 1 and len(lines()) == 1,
              f"{executed} {len(lines())}")

        label = body.get("records", [""])[0]
        outcome = {"1": N("BC_PreFlightOutcome", record=label, platform="tiktok", result="removed", record_id_override=""),
                   "2": N("PreviewAny", source=["1", 0])}
        out, executed = await run_twice(outcome, "preflight-outcome")
        check("PreFlight: Outcome logs the list's record, on every queue",
              out is not None and out["2"]["text"] == [f"logged: {rid} tiktok=removed"] and "1" in (executed or [])
              and [r["type"] for r in lines()] == ["prediction", "outcome", "outcome"], f"{out} {executed}")
        stale = {"1": N("BC_PreFlightOutcome", record="ffff0000 · a label the list does not hold", platform="x",
                        result="clean", record_id_override=rid),
                 "2": N("PreviewAny", source=["1", 0])}
        out, valid = await run(stale, "preflight-outcome-stale")
        check("PreFlight: a record label the list does not hold validates; record_id_override wins",
              out is not None and out["2"]["text"] == [f"logged: {rid} x=clean"], f"{valid[1] if not valid[0] else out}")

        calibrate = {"1": N("BC_PreFlightCalibrate"), "2": N("BC_ShowText", text=["1", 0])}
        ex, server = executor()
        out, executed, valid = await queue(ex, server, calibrate)
        text = out["2"]["text"][0] if out else ""
        check("PreFlight: Calibrate -> Show Text gives the calibration tables of the store",
              "predictions: 1   with at least one outcome: 1" in text and "base.bikini" in text and executed == ["1", "2"],
              f"{valid[1] if not valid[0] else text[:200]} {executed}")
        out, executed, _ = await queue(ex, server, calibrate)
        cached = executed
        await run(outcome, "preflight-outcome-again")
        out, executed, _ = await queue(ex, server, calibrate)
        check("PreFlight: Calibrate comes from the cache while the store is unchanged and runs again after an outcome",
              cached == [] and executed == ["1", "2"], f"{cached} {executed}")
    finally:
        registry._FAMILIES[registry.LM_BACKEND]["core"] = real
        del ps.send_sync
        folder_paths.folder_names_and_paths["Qwen-LM"][0].remove(qwen)


def process_monitor_default():
    """The pack's own MONITOR is on by default: loaded with no saved setting (the user directory is
    a temp dir here), it started with its sampler thread and its executor hook. It is stopped
    again, so the checks after this one run as before."""
    monitor = pack_module(".nodes.process_monitor").MONITOR
    module, reason = pack_module(".pipelines.process_monitor.hook").find()
    check("ProcessMonitor: on by default: started at load with no saved setting, its hook installed",
          monitor is not None and monitor.settings.enabled and monitor.enabled and module is not None
          and module.execute is monitor.hook.wrapper, f"{monitor and monitor.status()} {reason}")
    if monitor is not None:
        monitor.stop()
        check("ProcessMonitor: ... stopped again, ComfyUI's executor back", not monitor.enabled
              and module is not None and module.execute is monitor.hook.original)


async def process_monitor_hook():
    """Process Monitor: the execution.py hook point found on this ComfyUI and wrapped around the real
    executor for one armed run, then the same prompt queued again and served from the cache. A
    Monitor of its own in a temp dir: the pack's MONITOR was stopped by process_monitor_default."""
    hook = pack_module(".pipelines.process_monitor.hook")
    mon = pack_module(".pipelines.process_monitor.monitor")
    blackbox = pack_module(".pipelines.process_monitor.blackbox")
    module, reason = hook.find()
    check("ProcessMonitor: the execution.py hook point is found", module is not None, reason)
    if module is None:
        return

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
    m = mon.Monitor(tempfile.mkdtemp(prefix="bcnodes_pm_"), Probe())
    m.ram, m.gpu = mon.memory_sources.ram_source(), None
    m.hook = hook.Hook(module, m)
    m.hook.install()
    prompt = {
        "1": N("EmptyImage", width=64, height=48, batch_size=2, color=0),
        "2": N("ImageInvert", image=["1", 0]),
        "3": N("BC_MathExpression", expression="a.width", a=["2", 0]),
        "4": N("PreviewImage", images=["2", 0]),
    }
    ex = execution.PromptExecutor(Server(), cache_type=execution.CacheType.CLASSIC, cache_args={"lru": 0, "ram": 0, "ram_inactive": 0})
    try:
        for _ in range(2):
            m.arm(True)
            prompt_id = str(uuid.uuid4())
            valid = await execution.validate_prompt(prompt_id, prompt, None)
            await ex.execute_async(copy.deepcopy(prompt), prompt_id, {"extra_pnginfo": {"workflow": {"id": "wf-test"}}}, valid[2])
            with m._lock:
                m._end_run("success")
    finally:
        m.hook.uninstall()
    check("ProcessMonitor: the hook is removed again", module.execute is original)
    second, first = [blackbox.read_records(p) for p in blackbox.run_files(m.runs_dir)]
    ends = {r["node"]: r for r in first if r["type"] == "node_end"}
    starts = {r["node"]: r for r in first if r["type"] == "node"}
    image = 2 * 48 * 64 * 3 * 4
    check("ProcessMonitor: armed run measures every node", sorted(ends) == ["1", "2", "3", "4"]
          and all(e["state"] == "executed" and e["seconds"] >= 0 for e in ends.values()), f"{ends}")
    check("ProcessMonitor: outputs by shape and bytes", ends.get("1", {}).get("outputs") == [
        {"shape": [2, 48, 64, 3], "dtype": "float32", "device": "cpu", "bytes": image}], f"{ends.get('1')}")
    check("ProcessMonitor: node start sees its input and the cache", starts.get("2", {}).get("inputs", [{}])[0].get("bytes") == image
          and starts["2"]["cache"] == image, f"{starts.get('2')}")
    rows = blackbox.run_report(second)["nodes"]
    check("ProcessMonitor: the second queue is from cache, not measured",
          sorted(r["node"] for r in rows if r["state"] == "cached") == ["1", "2", "3", "4"] and len(rows) == 4, f"{rows}")
    check("ProcessMonitor: the run keeps its own time and the measurement for Emulate",
          first[-1]["type"] == "end" and first[-1]["monitor"]["hook_s"] > 0 and m.measurement("wf-test") is not None)


def prompt_worker(queue, ex, stop, seen):
    """main.py's prompt worker as far as the full clear meets it: a thread of this name waiting in the
    real PromptQueue.get, and on its free flags ComfyUI's own unload and executor reset."""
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


async def process_monitor_clear():
    """Process Monitor full clear: POST /bcnodes/monitor/clear on the real PromptServer and prompt
    queue. Refused while a prompt runs (409); an error without ComfyUI's prompt worker (500); with
    it, the report's fields, ComfyUI's own free done by the worker (the executor's caches replaced),
    and the same prompt running again afterwards, from scratch."""
    import threading

    import server
    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request

    instance = server.PromptServer.instance
    if not instance.app.frozen:  # run alone: the server starts here, as unused_outputs starts it (the baseline read)
        await web.AppRunner(instance.app).setup()
    handlers = {(r.method, r.path): r.handler for r in instance.routes}
    clear = handlers[("POST", "/bcnodes/monitor/clear")]

    async def post():
        response = await clear(make_mocked_request("POST", "/bcnodes/monitor/clear"))
        return response.status, json.loads(response.text)

    queue = instance.prompt_queue
    queue.currently_running[99] = (0, "running-prompt", {}, {}, [])
    try:
        status, body = await post()
    finally:
        del queue.currently_running[99]
    check("ProcessMonitor clear: refused while a prompt runs, saying to wait",
          status == 409 and "wait until the queue is empty" in body.get("error", ""), f"{status} {body}")

    status, body = await post()
    check("ProcessMonitor clear: without ComfyUI's prompt worker -> an error that says so",
          status == 500 and "prompt worker thread was not found" in body.get("error", ""), f"{status} {body}")

    prompt = {"1": N("EmptyImage", width=64, height=48, batch_size=2, color=0), "2": N("ImageInvert", image=["1", 0]),
              "3": N("PreviewImage", images=["2", 0])}
    ex = execution.PromptExecutor(Server(), cache_type=execution.CacheType.CLASSIC, cache_args={"lru": 0, "ram": 0, "ram_inactive": 0})

    async def queue_prompt():
        prompt_id = str(uuid.uuid4())
        valid = await execution.validate_prompt(prompt_id, prompt, None)
        ex.server.events.clear()
        await ex.execute_async(copy.deepcopy(prompt), prompt_id, {"client_id": "test"}, valid[2])
        return ex.success and executed_nodes(ex.server)

    first = await queue_prompt()
    caches = ex.caches
    stop, seen = threading.Event(), []
    worker = threading.Thread(target=prompt_worker, args=(queue, ex, stop, seen), daemon=True)
    worker.start()
    try:
        status, report = await post()
    finally:
        stop.set()
        worker.join(5)
    steps = [s["name"] for s in report.get("steps", [])]
    check("ProcessMonitor clear: the report has the baseline, before, after, each step and what remains",
          status == 200 and set(report) == {"baseline", "before", "after", "steps", "remaining"}
          and steps == ["comfyui_free", "pack_models", "garbage", "torch_caches", "malloc_trim"]
          and all("ram" in s["freed"] and s["found"] for s in report["steps"]), f"{status} {report}")
    check("ProcessMonitor clear: the baseline was read at the server's startup",
          (report.get("baseline") or {}).get("ram") is not None, f"{report.get('baseline')}")
    check("ProcessMonitor clear: ComfyUI's own free ran on its worker: both flags, the executor's caches replaced",
          seen == [["free_memory", "unload_models"]] and ex.caches is not caches, f"{seen}")
    again = await queue_prompt()
    check("ProcessMonitor clear: the next prompt runs normally, every node again (nothing cached)",
          first == ["1", "2", "3"] and again == ["1", "2", "3"], f"{first} {again}")
    pack_hooks = getattr(instance, "bc_full_clear_hooks", None) or []
    detail = next((s["detail"] for s in report.get("steps", []) if s["name"] == "pack_models"), None)
    check("ProcessMonitor clear: the pack's hook is in the server's bc_full_clear_hooks and the report has its row",
          [h.__qualname__ for h in pack_hooks] == ["release_pack_models"] and detail is not None
          and [r["hook"].split()[-1] for r in detail] == ["release_pack_models"] and detail[0]["error"] is None, f"{pack_hooks} {detail}")
    status_handler = handlers[("GET", "/bcnodes/monitor/status")]
    body = json.loads((await status_handler(make_mocked_request("GET", "/bcnodes/monitor/status"))).text)
    check("ProcessMonitor clear: the status route carries the baseline", body.get("baseline") == report.get("baseline"))

    # the pack's MONITOR was stopped by process_monitor_default: off, it keeps its hook and its last sample
    arm = handlers[("POST", "/bcnodes/monitor/arm")]
    response = await arm(types.SimpleNamespace(json=lambda: asyncio.sleep(0, {"armed": True})))  # the route reads only its body
    monitor = pack_module(".nodes.process_monitor").MONITOR
    check("ProcessMonitor: arming is refused while the monitor is off, saying to turn it on",
          response.status == 409 and "The monitor is off" in json.loads(response.text).get("error", "")
          and not monitor.armed_next, f"{response.status} {response.text}")
    live = handlers[("GET", "/bcnodes/monitor/live")]
    body = json.loads((await live(make_mocked_request("GET", "/bcnodes/monitor/live"))).text)
    check("ProcessMonitor: the live route has no sample while the monitor is off", body == {"enabled": False, "sample": None}, f"{body}")


# the sections main() runs, in this order; tests/test_runtime.py <name> ... runs the ones named
SECTIONS = (basic_nodes, downloader_node, cond_pipe, lora_key_fix, quantized_lora, scheduled_lora, lora_merge, vae_loader,
            latent_upscale, pack_models_managed, kandinsky_imagesr, sage_attention, detail_boost, qwen_image_shift, krea2_stages,
            krea2_edit, krea2_control, krea2_sampler, krea2_projector, krea2_identity_edit, dype_models, detailer_zimage_patch,
            detailer_qwen_fun_controlnet, detailer_qwen21_patch, detailer_controlnet_kinds, detailer_areas,
            detailer_model_patch_kinds, detailer_model_record, lm_core, lm_nodes, claude_nodes, claude_chat_routes,
            preflight_nodes, unused_outputs, process_monitor_hook, process_monitor_clear)


if __name__ == "__main__":
    asyncio.run(main())
