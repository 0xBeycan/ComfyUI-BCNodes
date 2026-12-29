"""Process Monitor: server half (no node). The frontend half is web/js/process_monitor.js, with
web/js/node_times.js for the node times.

This module is the ComfyUI surface of pipelines/process_monitor: its HTTP routes under
/bcnodes/monitor/, the `bcnodes.monitor` live event and the `bcnodes.monitor.times` node times, and
the adapters that hand the pipeline ComfyUI's prompt queue, folders and node classes. It registers
only inside a running ComfyUI server (PromptServer.instance exists); `server`, `aiohttp`,
`folder_paths`, PIL and PyAV are imported inside the functions that use them.

At startup the monitor runs when its saved setting says so (user/BCNodes/process_monitor/
settings.json, written by the ComfyUI setting "BCNodes.ProcessMonitor.Enabled"; on when there is no
file), so a server queued through the API without a browser still gets the black box. Drop stale
outputs (pipelines/process_monitor/drop_stale.py) applies from the same file at import, monitor on
or off, and again on every settings change. Once every custom node has loaded (the server's
startup), the full clear's baseline is read, monitor on or off.

The full clear drops the packs' own model caches through `bc_full_clear_hooks`, a list on
PromptServer.instance (a contract shared with ComfyUI-BCVideoNodes, locked): whichever pack registers
first creates it; each entry is a zero-argument callable that drops that pack's cached models and
returns {model name: bytes it held}, {} when nothing was loaded; idempotent, and the next node call
loads the model again. This pack registers release_pack_models there.

POST /bcnodes/monitor/restart restarts ComfyUI in place (pipelines/process_monitor/restart.py): 409 while a prompt
runs or waits or a full clear runs, else 200, then the process is replaced.

The running prompt's performance is published as `bc_performance_metadata` on PromptServer.instance (a contract
shared with ComfyUI-BCVideoNodes, locked; PERFORMANCE_METADATA below): Save Image and the video pack's savers embed
it.
"""

import asyncio
import dis
import logging
import os

from ..libs import memory_sources
from ..libs.download import user_file
from ..pipelines.process_monitor.clear import Busy, FullClear, release_pack_models
from ..pipelines.process_monitor.monitor import Monitor, thread_stacks
from .common import _pack_of

FULL_CLEAR_HOOKS = "bc_full_clear_hooks"  # the attribute on PromptServer.instance (locked)
# The attribute on PromptServer.instance (locked: ComfyUI-BCVideoNodes reads it). A no-argument callable, set by this
# pack whenever it runs under ComfyUI's server, returning for the prompt now running the JSON-serialisable dict
# {"elapsed_s": float (seconds since the prompt started), "ram_peak_bytes": int, "ram_limit_bytes": int | None,
#  "vram_device_peak_bytes": int | None, "vram_allocated_peak_bytes": int | None, "source": "BCNodes Process Monitor",
#  "nodes": [{"id", "node", "class_type", "title", "state", "seconds": float | None}] (the nodes that ended before the
#  call, in that order: Monitor._tell_times)},
# or None when the Process Monitor is off or no prompt runs. Called from a node's function (the execution thread);
# it never raises. A field is only ever added, never renamed or retyped.
PERFORMANCE_METADATA = "bc_performance_metadata"

EVENT = "bcnodes.monitor"
TIMES_EVENT = "bcnodes.monitor.times"


class ServerProbe:
    """What the monitor reads from ComfyUI's server: the running prompt and its outcome; for the full
    clear, whether the queue is empty, and ComfyUI's own free asked of its prompt worker."""

    def __init__(self, server):
        self.server = server

    def running(self):
        """(prompt_id, extra_data) of the running prompt, or None. The queue item is
        (number, prompt_id, prompt, extra_data, outputs, ...) on every ComfyUI version."""
        queue = self.server.prompt_queue
        with queue.mutex:
            items = list(queue.currently_running.values())
        return (items[0][1], items[0][3]) if items else None

    def status(self, prompt_id):
        """Read under the queue's mutex: task_done drops the running prompt and writes its history in one
        hold of it, so a prompt seen as not running has its history here."""
        queue = self.server.prompt_queue
        with queue.mutex:
            entry = queue.history.get(prompt_id) or {}
        status = entry.get("status") or {}
        if any(m[0] == "execution_interrupted" for m in status.get("messages", [])):
            return "interrupted"
        return status.get("status_str") or "unknown"

    def last_node(self):
        return getattr(self.server, "last_node_id", None)

    def push(self, payload):
        """The live sample to every browser on ComfyUI's websocket; with none connected, nothing is sent."""
        if self.server.sockets:
            self.server.send_sync(EVENT, payload)

    def push_times(self, payload):
        """Node times (Monitor._tell_times) to every browser on ComfyUI's websocket, from the execution thread as
        ComfyUI's own executing / executed messages are; with none connected, nothing is sent."""
        if self.server.sockets:
            self.server.send_sync(TIMES_EVENT, payload)

    def busy(self, action="clear"):
        """Why a full clear or a restart (`action`) must wait (a prompt runs or waits in the queue), or None."""
        running, queued = self.server.prompt_queue.get_current_queue_volatile()
        if running or queued:
            return (f"{len(running)} prompt(s) running and {len(queued)} queued: wait until the queue is empty, "
                    f"then {action} again.")
        return None

    def _worker_stack(self):
        """The stack of ComfyUI's prompt worker thread (main.py's prompt_worker), as thread_stacks reads
        it: strings and line numbers, no frame."""
        for stack in thread_stacks().values():
            if any(name == "prompt_worker" for _, _, name in stack):
                return stack
        raise RuntimeError("ComfyUI's prompt worker thread was not found (a ComfyUI that does not run prompts "
                           "through main.py's prompt_worker), so its free cannot be asked for here. Use ComfyUI's "
                           "own POST /free (unload_models, free_memory) instead.")

    def request_free(self):
        """What POST /free with unload_models and free_memory does: two flags the prompt worker reads
        when it wakes (setting them wakes it)."""
        self._worker_stack()
        queue = self.server.prompt_queue
        queue.set_flag("unload_models", True)
        queue.set_flag("free_memory", True)

    def free_done(self):
        """True once the prompt worker has taken the flags and waits again, so its free (models unloaded,
        the executor's caches reset, gc.collect, empty_cache) has finished. Read from its stack (strings
        and line numbers, never a frame), in either of main.py's two shapes:
        - a loop around the queue's get (ComfyUI before 0.48): it waits in q.get, so a line of the queue's
          get (its file, its name, one of its lines) is on its stack;
        - an asyncio loop, main.py's prompt_worker_loop coroutine run by prompt_worker (ComfyUI 0.48 on):
          it frees and waits inside that coroutine, so it waits once the coroutine is suspended, off the
          stack, while the event loop runs.
        While the flags wait, each call wakes the worker again: before 0.48 set_flag's notify is lost
        when the worker is between its get_flags() and its next q.get() (its gc.collect and empty_cache
        after a prompt), and it would then sleep in q.get(timeout=1000) with the flags set; 0.48 wakes
        on set_flag itself (the queue's on_change), and the notify finds no waiter."""
        queue = self.server.prompt_queue
        with queue.mutex:
            if queue.flags:
                queue.not_empty.notify()
                return False
        stack = self._worker_stack()
        get = type(queue).get.__code__
        lines = {line for _, line in dis.findlinestarts(get)}
        if any(filename == get.co_filename and name == get.co_name and line in lines for filename, line, name in stack):
            return True
        in_event_loop = any(name == "run_forever" and filename.endswith(os.path.join("asyncio", "base_events.py"))
                            for filename, _, name in stack)
        return in_event_loop and not any(name == "prompt_worker_loop" for _, _, name in stack)

    def hold(self):
        """The prompt queue's lock: while it is held the worker cannot take a prompt (q.get waits for
        it) and a POST /prompt waits. Re-entrant (an RLock), so busy() reads the queue under it."""
        return self.server.prompt_queue.mutex

    def full_clear_hooks(self):
        """[(name, hook)] of the packs' full-clear hooks, in their order; a name is the pack and the
        function."""
        return [(f"{_pack_of(hook)} {getattr(hook, '__qualname__', type(hook).__name__)}", hook)
                for hook in list(getattr(self.server, FULL_CLEAR_HOOKS, None) or [])]


class ComfyEnv:
    """What Emulate reads from ComfyUI: node classes, model folders, input files (headers only)."""

    @staticmethod
    def _classes():
        # ComfyUI's node classes, reached through the executor's own reference to its `nodes`
        # module: an absolute `import nodes` here would be ambiguous with the pack's nodes/.
        import execution

        return execution.nodes.NODE_CLASS_MAPPINGS

    def return_types(self, class_type):
        cls = self._classes().get(class_type)
        return [str(t) for t in getattr(cls, "RETURN_TYPES", ())] if cls is not None else []

    def input_types(self, class_type):
        return self._classes()[class_type].INPUT_TYPES()

    def model_path(self, name):
        import folder_paths

        for folder in list(folder_paths.folder_names_and_paths):
            path = folder_paths.get_full_path(folder, name)
            if path is not None:
                return path
        return None

    def weights(self, path):
        from ..libs.safetensors_info import weights_info

        return weights_info(path)

    def is_lora(self, path):
        """A file in one of ComfyUI's LoRA folders: merged into the model it patches, it adds no RAM of its own."""
        import folder_paths

        real = os.path.realpath(path)
        return any(real.startswith(os.path.join(os.path.realpath(d), "")) for d in folder_paths.get_folder_paths("loras"))

    def pinned(self):
        """(bytes ComfyUI holds pinned in RAM for its loaded models' weights now, its pin limit), model_management's
        own counters; a limit of 0 or below: it does not pin. (None, None) on a ComfyUI without them."""
        import comfy.model_management as mm

        return getattr(mm, "TOTAL_PINNED_MEMORY", None), getattr(mm, "MAX_PINNED_MEMORY", None)

    def _input_path(self, name):
        """The file a loader's widget names (an input file, an annotated one, or a path loader's path), or None when
        it is not there. The workflow comes from the browser's request, so a file outside ComfyUI's own folders
        (libs/files.comfy_roots, as the file system resolves it: check_in_roots) is a ValueError naming it as given,
        which Emulate shows on the loader's row: it is never opened."""
        import folder_paths

        from ..libs.files import check_in_roots, comfy_roots

        if not isinstance(name, str) or not name:
            return None
        path = name if os.path.isabs(name) else folder_paths.get_annotated_filepath(name)
        roots = comfy_roots()
        check_in_roots(path, roots, f"{name!r} is outside ComfyUI's folders ({', '.join(roots)}): Emulate reads only "
                                    "files inside them. Put the file into ComfyUI's input folder to have it measured.")
        return path if os.path.isfile(path) else None

    def video_meta(self, name):
        import av

        path = self._input_path(name)
        if path is None:
            return None
        with av.open(path) as container:
            s = container.streams.video[0]
            fps = float(s.average_rate or s.guessed_rate)
            frames = s.frames or int(float(container.duration or 0) / 1e6 * fps)
            return {"width": s.codec_context.width, "height": s.codec_context.height, "frames": frames, "fps": fps}

    def image_size(self, name):
        from PIL import Image

        path = self._input_path(name)
        if path is None:
            return None
        with Image.open(path) as im:
            w, h = im.size
            return (h, w) if im.getexif().get(0x0112) in (5, 6, 7, 8) else (w, h)  # EXIF rotated by 90 degrees


def performance_metadata(monitor):
    """PERFORMANCE_METADATA's callable for `monitor`: Monitor.performance, None (logged) where it raises, so a save
    never stops on it."""
    def performance():
        try:
            return monitor.performance()
        except Exception:
            logging.exception("[BCNodes] Process Monitor: the running prompt's performance could not be read")
            return None

    return performance


def _register():
    try:
        from server import PromptServer
    except ImportError:  # not under a ComfyUI server (tests, the import gate)
        return None
    server = getattr(PromptServer, "instance", None)
    if server is None:
        return None
    from aiohttp import web

    setattr(server, PERFORMANCE_METADATA, lambda: None)  # the monitor stays off when it cannot be made
    try:
        monitor = Monitor(user_file("process_monitor"), ServerProbe(server))
    except (OSError, ValueError) as e:
        logging.error("[BCNodes] Process Monitor: cannot read %s (%s); the monitor stays off. Delete the file to reset it.",
                      user_file(os.path.join("process_monitor", "settings.json")), e)
        return None
    setattr(server, PERFORMANCE_METADATA, performance_metadata(monitor))
    from ..pipelines.process_monitor.drop_stale import DropStaleSetting

    drop_stale = DropStaleSetting()
    try:
        drop_stale.apply(monitor.settings)
    except Exception:  # never stop the pack's import; ComfyUI's own cache stays as it is
        logging.exception("[BCNodes] drop stale outputs could not be applied")
    env = ComfyEnv()
    routes = server.routes

    def sources():
        ram = monitor.ram or memory_sources.ram_source()
        return ram, monitor.gpu if monitor.gpu is not None else memory_sources.gpu_source()

    clear = FullClear(monitor.probe, sources)
    hooks = getattr(server, FULL_CLEAR_HOOKS, None)
    if hooks is None:  # the first pack to register creates the list
        hooks = []
        setattr(server, FULL_CLEAR_HOOKS, hooks)
    if release_pack_models not in hooks:
        hooks.append(release_pack_models)

    async def off_loop(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    def fail(e, status=400):
        return web.json_response({"error": str(e)}, status=status)

    def status():
        return {**monitor.status(), "baseline": clear.baseline}

    @routes.get("/bcnodes/monitor/status")
    async def _status(request):
        return web.json_response(await off_loop(status))

    @routes.post("/bcnodes/monitor/enable")
    async def _enable(request):
        body = await request.json()
        await off_loop(monitor.set_enabled, bool(body.get("enabled")))
        return web.json_response(await off_loop(status))

    @routes.post("/bcnodes/monitor/arm")
    async def _arm(request):
        body = await request.json()
        armed = bool(body.get("armed", True))
        if armed and not monitor.enabled:  # stop() keeps the hook: an arm now would measure a later run
            return fail("The monitor is off: turn it on in Settings > BCNodes > Process Monitor, then arm the next run.", 409)
        try:
            monitor.arm(armed)
        except RuntimeError as e:
            return fail(e, 409)
        return web.json_response(await off_loop(status))

    @routes.post("/bcnodes/monitor/settings")
    async def _settings(request):
        try:
            monitor.update_settings(await request.json())
        except ValueError as e:
            return fail(e)
        drop_stale.apply(monitor.settings)
        return web.json_response(await off_loop(status))

    @routes.get("/bcnodes/monitor/live")
    async def _live(request):
        # off: no sample (monitor.last is the last one taken before it stopped)
        return web.json_response({"enabled": monitor.enabled, "sample": monitor.last if monitor.enabled else None})

    @routes.get("/bcnodes/monitor/last_run")
    async def _last_run(request):
        return web.json_response({"report": await off_loop(monitor.last_run)})

    @routes.get("/bcnodes/monitor/crash")
    async def _crash(request):
        return web.json_response({"report": await off_loop(monitor.crash)})

    @routes.post("/bcnodes/monitor/emulate")
    async def _emulate(request):
        body = await request.json()
        prompt, workflow = body.get("prompt") or {}, body.get("workflow") or {}
        if not prompt:
            return fail("send the workflow's prompt (app.graphToPrompt().output)")
        try:
            return web.json_response(await off_loop(monitor.emulate, prompt, workflow, env))
        except ValueError as e:
            return fail(e)

    @routes.post("/bcnodes/monitor/clear")
    async def _clear(request):
        try:
            return web.json_response(await off_loop(clear.run))
        except Busy as e:
            return fail(e, 409)
        except RuntimeError as e:
            return fail(e, 500)

    @routes.post("/bcnodes/monitor/restart")
    async def _restart(request):
        from ..pipelines.process_monitor import restart

        decided, answered = restart.start(monitor.probe, clear)
        try:
            await asyncio.wrap_future(decided)
        except Busy as e:
            return fail(e, 409)
        except Exception as e:  # the check itself failed: nothing done
            return fail(e, 500)
        response = web.json_response({"restarting": True})
        try:
            await response.prepare(request)
            await response.write_eof()
        finally:
            answered.set()  # the process is replaced now
        return response

    def baseline():
        try:
            clear.record_baseline()
        except Exception:  # never stop the server's startup; the clear then reports without a baseline
            logging.exception("[BCNodes] Process Monitor: the full clear's baseline could not be read; "
                              "its reports will have none until the next start.")

    async def on_startup(app):
        await off_loop(baseline)

    if server.app.on_startup.frozen:  # the server runs already: the pack was loaded late
        baseline()
    else:
        server.app.on_startup.append(on_startup)
    if monitor.settings.enabled:
        monitor.start()
    return monitor


MONITOR = _register()
