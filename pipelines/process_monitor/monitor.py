"""The Process Monitor controller.

Off: no thread, no hook, no file write. On: one sampler thread wakes every 100 ms. Idle, it only
looks whether a prompt runs and reads RAM / VRAM once a second for the live bars. During a run it
reads every tick and, with the black box on, logs a line (RAM, VRAM, the executing node, the line
the execution thread is on). With the hook, every node start is logged too; an armed run adds the
per-node measurement. Every run with the hook, armed or not, also tells the browsers each node's time
as the node ends (_tell_times). When RAM crosses the threshold, the execution thread's stack is logged
at once, and the census of the live tensors when the running node ends (on the execution thread,
through the hook).

The sampler thread frees nothing of another thread: whatever it held of another thread's objects (a
frame, a tensor, a model patcher) would become the last reference when that thread dropped its own,
and be freed on the sampler, during a CUDA graph capture of the execution thread too (an abort). So it
reads stacks as strings (thread_stack), never takes the census or lists ComfyUI's loaded models, and
makes no CUDA call but the counter reads it is entered for (CudaMemory.enter_thread); the run's end
record, which reads torch's peak, is written on this thread or the execution thread.

Every reading of a run, logged or not, folds into its peaks (RAM, the device's VRAM, torch's allocated VRAM), which
performance() hands Save Image and ComfyUI-BCVideoNodes for the prompt running, with its elapsed time.

Run boundaries come from the prompt queue (`probe.running()`), which every ComfyUI version has; the
hook starts a run as soon as its first node runs. The monitor counts its own time: the hook's time
on the execution thread, the sampler's CPU time and the snapshot; a run's end work (its measurement,
its end record) is its own, on the thread that ends it, never the idle sampler's or the next run's.

One sampler runs at a time: start() and stop() switch under a lock, and each sampler has a stop event
of its own, so one that outlives stop()'s wait stops after its current tick. Whether an earlier
process was killed during a run is read once, when the monitor is made: the runs of an earlier process
do not change while this one runs.

The probe is the node layer's adapter over ComfyUI's server: running() -> (prompt_id, extra_data)
or None, status(prompt_id) -> str, last_node() -> node id or None, push(payload) (the live sample),
push_times(payload) (node times).
"""

import ast
import contextlib
import gc
import json
import logging
import os
import re
import sys
import sysconfig
import threading
import time
import traceback
import uuid
from dataclasses import asdict
from functools import lru_cache, partial
from itertools import accumulate, chain, repeat, starmap, takewhile
from operator import is_not, methodcaller
from typing import Optional, TypedDict

from ...libs import memory_sources
from ...libs.tensor_census import Covered, census, sized, storage_bytes
from . import blackbox, settings as settings_mod
from .hook import MIN_COMFYUI, Hook, find

PERIOD = 0.1
LIVE_EVERY = 10  # ticks: the live bars update once a second
STOP_TIMEOUT_S = 5.0  # how long stop() waits for the sampler's current tick
_LIBRARY_DIRS = tuple(p for p in {sysconfig.get_paths().get("stdlib"), sysconfig.get_paths().get("platstdlib")} if p)
# the stack read (thread_stack): C callables only
_ONCE = ((),)  # starmap's one call
_IS_FRAME = partial(is_not, None)
_BACK = repeat("f_back")
_COLLECTS_ON_ALLOCATION = sys.version_info < (3, 12)  # since 3.12 a collection waits for the next bytecode
_FRAME_REPR = re.compile(r"<frame at 0x[0-9a-fA-F]+, file (.+), line (-?\d+), code (.*)>", re.DOTALL)


def _entry_text(filename, line, name):
    return f"{filename}:{line} {name}"


def _is_library(filename):
    return ("site-packages" in filename or "dist-packages" in filename or filename.startswith("<")
            or filename.startswith(_LIBRARY_DIRS))


def _gil():
    """False on a free-threaded interpreter running without its GIL (3.13t+), where other threads run
    during any call."""
    enabled = getattr(sys, "_is_gil_enabled", None)
    return enabled is None or enabled()


@contextlib.contextmanager
def _no_collection():
    """Before Python 3.12 an allocation can run the cyclic collector at once, and the finalizers it runs
    are Python code, during which other threads run: the collector is paused around a stack read there."""
    paused = _COLLECTS_ON_ALLOCATION and gc.isenabled()
    if paused:
        gc.disable()
    try:
        yield
    finally:
        if paused:
            gc.enable()


@lru_cache(maxsize=4096)
def _filename(quoted):
    """A file name from its repr(), as a frame's repr shows it (decoded once per file)."""
    return ast.literal_eval(quoted)


def _entry(text):
    """(filename, line, name) of a frame's repr: <frame at 0x.., file '/x.py', line 12, code fn>."""
    match = _FRAME_REPR.fullmatch(text)
    if match is None:  # CPython's frame_repr always has this form
        raise ValueError(f"not a frame repr: {text!r}")
    return _filename(match[1]), int(match[2]), match[3]


def thread_stack(ident):
    """((filename, line, name), ...) of a thread's stack, innermost first; () for a thread that is gone,
    for ident None, and without the GIL (_gil).

    The only place the monitor reads a stack. The frames are taken and dropped inside ONE C-level call
    (the tuple() below): sys._current_frames(), the dict's get, each f_back and each frame's repr are C
    functions that run no bytecode and never release the GIL, and the call drops its last frame
    reference before it returns. So no other thread runs while this thread holds a frame, every frame it
    holds belongs to a call that is still running, and that call's own reference outlives this one: the
    read frees nothing. A frame held in Python (a loop over f_back) is still held when its call returns;
    it then keeps the call's locals, and dropping it frees them on this thread (the RTX 3090 crash: the
    LM's CUDA tensors freed on the sampler thread during a CUDA graph capture, an abort). Only strings
    leave the call. The repr, not f_code: reading f_code raises an audit event, and a Python audit hook
    (filelock installs one, and ComfyUI imports it) is bytecode, during which other threads run;
    sys._current_frames() audits too, but before it takes a frame. The dict it returns lives inside the
    call: it holds the caller's own frame, and a name bound to it would make a reference cycle that keeps
    every frame of it, and their locals, until the cyclic collector runs."""
    if not _gil():
        return ()
    with _no_collection():
        frames = tuple(map(repr, takewhile(_IS_FRAME, accumulate(chain(
            map(methodcaller("get", ident), starmap(sys._current_frames, _ONCE)), _BACK), getattr))))
    return tuple(map(_entry, frames))


def thread_stacks():
    """{thread id: stack} of every thread, each read as thread_stack reads one (the ids in one C-level
    call of their own)."""
    with _no_collection():
        idents = list(chain.from_iterable(starmap(sys._current_frames, _ONCE)))
    return {ident: thread_stack(ident) for ident in idents}


def code_lines(stack):
    """(line, top) of a stack: the innermost entry outside the stdlib and installed packages (the line
    of the node's own code, e.g. the torch.stack call), and the innermost entry when it is another one."""
    own = next((i for i, (filename, _, _) in enumerate(stack) if not _is_library(filename)), None)
    return _entry_text(*stack[own or 0]), (_entry_text(*stack[0]) if own != 0 else None)


def find_execution_thread(stacks):
    """The id of the thread running a prompt (stacks as thread_stacks gives them): the one with
    PromptExecutor's frame on its stack."""
    for ident, stack in stacks.items():
        if any(name in ("execute_async", "execute") and filename.endswith("execution.py") for filename, _, name in stack):
            return ident
    return None


def output_cache_bytes(outputs_cache):
    """Bytes held by ComfyUI's output cache (every entry of every subcache, each byte once)."""
    covered, total, stack = Covered(), 0, [outputs_cache]
    while stack:
        cache = stack.pop()
        for entry in list(getattr(cache, "cache", {}).values()):
            total += storage_bytes(getattr(entry, "outputs", entry), covered)
        stack.extend(list(getattr(cache, "subcaches", {}).values()))
    return total


def link_inputs(node, execution_list, unique_id):
    """[{"name", "bytes", "count", "tensors"}] of the node's linked inputs that hold tensors, read from
    the execution list's own references (no cache access with side effects)."""
    held = getattr(execution_list, "execution_cache", {}).get(unique_id, {})
    out = []
    for name, value in node.get("inputs", {}).items():
        if not (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)):
            continue
        entry = held.get(value[0])
        outputs = getattr(entry, "outputs", entry)
        if outputs is None or value[1] >= len(outputs):
            continue
        nbytes, parts = sized(outputs[value[1]])
        if parts:
            out.append({"name": name, "bytes": nbytes, "count": len(parts), "tensors": parts[:4]})
    return out


def cached_nodes(dynprompt, outputs_cache):
    """[{"node", "class_type", "output_bytes"}] of the prompt's nodes whose outputs are in the cache when
    the run starts: ComfyUI never calls execute for most of them, so the run's records would miss them."""
    out = []
    for nid, node in dynprompt.get_original_prompt().items():
        entry = outputs_cache.get_local(nid)
        if entry is not None:
            out.append({"node": nid, "class_type": node["class_type"],
                        "output_bytes": storage_bytes(getattr(entry, "outputs", entry))})
    return out


def loaded_models():
    """[{"id", "name", "bytes"}] of ComfyUI's loaded models (bytes on their device), [] outside
    ComfyUI. The name is the module's class; a model the BC packs' model center holds
    (models/shared/center.py) adds its file and the pack that loaded it. Only on the execution thread
    between nodes, or with the prompt queue held and empty: a LoadedModel holds its patcher by a weak
    reference, so the strong one taken here is the last when the execution thread drops the patcher
    meanwhile, and the patcher, its weights and its finalizers (cleanup_models) then go on the calling
    thread."""
    try:
        import comfy.model_management as mm
    except ImportError:
        return []
    from ...models.shared import center

    out = []
    for lm in list(mm.current_loaded_models):
        patcher = lm.model
        if patcher is None:
            continue
        name = type(getattr(patcher, "model", patcher)).__name__
        held = center.find(patcher)
        if held is not None:
            name = f"{name} ({os.path.basename(held[0])}, {held[2]})"
        out.append({"id": id(patcher), "name": name, "bytes": lm.model_loaded_memory()})
    return out


def pinned_bytes():
    """Host RAM ComfyUI holds pinned for its models' weights now (model_management.TOTAL_PINNED_MEMORY, its own
    counter: on CUDA it keeps every loaded model's weights in RAM so), None outside ComfyUI or on one without the
    counter. Read at a node's start and end: a node that loads a model grows it, and Emulate takes that growth out of
    the node's tensors (the weights are counted from their files)."""
    try:
        import comfy.model_management as mm
    except ImportError:
        return None
    value = getattr(mm, "TOTAL_PINNED_MEMORY", None)
    return int(value) if value is not None else None


def workflow_id(extra_data):
    wf = ((extra_data or {}).get("extra_pnginfo") or {}).get("workflow") or {}
    return wf.get("id") if isinstance(wf, dict) else None


def _measurement_path(directory, workflow):
    """The calibration file of a workflow id, or None for an id that is not a plain token: the id comes
    from the client and names a file. The file, or the temporary file it is written through, that is a
    link leading out of `directory` is a ValueError naming it, before either is read or written."""
    from ...libs.files import check_in_folder  # here, not at the top: this module loads at the pack's import

    if not isinstance(workflow, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", workflow):
        return None
    path = os.path.join(directory, f"{workflow}.json")
    check_in_folder((path, path + ".tmp"), directory, "Process Monitor: the measurement file")
    return path


PERFORMANCE_SOURCE = "BCNodes Process Monitor"


def _fold_peaks(run, sample):
    """A reading's RAM, device VRAM and torch-allocated VRAM folded into the run's maxima."""
    with run.peak_lock:
        run.ram_peak = max(run.ram_peak, sample.get("ram") or 0)
        for name, field in (("vram_device", "vram_device_peak"), ("vram", "vram_sampled_peak")):
            if sample.get(name) is not None:
                setattr(run, field, max(getattr(run, field) or 0, sample[name]))


def named(node):
    """A prompt node's class and title (the UI's, `_meta`; its class where it has none: a node another expanded into)."""
    return {"class_type": node.get("class_type"), "title": (node.get("_meta") or {}).get("title") or node.get("class_type")}


class Run:
    def __init__(self, prompt_id, extra_data, armed, log, hook_s):
        self.prompt_id = prompt_id
        self.workflow_id = workflow_id(extra_data)
        self.t0 = time.time()
        self.armed = armed
        self.log = log
        self.hook_s0 = hook_s
        self.sampler_s = 0.0
        self.snapshot_s = 0.0
        self.node = None
        self.class_type = None
        self.node_peak = 0
        # an armed run's node starts, counted: the sampler folds a reading into node_peak only when no node started
        # since it took it (the reading belongs to the node before); both under peak_lock
        self.node_seq = 0
        self.peak_lock = threading.Lock()
        self.vram_peak = 0  # torch's peak over the run, folded in before every per-node reset
        # the run's maxima of the readings (every tick, and each performance() call), under peak_lock
        self.ram_peak = 0
        self.vram_device_peak = None  # the device's use (NVML, cudaMemGetInfo); None where the device gives none
        self.vram_sampled_peak = None  # torch's allocated memory as read; stands in for its peak where it keeps none
        self.snapshot_done = False
        self.census_due = None  # the threshold's stack record, until the execution thread adds the census
        self.models_known = False  # ComfyUI's loaded models at the start are in the log
        self.cached_listed = False
        self.times_told = False  # the browsers were told the run started (_tell_start)
        self.pending = {}  # node id -> seconds of its PENDING execute calls
        self.node_times = {}  # node id -> its time as told to the browsers (_tell_times), in the order told: performance()
        self.prompt = None  # an armed run's workflow ({node id: {"class_type", "inputs"}}), copied at its first node
        self.measured = []  # an armed run's node and node_end records, as logged: its measurement, never read back


class NodeToken(TypedDict):
    """What node_start hands node_end for a node of an armed run: the run, the node's start record, the RAM peak
    window opened at its start (None where the kernel gives none) and ComfyUI's loaded models then."""
    run: Run
    record: dict
    window: Optional[memory_sources.PeakWindow]
    models: list[dict]


class Monitor:
    def __init__(self, directory, probe, platform=sys.platform):
        self.directory = directory
        self.probe = probe
        self.platform = platform
        self.session = uuid.uuid4().hex
        self.settings_path = os.path.join(directory, "settings.json")
        self.runs_dir = os.path.join(directory, "runs")
        self.measure_dir = os.path.join(directory, "measurements")
        self.settings = settings_mod.load(self.settings_path)
        self.ram = self.gpu = self.cpu = None
        self.hook = None
        self.hook_reason = None
        self.run = None
        self.armed_next = False
        self.exec_thread = None
        self.error = None
        self.last = None  # the newest reading, for the live route
        self.idle_sampler_s = 0.0
        self.node_cost = []  # the hook's seconds per node of finished armed runs (for Emulate)
        self._lock = threading.RLock()
        self._switch = threading.Lock()  # start() and stop(): the routes run them on pool threads
        self._thread = None
        self._stop = threading.Event()  # the running sampler's own stop event: start() makes one for each
        self._crash = self._find_crash()
        self._crash_told = False  # the crash's warning is logged once per session

    # -- switching -------------------------------------------------------------------------------

    @property
    def enabled(self):
        """A sampler runs: off when it was never started, was stopped, or died of an error."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def set_enabled(self, enabled):
        """Applies the toggle live and persists it."""
        if enabled != self.settings.enabled:
            self.settings = settings_mod.apply(self.settings, {"enabled": enabled})
            settings_mod.save(self.settings_path, self.settings)
        if enabled:
            self.start()
        else:
            self.stop()

    def start(self):
        """Starts a sampler, unless one runs; after a sampler died of an error, a new one."""
        with self._switch:
            if self.enabled:
                return
            self.ram = memory_sources.ram_source()
            self.gpu = memory_sources.gpu_source()
            self.cpu = memory_sources.cpu_source()
            module, self.hook_reason = find()
            if module is not None and self.hook is None:
                self.hook = Hook(module, self)
            if self.hook is not None:
                self.hook.install()
            self.error = None
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._loop, args=(self._stop,), name="bcnodes-process-monitor",
                                            daemon=True)
            self._thread.start()
            crash = self.crash_flag()
            if crash and not self._crash_told:
                self._crash_told = True
                logging.warning("[BCNodes] Process Monitor: the last run (prompt %s) ended without an end record; "
                                "see the monitor's Crash tab.", crash)

    def stop(self):
        """Removes the hook, then stops the sampler, which ends a running run on its way out (the end
        record reads torch's peak: a CUDA call the calling thread, a route's, must not make). A sampler
        still inside a tick after STOP_TIMEOUT_S stops when the tick ends."""
        with self._switch:
            if self._thread is None:
                return
            if self.hook is not None:
                self.hook.uninstall()
            self._stop.set()
            self._thread.join(timeout=STOP_TIMEOUT_S)
            self._thread = None

    def update_settings(self, changes):
        self.settings = settings_mod.apply(self.settings, {k: v for k, v in changes.items() if k != "enabled"})
        settings_mod.save(self.settings_path, self.settings)
        return self.settings

    def arm(self, armed=True):
        if armed and self.hook is None:
            raise RuntimeError(self.hook_message())
        self.armed_next = bool(armed)

    def hook_message(self):
        if self.hook is not None and self.hook.error:
            return self.hook.error
        if self.hook is None:
            return (f"per-node measurement needs ComfyUI {MIN_COMFYUI} or newer: {self.hook_reason or 'the monitor is off'}. "
                    "The live bars, Emulate and the black box work without it.")
        return None

    # -- the sampler thread ----------------------------------------------------------------------

    def _loop(self, stop):
        """The sampler thread's loop until `stop`, its own event, is set. A sampler that stop() gave up
        waiting for leaves the run and the hook to the sampler started since, if any."""
        status = "monitor turned off during the run"
        current = threading.current_thread()
        try:
            if self.gpu is not None:
                try:
                    self.gpu.enter_thread()  # before this thread's first CUDA read
                except Exception:
                    self.gpu = None  # no CUDA read is safe on this thread, not even the end record's
                    raise
            tick = 0
            while not stop.wait(PERIOD):
                t0 = time.thread_time()
                ended = self._tick(tick % LIVE_EVERY == 0)
                spent = time.thread_time() - t0 - ended  # a run it ended counted its own end work
                run = self.run
                if run is not None:
                    run.sampler_s += spent
                else:
                    self.idle_sampler_s += spent
                tick += 1
        except Exception as e:  # keep the workflow running; the status shows the error
            error = f"the sampler stopped after an error: {e!r}"
            logging.exception("[BCNodes] Process Monitor: %s", error)
            if self._thread is current:  # not a sampler stop() gave up waiting for
                self.error = error
                if self.hook is not None:
                    self.hook.uninstall()  # no run starts without the sampler that ends it
            status = f"monitor stopped during the run: {error}"  # the run did not crash, the monitor did
        with self._lock:
            if self.run is not None and self._thread in (None, current):  # its end record, written here: it reads torch's peak
                self._end_run(status, sampler=True)

    def _tick(self, live):
        """One tick of the sampler. Returns the seconds it spent ending a run: that run's own time, already
        in its end record."""
        running = self.probe.running()
        ended = 0.0
        with self._lock:
            if self.run is not None and (running is None or running[0] != self.run.prompt_id):
                ended = self._end_run(self.probe.status(self.run.prompt_id), sampler=True)
            if running is not None and self.run is None:
                self._start_run(*running)
            run = self.run
        if run is None or not (run.log or run.armed):
            if live or run is not None:  # a run's readings every tick: its peaks (performance)
                self.last = self._read()
                if run is not None:
                    _fold_peaks(run, self.last)
                if live:
                    self.probe.push(self._live(self.last))
            return ended
        sample = self._sample(run)
        if run.log is not None:
            run.log.write(sample)
            if not run.snapshot_done and sample.get("ram") and sample["ram"] >= self.settings.threshold * sample["ram_limit"]:
                self._snapshot(run, sample)
        if live:
            self.probe.push(self._live(sample))
        return ended

    def _ram_source(self):
        """The RAM source start() opened. The sampler and the hook, the only readers here, run after start(), and
        stop() keeps the source."""
        if self.ram is None:
            raise RuntimeError("Process Monitor: RAM read before start() opened the RAM source")
        return self.ram

    def _read(self):
        out = dict(self._ram_source().read())
        if self.cpu is not None:
            out.update(self.cpu.read())
        if self.gpu is not None:
            out.update(self.gpu.read())
        return out

    def _sample(self, run):
        seq = run.node_seq  # before the reading: a node that starts meanwhile does not get it
        sample = {"type": "sample", "t": time.time(), **self._read(),
                  "node": run.node or self.probe.last_node(), "class_type": run.class_type}
        stack = self._execution_stack()
        if stack:
            sample["line"], top = code_lines(stack)
            if top:
                sample["top"] = top
        if sample.get("ram") is not None:
            with run.peak_lock:
                if run.node_seq == seq:
                    run.node_peak = max(run.node_peak, sample["ram"])
        _fold_peaks(run, sample)
        self.last = sample
        return sample

    def _execution_stack(self):
        """The execution thread's stack as thread_stack gives it; () when no thread runs a prompt."""
        stack = thread_stack(self.exec_thread)
        if not stack:
            stacks = thread_stacks()
            self.exec_thread = find_execution_thread(stacks)
            stack = stacks.get(self.exec_thread, ())
        return stack

    def _live(self, sample):
        run = self.run
        return {**sample, "enabled": True, "armed": self.armed_next or bool(run and run.armed),
                "run": None if run is None else {"prompt_id": run.prompt_id, "node": sample.get("node") or run.node,
                                                 "class_type": run.class_type, "elapsed": time.time() - run.t0}}

    def _snapshot(self, run, sample):
        """Once per run, on the sampler thread: the execution thread's stack, its 40 innermost calls as
        traceback.format_stack prints them (thread_stack), a record written at once: the kill can be a
        fraction of a second away. The census of the live tensors is not taken here: it holds each
        tensor while it describes it, and a tensor the node drops meanwhile would be freed on this
        thread. The execution thread adds it when the running node ends (_census)."""
        run.snapshot_done = True
        stack = traceback.format_list([(filename, line, name, None)
                                       for filename, line, name in reversed(self._execution_stack()[:40])])
        stopped = False
        if self.settings.stop_at_threshold:
            try:
                import comfy.model_management as mm
                mm.interrupt_current_processing(True)
                stopped = True
            except ImportError:
                pass
        record = {"type": "snapshot", "t": time.time(), "ram": sample["ram"], "ram_limit": sample["ram_limit"],
                  "threshold": self.settings.threshold, "node": sample.get("node"), "class_type": sample.get("class_type"),
                  "line": sample.get("line"), "stack": stack, "stopped": stopped}
        run.log.write(record)
        run.census_due = record

    def _census(self, run, where):
        """On the execution thread, at a node boundary (no CUDA graph is captured there, and what the
        census frees it frees on the thread that owns it): the threshold's stack record again, with
        every live tensor of the process (tensor_census.census). Its time is the run's snapshot_s, not
        the hook's."""
        record, run.census_due = run.census_due, None
        t0 = time.perf_counter()
        run.log.write({**record, "census": census(), "scope": f"whole process, {where}", "t": time.time(),
                       "seconds": round(time.perf_counter() - t0, 3)})
        run.snapshot_s += time.perf_counter() - t0

    # -- runs ------------------------------------------------------------------------------------

    def _start_run(self, prompt_id, extra_data, models=None):
        """models: loaded_models(), read by the caller on the execution thread; None from the sampler
        thread, which never reads them: the run's first node start logs them then."""
        armed, self.armed_next = self.armed_next and self.hook is not None, False
        log = None
        if self.settings.black_box or armed:
            os.makedirs(self.runs_dir, exist_ok=True)
            blackbox.rotate(self.runs_dir, self.settings.keep_runs, self.session)
            log = blackbox.RunLog(blackbox.run_path(self.runs_dir, time.time(), prompt_id))
        run = Run(prompt_id, extra_data, armed, log, self.hook.seconds if self.hook else 0.0)
        run.models_known = models is not None
        self.run = run
        self.exec_thread = None
        if self.gpu is not None:
            self.gpu.reset_peak()
        if log is not None:
            ram = self._ram_source()
            log.write({"type": "start", "v": blackbox.FORMAT, "session": self.session, "prompt_id": prompt_id,
                       "workflow_id": run.workflow_id, "t": run.t0, "pid": os.getpid(), "platform": self.platform,
                       "ram_source": ram.describe(), "ram_limit": ram.limit, "oom_kills": ram.oom_kills(),
                       "container": ram.identity(),
                       "models_loaded": None if models is None else [{"name": m["name"], "bytes": m["bytes"]} for m in models],
                       "armed": armed, "threshold": self.settings.threshold})
        return run

    def _end_run(self, status, sampler=False):
        """On the sampler thread (`sampler`) or the execution thread only: _fold_vram_peak is a CUDA call.
        Its own work is the run's: timed on the calling thread's clock (the sampler's CPU time, or the
        hook's wall time) and added to the run's sampler or hook time in the end record, which is
        written even when keeping the measurement fails. Returns the seconds it took, for the caller not
        to count them again."""
        clock = time.thread_time if sampler else time.perf_counter
        t0 = clock()
        run, self.run = self.run, None
        if run is None:  # every caller checks under the lock that a run is open
            raise RuntimeError("Process Monitor: _end_run called with no run open")
        hook_s = (self.hook.seconds if self.hook else 0.0) - run.hook_s0 - run.snapshot_s  # the census ran inside the hook
        seconds = time.time() - run.t0
        if run.log is None:
            return clock() - t0
        try:
            if run.armed:
                self._keep_measurement(run, hook_s)
        finally:
            end = {"type": "end", "t": time.time(), "status": status, "seconds": round(seconds, 3)}
            if self._fold_vram_peak(run):
                end["vram_peak"] = run.vram_peak
            spent = clock() - t0
            if sampler:
                run.sampler_s += spent
            else:
                hook_s += spent
            end["monitor"] = {"hook_s": round(hook_s, 4), "sampler_s": round(run.sampler_s, 4),
                              "snapshot_s": round(run.snapshot_s, 4),
                              "total_s": round(hook_s + run.sampler_s + run.snapshot_s, 4)}
            run.log.finish(end)
        return clock() - t0

    def performance(self):
        """The running prompt's performance so far (PERFORMANCE's fields), or None when the monitor is off or no prompt
        runs. On the execution thread only (a node's function, as Save Image's): it reads the counters now and folds
        torch's peak, a CUDA call; a run the sampler has not seen start yet is started here, as the hook starts one."""
        if not self.enabled:
            return None
        running = self.probe.running()
        if running is None:
            return None
        run = self._ensure_run(*running)
        _fold_peaks(run, self._read())
        torch_peak = run.vram_peak if self._fold_vram_peak(run) else None
        with run.peak_lock:
            return {"elapsed_s": round(time.time() - run.t0, 3), "ram_peak_bytes": int(run.ram_peak),
                    "ram_limit_bytes": self._ram_source().limit, "vram_device_peak_bytes": run.vram_device_peak,
                    "vram_allocated_peak_bytes": torch_peak if torch_peak is not None else run.vram_sampled_peak,
                    "source": PERFORMANCE_SOURCE, "nodes": [dict(n) for n in run.node_times.values()]}

    def _fold_vram_peak(self, run):
        """Folds torch's peak since its last reset into the run's; False when the device keeps none (MPS)."""
        peak = self.gpu.peak().get("vram_peak") if self.gpu is not None else None
        if peak is None:
            return False
        run.vram_peak = max(run.vram_peak, peak)
        return True

    def _ensure_run(self, prompt_id, extra_data):
        """The run of the prompt whose node starts (on the execution thread, in the hook). A run of another
        prompt the sampler has not seen end yet is ended here: its end work is its own hook time, and
        the hook counts this whole node start, so the new run leaves it out."""
        with self._lock:
            ended = 0.0
            if self.run is not None and self.run.prompt_id != prompt_id:
                t0 = time.perf_counter()
                self._end_run(self.probe.status(self.run.prompt_id))
                ended = time.perf_counter() - t0
            if self.run is None:
                run = self._start_run(prompt_id, extra_data, loaded_models())
                run.hook_s0 += ended
            return self.run

    def _keep_measurement(self, run, hook_s):
        """The armed run's per-node records, per workflow, for Emulate's calibration: the records it logged,
        kept as it ran (run.measured), as the log has them."""
        starts, nodes = {}, []
        for r in json.loads(json.dumps(run.measured, default=str)):
            if r.get("type") == "node":
                starts[r["node"]] = r
            elif r.get("type") == "node_end":
                if "cache" in r and r["node"] in starts:  # the bytes the node added to the cache (a passed-on input adds none)
                    r["new_bytes"] = max(0, r["cache"] - starts[r["node"]]["cache"])
                nodes.append(r)
        if nodes:
            self.node_cost.append(hook_s / len(nodes))
        path = _measurement_path(self.measure_dir, run.workflow_id)
        if path is None or not nodes:
            return
        os.makedirs(self.measure_dir, exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"prompt_id": run.prompt_id, "t": run.t0, "prompt": run.prompt, "nodes": {r["node"]: r for r in nodes}}, f)
        os.replace(path + ".tmp", path)

    # -- the hook's recorder ---------------------------------------------------------------------

    def _tell_times(self, run, nodes):
        """Node times, for the browsers to draw on the nodes (web/js/node_times.js): the run's prompt and workflow
        ids, and [{"id": the node's id in the prompt, "node": its id as the frontend knows it (its display id: a node
        that another node expanded into shows on that node), "state": "executed" | "cached" | "failed", "seconds":
        the time it ran, None when served from the cache, "class_type", "title" (named)}]. A new prompt id tells the
        browsers to drop the last run's times. The run keeps each node's last (node_times, for performance()).
        On the execution thread, between two nodes: one small message, handed to the server's loop."""
        run.node_times.update((n["id"], n) for n in nodes)
        self.probe.push_times({"prompt_id": run.prompt_id, "workflow": run.workflow_id, "nodes": nodes})

    def _tell_start(self, run, call):
        """At the run's first node start: the run to the browsers, with the nodes the output cache serves (ComfyUI
        never calls execute for most of them: only an output node is served through it)."""
        run.times_told = True
        outputs = call.caches.outputs
        prompt = call.dynprompt.get_original_prompt()
        self._tell_times(run, [{"id": nid, "node": nid, **named(node), "state": "cached", "seconds": None}
                               for nid, node in prompt.items() if outputs.get_local(nid) is not None])

    def node_start(self, call) -> Optional[NodeToken]:
        run = self._ensure_run(call.prompt_id, call.extra_data)
        node = call.dynprompt.get_node(call.current_item)
        run.node, run.class_type = call.current_item, node["class_type"]
        self.exec_thread = threading.get_ident()
        if not run.times_told:
            self._tell_start(run, call)
        if run.log is None:
            return None
        if run.census_due is not None:
            self._census(run, f"before node {call.current_item} started")
        if run.armed and run.prompt is None:  # the workflow the measurement stands for (Emulate tells a change by it)
            run.prompt = json.loads(json.dumps({nid: {"class_type": n.get("class_type"), "inputs": n.get("inputs", {})}
                                                for nid, n in call.dynprompt.get_original_prompt().items()}))
        if run.armed and not run.cached_listed:
            run.cached_listed = True
            run.log.write({"type": "cached", "t": time.time(), "nodes": cached_nodes(call.dynprompt, call.caches.outputs)})
        ram = self._ram_source().read()["ram"]
        record = {"type": "node", "t": time.time(), "node": call.current_item,
                  "display": call.dynprompt.get_display_node_id(call.current_item), "class_type": node["class_type"],
                  "ram": ram, "pinned": pinned_bytes(), "cache": output_cache_bytes(call.caches.outputs),
                  "inputs": link_inputs(node, call.execution_list, call.current_item)}
        if not run.models_known:  # the sampler started the run
            run.models_known = True
            record["models_at_start"] = [{"name": m["name"], "bytes": m["bytes"]} for m in loaded_models()]
        run.log.write(record)
        if not run.armed:
            return None
        run.measured.append(record)
        if self.gpu is not None:
            self._fold_vram_peak(run)  # the reset below starts the node's peak: the run's keeps what came before
            self.gpu.reset_peak()
        with run.peak_lock:
            run.node_seq += 1
            run.node_peak = ram or 0
        return {"run": run, "record": record, "window": self._ram_source().open_peak_window(), "models": loaded_models()}

    def node_end(self, token: Optional[NodeToken], call, result, seconds):
        """After every node; token is node_start's (None when it measures nothing). A node's last call (not a PENDING
        one: it runs again later) tells the browsers its time, its PENDING calls' time added (_tell_times); an armed
        run also records it."""
        run = self.run if token is None else token["run"]
        if run is None:  # the monitor was turned off while the node ran
            return
        if run.census_due is not None:
            self._census(run, f"when node {call.current_item} ended")
        window = None if token is None else token["window"]
        state = getattr(result[0], "name", "FAILURE") if result else "FAILURE"
        uid = call.current_item
        if state == "PENDING":  # runs again later (lazy inputs, subgraph expansion, async): time adds up
            run.pending[uid] = run.pending.get(uid, 0.0) + seconds
            if window is not None:
                window.close()
            return
        seconds += run.pending.pop(uid, 0.0)
        executed = uid in call.executed
        cached = state == "SUCCESS" and not executed
        self._tell_times(run, [{"id": uid, "node": call.dynprompt.get_display_node_id(uid), **named(call.dynprompt.get_node(uid)),
                                "state": "cached" if cached else "executed" if state == "SUCCESS" else "failed",
                                "seconds": None if cached else round(seconds, 4)}])
        if token is None:
            return
        start = token["record"]
        record = {"type": "node_end", "t": time.time(), "node": uid, "display": start["display"],
                  "class_type": start["class_type"], "ram_start": start["ram"], "pinned_start": start["pinned"]}
        entry = call.caches.outputs.get_local(uid)
        nbytes, parts = sized(getattr(entry, "outputs", entry)) if entry is not None else (0, [])
        record.update(outputs=parts[:8], output_bytes=nbytes)
        if state == "SUCCESS" and not executed:
            record["state"] = "cached"  # from cache, not measured: no time, no peak
            if window is not None:
                window.close()
            run.log.write(record)
            run.measured.append(record)
            return
        ram_end = self._ram_source().read()["ram"]
        # ram_start, ram_end and the sampled ram are the RAM reading, page cache out; memory.peak also counts page cache
        # (files read meanwhile), so it is kept apart as ram_peak_raw
        record.update(state="executed" if state == "SUCCESS" else "failed", seconds=round(seconds, 4), ram_end=ram_end,
                      ram_peak=max(run.node_peak, ram_end or 0), peak_source=f"sampler maximum ({int(PERIOD * 1000)} ms)",
                      pinned_end=pinned_bytes(), cache=output_cache_bytes(call.caches.outputs))
        if window is not None:
            record["ram_peak_raw"] = window.close()
        if self.gpu is not None:
            record.update(self.gpu.peak())
            self._fold_vram_peak(run)
        after = loaded_models()
        before_ids = {m["id"] for m in token["models"]}
        after_ids = {m["id"] for m in after}
        record["models_loaded"] = [{"name": m["name"], "bytes": m["bytes"]} for m in after if m["id"] not in before_ids]
        record["models_unloaded"] = [{"name": m["name"], "bytes": m["bytes"]} for m in token["models"] if m["id"] not in after_ids]
        run.log.write(record)
        run.measured.append(record)

    # -- reports for the routes ------------------------------------------------------------------

    def _find_crash(self):
        """(path, prompt id) of the newest run of an earlier process when it ended without an end record
        (blackbox.latest_crash), else None. Never raises: it runs at the pack's import, and a runs folder
        it cannot list shows no crash, with the reason logged."""
        try:
            path = blackbox.latest_crash(self.runs_dir, self.session)
            start = blackbox.start_record(path) if path else None
        except OSError as e:
            logging.warning("[BCNodes] Process Monitor: the run logs in %s cannot be read (%s); no crash is shown.",
                            self.runs_dir, e)
            return None
        return (path, start.get("prompt_id")) if start else None

    def crash_flag(self):
        """The prompt id of the earlier process's run that ended without an end record, else None (read
        once: _find_crash)."""
        return self._crash[1] if self._crash else None

    def crash(self):
        """The Crash tab: blackbox.crash_report of that run, with the count of its log's damaged lines."""
        if self._crash is None:
            return None
        ram = self.ram or memory_sources.ram_source()
        log = blackbox.RunFile(self._crash[0])
        return {**blackbox.crash_report(log, ram.oom_kills(), ram.identity(), self.platform), "bad_lines": log.bad}

    def last_run(self):
        """The Last run tab: blackbox.run_report of the newest finished run, with the count of its log's
        damaged lines."""
        path = blackbox.latest_finished(self.runs_dir)
        if path is None:
            return None
        log = blackbox.RunFile(path)
        return {**blackbox.run_report(log), "bad_lines": log.bad}

    def measurement(self, workflow):
        path = _measurement_path(self.measure_dir, workflow)
        if path is None or not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def node_cost_s(self):
        """The hook's mean seconds per node over this session's armed runs, or None."""
        return sum(self.node_cost) / len(self.node_cost) if self.node_cost else None

    def emulate(self, prompt, workflow, env):
        from . import emulate as emulate_mod  # with its cost profiles: only an estimate needs them, not the startup

        ram = self.ram or memory_sources.ram_source()
        return emulate_mod.emulate(prompt, workflow, env, ram.limit, ram.read()["ram"], self.measurement(workflow.get("id")),
                                   self.node_cost_s(), memory_sources.cuda_device())

    def status(self):
        ram, run = self.ram, self.run  # read once: the sampler ends runs meanwhile
        return {
            "enabled": self.enabled, "settings": asdict(self.settings), "armed": self.armed_next,
            "hook": {"available": self.hook is not None and not self.hook.error, "message": self.hook_message(),
                     "min_version": MIN_COMFYUI},
            "sources": {"ram": ram.describe() if ram else None,
                        "vram": self.gpu.describe() if self.gpu is not None else "no CUDA or MPS device",
                        "cpu": self.cpu.describe() if self.cpu is not None else None},
            "gpu": self.gpu.info() if self.gpu is not None else None,
            "error": self.error, "crash": self.crash_flag(), "running": run.prompt_id if run else None,
            "idle_sampler_s": round(self.idle_sampler_s, 4),
            "node_cost_s": self.node_cost_s(),
        }
