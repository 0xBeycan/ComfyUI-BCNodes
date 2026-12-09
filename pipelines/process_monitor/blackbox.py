"""The black box: one JSON line per record, written as things happen, read back after the fact.

A RAM OOM is a SIGKILL: no except, finally or atexit runs, so nothing is written at the end. Every
record goes to the kernel the moment it exists (line-buffered, no fsync: data the kernel holds
survives a process kill; only a machine crash loses it). One file per run, named by its start time
so a name sort is a time sort; the last `keep` runs are kept.

A run whose file has no end record and was written by another process (another `session`) did
not end: crash_report explains it, with the cgroup's oom_kill counter as the confirmation when the
cgroup is still the one the run started in (its identity in the start record).

A log is read back line by line (RunFile), never whole: a long run's log is megabytes, and the reports
keep only what they show. A line that is not a record is skipped and counted, never raised on: the
crash check runs at the pack's import.
"""

import json
import os
import re
import threading
import time
from itertools import chain
from typing import TypedDict

FORMAT = 1
_SWAP_STEP = 512 * 1024 * 1024  # host swap growth that counts as "fell into swap"
_CURVE_POINTS = 150
_AT_LIMIT = 0.97  # a last sample at this fraction of the RAM limit or above was at the limit


class RunStart(TypedDict):
    type: str  # "start"
    v: int
    session: str
    prompt_id: str
    workflow_id: str
    t: float
    pid: int
    platform: str
    ram_source: str
    ram_limit: int
    oom_kills: int  # None outside a cgroup v2 / v1 with the counter
    container: str  # the cgroup's identity (memory_sources.CgroupMemory.identity), None outside one
    models_loaded: list  # None when the sampler thread started the run: the first node record has them
    armed: bool
    threshold: float


class Sample(TypedDict, total=False):
    type: str  # "sample"
    t: float
    ram: int
    ram_raw: int
    ram_limit: int
    swap: int
    vram: int
    vram_reserved: int
    vram_device: int
    vram_total: int
    gpu_util: int
    node: str
    class_type: str
    line: str  # the innermost frame outside the stdlib and site-packages: the node's own line
    top: str  # the innermost frame, when it is another one


class NodeStart(TypedDict):
    type: str  # "node"
    t: float
    node: str
    display: str
    class_type: str
    ram: int
    pinned: int  # RAM ComfyUI holds pinned for its models' weights (monitor.pinned_bytes); None without the counter
    cache: int  # bytes held by ComfyUI's output cache when the node starts
    inputs: list  # [{"name", "bytes", "count", "tensors": [tensor_census.describe(t) ...]}]
    models_at_start: list  # the run's first node, when the start record has no models_loaded (NotRequired)


class NodeEnd(TypedDict, total=False):
    type: str  # "node_end"
    t: float
    node: str
    display: str
    class_type: str
    state: str  # "executed", "cached" (not measured), "failed"
    seconds: float
    ram_start: int
    ram_end: int
    ram_peak: int  # the RAM reading's peak (as ram_start / ram_end, page cache out), the sampler's maximum
    peak_source: str
    ram_peak_raw: int  # cgroup memory.peak over the node, page cache included; absent without it
    pinned_start: int  # ComfyUI's pinned weights at the node's start and end: a model the node loaded grows it
    pinned_end: int
    vram_peak: int
    vram_reserved_peak: int
    outputs: list
    output_bytes: int
    cache: int
    models_loaded: list
    models_unloaded: list


class Snapshot(TypedDict, total=False):
    type: str  # "snapshot", twice: the stack at once (sampler thread), then the same record with census,
    # scope and seconds, taken by the execution thread when the running node ends (or the next starts)
    t: float
    ram: int
    ram_limit: int
    threshold: float
    node: str
    class_type: str
    line: str
    census: dict  # tensor_census.census(), the second record only
    stack: list
    seconds: float  # the second record only
    stopped: bool
    scope: str  # the census record: "whole process, when node N ended"; older logs: "execution thread locals"


class CachedNodes(TypedDict):
    type: str  # "cached", once per armed run, before its first node record
    t: float
    nodes: list  # [{"node", "class_type", "output_bytes"}] in the output cache when the run started


class RunEnd(TypedDict):
    type: str  # "end"
    t: float
    status: str
    seconds: float
    monitor: dict  # {"hook_s", "sampler_s", "snapshot_s", "total_s"}
    vram_peak: int  # torch's peak allocated over the run (CUDA); absent without one


class RunLog:
    """Appends records to one run file. Two threads write (the sampler and the hook on the execution
    thread), so a line is written under a lock, and the end record is the last line: it is written and
    the file closed under one hold of the lock (finish)."""

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        self._file = open(path, "a", encoding="utf-8", buffering=1)

    def write(self, record):
        """Writes one line; a line that arrives after close (the other thread ended the run between
        its read and its write) is dropped."""
        line = json.dumps(record, separators=(",", ":"), default=str) + "\n"
        with self._lock:
            if not self._file.closed:
                self._file.write(line)

    def close(self):
        with self._lock:
            self._file.close()

    def finish(self, record):
        """Writes the end record and closes the file: no line of the other thread lands after it."""
        line = json.dumps(record, separators=(",", ":"), default=str) + "\n"
        with self._lock:
            self._file.write(line)
            self._file.close()


def run_path(runs_dir, t, prompt_id):
    """The run file of a prompt in `runs_dir`: the time, then the prompt id's first 8 characters with any but a
    letter, digit, `-` or `_` as `_` (ComfyUI takes the id from the client's request, and it names a file). A link
    of that name that leads out of `runs_dir` is a ValueError naming it, before the file is opened."""
    from ...libs.files import check_in_folder  # here, not at the top: this module loads at the pack's import

    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(t)) + f"-{int(t * 1000) % 1000:03d}"
    path = os.path.join(runs_dir, f"{stamp}-{re.sub(r'[^A-Za-z0-9_-]', '_', prompt_id[:8])}.jsonl")
    check_in_folder((path,), runs_dir, "Process Monitor: the run file")
    return path


def run_files(runs_dir):
    """Run files, newest first."""
    try:
        names = [n for n in os.listdir(runs_dir) if n.endswith(".jsonl")]
    except FileNotFoundError:
        return []
    return [os.path.join(runs_dir, n) for n in sorted(names, reverse=True)]


def rotate(runs_dir, keep, session):
    """Deletes all but the newest keep - 1 runs, making room for the one about to start. An earlier session's
    crashed run (latest_crash for `session`, the running process) stays besides them: the crash report shows it for
    the whole session."""
    crash = latest_crash(runs_dir, session)
    for path in run_files(runs_dir)[max(keep - 1, 0):]:
        if path != crash:
            os.remove(path)


def _record(line):
    """The record a line holds (a JSON object), else None: a line cut by the kill, or damaged."""
    try:
        record = json.loads(line)
    except ValueError:
        return None
    return record if isinstance(record, dict) else None


class RunFile:
    """A run log's records, read line by line each time it is iterated. A line that is not a record is
    skipped: the last one silently (the kill cut it), any other counted in `bad` (a disk error, a log
    written over). A byte that is not UTF-8 is read as U+FFFD."""

    def __init__(self, path):
        self.path = path
        self.bad = 0

    def __iter__(self):
        self.bad = 0
        skipped = False  # the line before was not a record: damage, unless it was the last line
        with open(self.path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if skipped:
                    self.bad += 1
                    skipped = False
                if not line.strip():
                    continue
                record = _record(line)
                if record is None:
                    skipped = True
                else:
                    yield record


def read_records(path):
    """The file's records, as a list (RunFile)."""
    return list(RunFile(path))


def ended(records):
    return bool(records) and records[-1].get("type") == "end"


def _head_and_tail(path):
    """(start record or None, whether the last line is an end record), reading only the file's first
    line and its last 64 KB: a long run's log is megabytes. A file that cannot be read has neither."""
    try:
        with open(path, "rb") as f:
            first = f.readline()
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            tail = [line for line in f.read().split(b"\n") if line.strip()]
    except OSError:  # gone since the listing, or not readable
        return None, False
    last = _record(tail[-1]) if tail else None  # None: the last line was cut by the kill
    return _record(first), last is not None and last.get("type") == "end"


def start_record(path):
    """The run's start record (its first line), or None when that line is not a record."""
    return _head_and_tail(path)[0]


def latest_crash(runs_dir, session):
    """Path of the newest run of an earlier process (another session) when it has no end record, else
    None. This session's runs are passed over, so the crash stays visible for the whole session; a
    later run of an earlier session that ended means the crash is history. A file without a start
    record is passed over."""
    for path in run_files(runs_dir):
        start, last_is_end = _head_and_tail(path)
        if start is None or start.get("session") == session:
            continue
        return None if last_is_end else path
    return None


def latest_finished(runs_dir):
    """Path of the newest run with a start and an end record, or None."""
    for path in run_files(runs_dir):
        start, last_is_end = _head_and_tail(path)
        if start is not None and last_is_end:
            return path
    return None


def _curve(points, t0):
    """At most about _CURVE_POINTS of the samples' (t, ram), evenly spaced, t from the run's start."""
    step = max(1, len(points) // _CURVE_POINTS)
    return [[round(t - t0, 2), ram] for t, ram in points[::step]]


class _Swap:
    """'fell into swap' on a host without an OOM kill: where host swap first grew by _SWAP_STEP, fed one
    sample at a time."""

    def __init__(self):
        self.span = None  # (the first sample's swap, the highest)
        self.first = None  # the first sample _SWAP_STEP above the first one

    def add(self, sample):
        swap = sample.get("swap")
        if swap is None:
            return
        base, top = self.span or (swap, swap)
        self.span = (base, max(top, swap))
        if self.first is None and swap - base >= _SWAP_STEP:
            self.first = sample

    def note(self):
        s, span = self.first, self.span
        if s is None or span is None:
            return None
        grown = span[1] - span[0]
        return {"text": f"fell into swap: host swap grew by {grown / 2**30:.1f} GiB during the run, first at node "
                        f"{s.get('node')} ({s.get('class_type')}), line {s.get('line')}",
                "t": s["t"], "node": s.get("node"), "line": s.get("line"), "grown": grown}


def _cause(start, oom_kills_now, container_now, ram_last, platform):
    """The verdict from the cgroup's oom_kill counter, compared only within one cgroup: a recreated
    container (another identity) starts its counter again at 0."""
    before, container = start.get("oom_kills"), start.get("container")
    if platform == "darwin":
        return {"kind": "no_oom_kill", "text": "macOS does not OOM-kill: the process ended for another reason "
                "(crash, force quit, or a kill from outside). See the swap note for memory pressure."}
    if before is None or oom_kills_now is None:
        return {"kind": "unknown", "text": "no cgroup oom_kill counter to confirm an OOM kill (not in a memory-limited "
                "container, or the kernel does not expose it)"}
    if container is not None and container != container_now:
        text = "the container was recreated after this run, so the oom_kill counter cannot confirm or rule out an OOM kill"
        limit = start.get("ram_limit")
        if ram_last is not None and limit and ram_last >= _AT_LIMIT * limit:
            text += (f"; RAM was at the limit at the last sample ({ram_last / 2**30:.1f} of {limit / 2**30:.1f} GiB): "
                     "an OOM kill is likely")
        return {"kind": "recreated", "text": text}
    if oom_kills_now > before:
        return {"kind": "oom_kill", "text": f"OOM kill confirmed: the cgroup's oom_kill counter went from {before} to "
                f"{oom_kills_now}"}
    if oom_kills_now == before and container is not None:
        return {"kind": "not_oom", "text": f"not an OOM kill of this cgroup (oom_kill unchanged at {before}): another "
                "crash, a kill from outside, or the host's own OOM killer"}
    if oom_kills_now == before:
        return {"kind": "unknown", "text": f"cannot confirm: the oom_kill counter is unchanged at {before}, but this run's "
                "log has no container identity, and a container recreated since starts its counter again at 0"}
    return {"kind": "unknown", "text": f"cannot confirm: the oom_kill counter is lower than at the run's start "
            f"({oom_kills_now} < {before}), so the container was recreated"}


def crash_report(records, oom_kills_now, container_now, platform):
    """Why the run of `records` (no end record) died: cause, node, line, RAM at node start, the growth
    curve, the tensors alive at the threshold snapshot and the cache total. oom_kills_now and
    container_now are the RAM source's counter and identity now. `records` is read once, in order (a
    RunFile streams them): of the samples only their (t, ram), the last one and the swap note's are kept."""
    records = iter(records)
    start = next(records)
    last, node, snapshot, t_last = {}, None, None, start["t"]
    points, swap = [], _Swap()  # (t, ram) of every sample
    for r in chain((start,), records):
        t_last = r.get("t", start["t"])
        kind = r.get("type")
        if kind == "sample":
            last = r
            points.append((r["t"], r.get("ram")))
            swap.add(r)
        elif kind == "node":
            node = r
        elif kind == "snapshot":
            snapshot = r
    recent = [(t, ram) for t, ram in points if t >= t_last - 3.0 and ram is not None]
    growth = None
    if len(recent) >= 2 and recent[-1][0] > recent[0][0]:
        growth = (recent[-1][1] - recent[0][1]) / (recent[-1][0] - recent[0][0])
    return {
        "prompt_id": start["prompt_id"], "workflow_id": start.get("workflow_id"), "started": start["t"],
        "ran_s": round(t_last - start["t"], 2), "cause": _cause(start, oom_kills_now, container_now, last.get("ram"), platform),
        "ram_source": start.get("ram_source"), "ram_limit": start.get("ram_limit"),
        "node": last.get("node") or (node or {}).get("node"), "class_type": last.get("class_type") or (node or {}).get("class_type"),
        "line": last.get("line"), "top": last.get("top"), "ram_last": last.get("ram"),
        "node_start": node, "cache": (node or {}).get("cache"), "growth_per_s": growth,
        "curve": _curve(points, start["t"]), "snapshot": snapshot,
        "swap": swap.note(), "samples": len(points),
    }


def _timeline(start, node_starts, end):
    """The black box's node starts with how long each ran: until the next node starts, the last one
    until the run ends (the executor runs one node at a time)."""
    ends = [r["t"] for r in node_starts[1:]] + [end["t"] if end.get("type") == "end" else None]
    return [{k: r.get(k) for k in ("node", "display", "class_type", "ram", "cache")}
            | {"at": round(r["t"] - start["t"], 2), "seconds": None if t is None else round(t - r["t"], 2)}
            for r, t in zip(node_starts, ends)]


def _node_rows(ends, cached):
    """The armed run's node_end records, preceded by the nodes that were in the cache when it started
    and never ran (ComfyUI does not call execute for them; `cached`, its cached records): "from cache,
    not measured", never 0."""
    seen = {r["node"] for r in ends}
    listed = [n for r in cached for n in r["nodes"] if n["node"] not in seen]
    return [{"type": "node_end", "node": n["node"], "display": n["node"], "class_type": n["class_type"], "state": "cached",
             "output_bytes": n["output_bytes"], "outputs": []} for n in listed] + ends


def _models_at_start(start, node_starts):
    """ComfyUI's loaded models when the run started, or None when they were not read: the start record's,
    else the first node record's (the sampler thread started the run and never reads them)."""
    if start.get("models_loaded") is not None:
        return start["models_loaded"]
    return next((r["models_at_start"] for r in node_starts if "models_at_start" in r), None)


def _peak(peak, value):
    return value if peak is None or (value is not None and value > peak) else peak


def run_report(records):
    """The Last run tab: status, the monitor's own time, peaks, and the per-node table of an armed run
    (or the node timeline the hook recorded). `records` is read once, in order (a RunFile streams them):
    of the samples only their peaks and the swap note are kept."""
    records = iter(records)
    start = end = next(records)
    ram_peak = vram_peak = device_peak = snapshot = None
    kept = {"node": [], "node_end": [], "cached": []}
    swap = _Swap()
    for r in chain((start,), records):
        end = r
        kind = r.get("type")
        if kind == "sample":
            ram_peak, vram_peak = _peak(ram_peak, r.get("ram")), _peak(vram_peak, r.get("vram"))
            device_peak = _peak(device_peak, r.get("vram_device"))
            swap.add(r)
        elif kind == "snapshot":
            snapshot = r
        elif kind in kept:
            kept[kind].append(r)
    loaded = _models_at_start(start, kept["node"])
    if loaded is None:
        profile = "models loaded at the start: not read (no node ran through the monitor's hook)"
    elif loaded:
        profile = (f"repeat run: {len(loaded)} model(s) were already loaded at the start "
                   f"({', '.join(m['name'] for m in loaded)}); a first run loads them and differs")
    else:
        profile = "first run: no model was loaded at the start"
    seconds = end.get("seconds") or 0.0
    monitor = end.get("monitor") or {}
    return {
        "prompt_id": start["prompt_id"], "workflow_id": start.get("workflow_id"), "started": start["t"],
        "status": end.get("status"), "seconds": seconds, "monitor": monitor,
        "overhead_pct": 100.0 * monitor.get("total_s", 0.0) / seconds if seconds else None,
        "armed": start.get("armed", False), "profile": profile,
        "ram_source": start.get("ram_source"), "ram_limit": start.get("ram_limit"),
        "ram_peak": ram_peak,
        # torch's own peak over the run where it keeps one (CUDA), else the sampled maximum (MPS, older logs)
        "vram_peak": _peak(vram_peak, end.get("vram_peak")),
        "vram_device_peak": device_peak,
        "nodes": _node_rows(kept["node_end"], kept["cached"]),
        "timeline": _timeline(start, kept["node"], end),
        "snapshot": snapshot,
        "swap": swap.note() if start.get("platform") == "darwin" else None,
    }
