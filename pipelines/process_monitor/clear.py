"""Full clear: the process's RAM and VRAM back to where they were right after ComfyUI started,
without a restart, measured against a reading taken at startup (the baseline).

The steps, in order, each measured on its own (a reading before and after it):

  comfyui_free  ComfyUI's own free, what POST /free with unload_models and free_memory asks for, run
                by its prompt worker and waited for: every model unloaded and dropped from model
                management, the executor's caches (every node output and node object of the earlier
                prompts) replaced by empty ones, then its gc.collect and empty_cache.
  pack_models   every hook in `bc_full_clear_hooks` on ComfyUI's server: each pack that keeps models
                between runs outside ComfyUI's caches (which its free cannot drop) registers one that
                drops them and returns {model name: bytes}. This pack's (release_pack_models: BiRefNet,
                Depth Anything V2 and 3, SAM 3, the Wan 2.1 latent upscaler, Kandinsky ImageSR's transformer
                and VAE, and the model every LM backend holds, Qwen LM's) is one of them. Each model loads again on its node's next run. A hook that raises is reported
                by name; the clear goes on.
  garbage       gc.collect(): what only reference cycles kept after the steps above.
  torch_caches  ComfyUI's cast buffers (the VRAM it keeps for weights cast on the fly), the free blocks
                of torch's caching allocator (CUDA or MPS, through ComfyUI's soft_empty_cache) and
                torch's pinned host cache.
  malloc_trim   glibc keeps freed blocks in its arenas for reuse (one arena per thread: ComfyUI's
                prompt worker is a thread); malloc_trim(0) gives every whole free page back. Linux with
                glibc only.

ComfyUI's free runs on its prompt worker, so the queue is open until it ends; everything else runs
with the prompt queue held (its lock, which the worker's q.get needs to take a prompt) and empty: the
readings, the model list, the steps after the free and the census. The clear runs on a route's thread,
and no prompt may run while that thread makes a CUDA call (a counter read during the prompt's CUDA
graph capture aborts the process) or holds a model or tensor the prompt could drop (it would be freed
on the clear's thread), and no prompt may start while ComfyUI's cast buffers and torch's caches are
reset, which ComfyUI itself does only between nodes on its worker. A POST /prompt meanwhile waits
until the steps end (seconds).

Before malloc_trim, with the queue still held, one census of the live tensors (libs/tensor_census.census):
what something still references after the clear; the trim then gives back what the census itself
allocated and freed. What a restart would free and the clear cannot: memory held by another pack's own
cache (it shows in the census), libraries and kernels loaded during the run (the CUDA context grows on
first use). Page cache (files read or mapped, the cgroup's `file`) is reported, not dropped: the
kernel reclaims it under pressure, and a restart of the process does not free it either.

The probe is the node layer's adapter over ComfyUI's server: busy() -> message or None,
request_free(), free_done() -> bool, hold() -> the prompt queue's lock (a context manager, re-entrant:
busy() works while it is held), full_clear_hooks() -> [(name, hook)].
"""

import gc
import logging
import threading
import time
from contextlib import contextmanager
from typing import TypedDict

import torch

from ...libs import memory_sources
from ...libs.tensor_census import census
from .monitor import loaded_models

FREE_TIMEOUT_S = 300.0  # ComfyUI's free offloads every loaded model: a big one takes a while
POLL_S = 0.05
# the counters of a reading a step can free
COUNTERS = ("ram", "ram_own", "rss", "rss_anon", "rss_file", "uss", "malloc_free", "pinned_cache", "comfy_pinned",
            "vram", "vram_reserved", "vram_device")


class Busy(RuntimeError):
    """The clear was refused: a prompt runs or waits in the queue, or another clear runs."""


class Step(TypedDict):
    name: str
    text: str  # what the step does
    found: str  # what it found to free
    seconds: float
    freed: dict  # counter -> bytes, the reading before the step minus the one after (negative: grew)
    detail: list  # pack_models: a HookResult per hook; [] for the other steps


class HookResult(TypedDict):
    hook: str  # the pack and the function
    freed: dict  # model name -> bytes of the weights it dropped, as the hook reports them
    error: str | None


class Report(TypedDict):
    baseline: dict | None  # the reading at startup; None when the server's startup was not seen
    before: dict
    after: dict
    steps: list  # [Step]
    remaining: dict  # the census of the live tensors after the clear


def _gb(n):
    return f"{n / 2 ** 30:.2f} GiB"


def reading(ram, gpu):
    """Everything the clear compares, in bytes: the monitor's RAM and VRAM (what the bars show: the
    memory the kernel cannot take back, memory_sources) and what the RAM is made of (the
    process's own memory and its mapped files, the cgroup's anon / file split, glibc's free blocks,
    pinned host memory). None where this system has no such counter.

    "ram_own" is ComfyUI's own share of "ram": in a container "ram" is the cgroup's, every process in it and the
    kernel's memory for them, so another process that grows or shrinks moves it; ComfyUI's own is its process's
    RssAnon + RssShmem, the same measure without the others. Outside a container "ram" is the process's already."""
    import comfy.model_management as mm

    out = {"t": time.time(), **ram.read(), **memory_sources.process_memory(),
           "cgroup": ram.breakdown() if ram.kind == "cgroup" else None}
    anon, shmem = out.get("rss_anon"), out.get("rss_shmem")
    out["ram_own"] = anon + shmem if anon is not None and shmem is not None else (
        out.get("ram") if ram.kind == "process" else None)
    lib = memory_sources.glibc()
    out["malloc_free"] = lib.free_bytes() if lib is not None else None
    out["comfy_pinned"] = getattr(mm, "TOTAL_PINNED_MEMORY", None)  # host memory ComfyUI pinned for its models
    if gpu is not None:
        out.update(gpu.read())
        out["pinned_cache"] = gpu.pinned_cache()
    return out


def _comfyui_free(clear):
    with clear.probe.hold():  # loaded_models() holds each patcher for a moment: no prompt may run then
        message = clear.probe.busy()
        if message:
            raise Busy(message)
        models = loaded_models()
    clear.probe.request_free()
    deadline = time.monotonic() + clear.free_timeout
    while not clear.probe.free_done():
        message = clear.probe.busy()
        if message:
            raise Busy(f"a prompt started during the full clear: ComfyUI frees after it ends. {message}")
        if time.monotonic() > deadline:
            raise RuntimeError(f"ComfyUI's prompt worker did not finish its free within {clear.free_timeout:.0f} s; "
                               "look at the server log, then clear again.")
        time.sleep(POLL_S)
    if not models:
        return "no model was loaded", []
    return f"{len(models)} model(s) unloaded: " + ", ".join(f"{m['name']} ({_gb(m['bytes'])} on the device)" for m in models), []


def release_pack_models():
    """This pack's full-clear hook: drops the models its loaders keep in the model center (BiRefNet, Depth Anything
    V2 and 3, SAM 3, the Wan 2.1 latent upscaler, Kandinsky ImageSR's transformer and VAE, SesquiLSR's upscaler, the
    pose detector and the pose models) and unloads every registered LM backend (models/common/registry.py LM_BACKEND: the
    LM nodes' model file and LoRA clone); {model name: bytes of its weights}."""
    from ...models.birefnet import loader as birefnet
    from ...models.common import registry
    from ...models.common.registry import LM_BACKEND
    from ...models.depth_anything_3 import loader as depth_anything_3
    from ...models.depth_anything_v2 import loader as depth_anything_v2
    from ...models.kandinsky_imagesr import loader as kandinsky_imagesr
    from ...models.pose import loader as pose
    from ...models.sam3 import loader as sam3
    from ...models.wan_latent_upscale import loader as wan_latent_upscale
    from ...models.sesqui_lsr import loader as sesqui_lsr

    freed = {**birefnet.unload(), **depth_anything_v2.unload(), **depth_anything_3.unload(), **sam3.unload(),
             **wan_latent_upscale.unload(), **kandinsky_imagesr.unload(), **sesqui_lsr.unload(), **pose.unload()}
    for name in registry.names(LM_BACKEND):
        freed.update(registry.get(LM_BACKEND, name).unload())
    return freed


def _call_hook(name, hook):
    try:
        freed = hook()
        if not isinstance(freed, dict):
            raise TypeError(f"returned {type(freed).__name__}, expected a dict of model name -> bytes")
        return HookResult(hook=name, freed={str(k): int(v) for k, v in freed.items()}, error=None)
    except Exception as e:  # another pack's hook: report it, never fail the clear
        logging.exception("[BCNodes] Process Monitor: the full-clear hook %s failed", name)
        return HookResult(hook=name, freed={}, error=f"{type(e).__name__}: {e}")


def _pack_models(clear):
    rows = [_call_hook(name, hook) for name, hook in clear.probe.full_clear_hooks()]
    if not rows:
        return "no pack registered a hook", rows

    def text(r):
        if r["error"]:
            return f"{r['hook']}: failed ({r['error']})"
        return f"{r['hook']}: " + (", ".join(f"{m} {_gb(b)}" for m, b in r["freed"].items()) or "nothing loaded")

    return "; ".join(text(r) for r in rows), rows


def _garbage(clear):
    return f"{gc.collect()} unreachable objects collected", []


def _torch_caches(clear):
    import comfy.model_management as mm

    found = []
    cuda = torch.cuda.is_available() and torch.cuda.is_initialized()
    if cuda:
        found.append(f"the CUDA allocator kept {_gb(torch.cuda.memory_reserved() - torch.cuda.memory_allocated())} unused")
    if hasattr(mm, "reset_cast_buffers"):  # newer ComfyUI
        held = sum(t.nbytes for t in list(getattr(mm, "STREAM_CAST_BUFFERS", {}).values())) + \
            sum(b.size() for b in list(getattr(mm, "STREAM_AIMDO_CAST_BUFFERS", {}).values()))  # VRAMBuffer: committed bytes
        mm.reset_cast_buffers()  # ends with soft_empty_cache
        found.append(f"ComfyUI's cast buffers held {_gb(held)}")
    else:
        mm.soft_empty_cache()  # CUDA empty_cache and ipc_collect, MPS empty_cache; nothing on the CPU
    if cuda:
        empty_host = getattr(getattr(torch, "accelerator", None), "empty_host_cache", None) or getattr(torch._C, "_host_emptyCache", None)
        if empty_host is not None:
            empty_host()
            found.append("torch's pinned host cache emptied")
    return "; ".join(found) or "no GPU cache on this device", []


def _malloc_trim(clear):
    lib = memory_sources.glibc()
    if lib is None:
        return "not glibc (macOS, musl): nothing to trim", []
    held = lib.free_bytes()
    released = lib.trim()
    return (f"glibc held {_gb(held)} in free blocks" if held is not None else "glibc older than 2.33: free blocks not counted") + \
        ("; pages released" if released else "; nothing to release"), []


STEPS = (
    ("comfyui_free", "ComfyUI's own free (POST /free): every model unloaded, every cached node output dropped", _comfyui_free),
    ("pack_models", "the packs' own model caches dropped (their bc_full_clear_hooks); they load again when needed", _pack_models),
    ("garbage", "Python's garbage collector: objects only reference cycles kept", _garbage),
    ("torch_caches", "ComfyUI's cast buffers, the GPU allocator's cache and torch's pinned host cache emptied", _torch_caches),
    ("malloc_trim", "glibc's malloc_trim(0): freed memory its arenas keep for reuse goes back to the system", _malloc_trim),
)


def _freed(before, after):
    return {k: before[k] - after[k] for k in COUNTERS if before.get(k) is not None and after.get(k) is not None}


class FullClear:
    """The full clear and its baseline. `sources()` -> (RAM source, GPU source or None): the monitor's
    own when it runs, else fresh ones (the clear works with the monitor off)."""

    def __init__(self, probe, sources, free_timeout=FREE_TIMEOUT_S):
        self.probe = probe
        self.sources = sources
        self.free_timeout = free_timeout
        self.baseline = None
        self._lock = threading.Lock()

    def record_baseline(self):
        """The reading right after ComfyUI started: its custom nodes loaded, no prompt run yet (none is
        read while a prompt runs or waits: a pack loaded late)."""
        with self.probe.hold():
            if self.probe.busy() is None:
                self.baseline = reading(*self.sources())

    def run(self):
        """-> Report. Raises Busy (nothing done) while a prompt runs or waits, or another clear runs; Busy
        after ComfyUI's free when a prompt was queued before the queue was held."""
        message = self.probe.busy()
        if message:
            raise Busy(message)
        with self.excluded():
            ram, gpu = self.sources()
            with self.probe.hold():
                message = self.probe.busy()
                if message:
                    raise Busy(message)
                before = reading(ram, gpu)
            steps, last = [], before

            def measured(name, text, t0, found, detail):
                nonlocal last
                now = reading(ram, gpu)
                steps.append(Step(name=name, text=text, found=found, seconds=round(time.perf_counter() - t0, 3),
                                  freed=_freed(last, now), detail=detail))
                last = now

            (name, text, fn), *rest, trim = STEPS
            t0 = time.perf_counter()
            found, detail = fn(self)  # ComfyUI's free, on its worker: the queue open
            with self.probe.hold():  # the worker cannot take a prompt until the last step ends
                message = self.probe.busy()
                if message:
                    raise Busy(f"a prompt was queued during ComfyUI's free; the clear stopped after it. {message}")
                measured(name, text, t0, found, detail)
                for name, text, fn in rest:
                    t0 = time.perf_counter()
                    measured(name, text, t0, *fn(self))
                remaining = census(top=12)  # before the trim: what it allocates and frees goes back with the rest
                name, text, fn = trim
                t0 = time.perf_counter()
                measured(name, text, t0, *fn(self))
            return Report(baseline=self.baseline, before=before, after=last, steps=steps, remaining=remaining)

    @contextmanager
    def excluded(self):
        """No full clear runs while it is held (the restart holds it); Busy, without waiting, while one runs."""
        if not self._lock.acquire(blocking=False):
            raise Busy("a full clear is already running; wait for its report.")
        try:
            yield
        finally:
            self._lock.release()
