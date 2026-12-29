"""RAM, VRAM, CPU and GPU readers for the Process Monitor.

RAM comes from the container's cgroup when one limits this process at or below the RAM the
process sees (v2 `memory.current` / `memory.max` / `memory.peak` / `memory.events`, or the v1 files of
the same counters), otherwise from the process's own memory (on Linux RssAnon + RssShmem, without
the file pages of the RSS; the RSS through psutil elsewhere). Host RAM is never used inside a
container: it hides the limit the kernel kills at. A cgroup's identity (boot id, the inode of its
directory) tells whether its oom_kill counter is the one a run started with.

The RAM reading ("ram") is the memory the kernel cannot take back: in a cgroup its usage minus the page
cache, shared memory (tmpfs, which the page cache's figure counts) added back, that is anon + kernel +
shmem; in the process reading on Linux RssAnon + RssShmem. Page cache, active or inactive, is reclaimed
before an OOM kill, so files read or mapped (model weights) do not move it.

VRAM comes from torch's allocator counters (CUDA, or MPS on Apple silicon); NVML adds the
device-wide use (every process) and the GPU load through `pynvml` (nvidia-ml-py, a dependency of the
pack), while it starts and answers: a read it fails drops it for cudaMemGetInfo, with one warning.

CPU comes from the cgroup at the mount root on Linux (in a container the container, on a host the machine)
against its CPU quota, else from the machine's CPU time (psutil). NVML also gives the GPU's power draw, its power
limit and the card's default, and its clock; the GPU's name picks NVIDIA's published figures (gpu_specs).

Every read is a counter: a few bytes from a cgroup file or an allocator statistic, never a tensor.
psutil and pynvml are imported inside the functions that use them. The cgroup root and
/proc/self/cgroup are arguments, so tests run against fake trees.

The full clear reads more: what the RAM is made of (the cgroup's memory.stat, the process's
/proc/self/status), the free memory glibc's malloc keeps (`Glibc`) and torch's pinned host cache.
"""

import ctypes
import logging
import os
import re
import sys
import time
import weakref

import torch

CGROUP_ROOT = "/sys/fs/cgroup"
PROC_SELF_CGROUP = "/proc/self/cgroup"
PROC_SELF_STATUS = "/proc/self/status"
BOOT_ID = "/proc/sys/kernel/random/boot_id"
CU_STREAM_CAPTURE_MODE_RELAXED = 2  # CUstreamCaptureMode (cuda.h)
NVML_CLOCK_SM, NVML_CLOCK_MEM = 1, 2  # nvmlClockType_t (nvml.h)

# The same counters under cgroup v2 and v1. v1's oom_kill line lives in memory.oom_control
# (kernel 4.13+).
_FILES = {
    2: {"usage": "memory.current", "limit": "memory.max", "peak": "memory.peak", "stat": "memory.stat",
        "events": "memory.events"},
    1: {"usage": "memory.usage_in_bytes", "limit": "memory.limit_in_bytes", "peak": "memory.max_usage_in_bytes",
        "stat": "memory.stat", "events": "memory.oom_control"},
}
# What the cgroup's memory is made of, by its memory.stat keys: anon (the processes' own memory),
# file (page cache: files read or mapped), its active and inactive halves, shmem (tmpfs, shared memory).
_STAT = {
    2: {"anon": "anon", "file": "file", "active_file": "active_file", "inactive_file": "inactive_file", "shmem": "shmem"},
    1: {"anon": "total_rss", "file": "total_cache", "active_file": "total_active_file",
        "inactive_file": "total_inactive_file", "shmem": "total_shmem"},
}


def _read(path):
    try:
        with open(path, encoding="ascii") as f:
            return f.read()
    except (OSError, ValueError):
        return None


def _int(path):
    """The file's integer, or None when it is missing or not a number ("max" = no limit)."""
    raw = _read(path)
    try:
        return int(raw.strip()) if raw is not None else None
    except ValueError:
        return None


def _keyed(text):
    """{key: int} of `key value` lines (memory.stat, memory.events, memory.oom_control)."""
    out = {}
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def _candidates(root, proc_self_cgroup):
    """(directory, version) of this process's cgroups, innermost first, then their parents up to the
    mount root. Inside a container the mount root is the container's own cgroup."""
    found = []
    for line in (_read(proc_self_cgroup) or "").splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        if parts[1] == "":
            base, version = root, 2
        elif "memory" in parts[1].split(","):
            base, version = os.path.join(root, "memory"), 1
        else:
            continue
        rel = [p for p in parts[2].split("/") if p]
        for depth in range(len(rel), -1, -1):
            entry = (os.path.join(base, *rel[:depth]), version)
            if entry not in found:
                found.append(entry)
    return found


class CgroupMemory:
    """The tightest memory-limited cgroup of this process."""

    kind = "cgroup"

    def __init__(self, directory, version, limit):
        self.directory, self.version, self.limit = directory, version, limit
        self._files = {k: os.path.join(directory, v) for k, v in _FILES[version].items()}
        # memory.stat's page cache and shmem lines, found without parsing the ~50 lines around them (read 10 times a
        # second); a line such as file_mapped or shmem_thp is another key
        self._cache_keys = tuple(re.compile(rf"^{_STAT[version][name]}[ \t]+(\d+)[ \t]*$", re.MULTILINE)
                                 for name in ("file", "shmem"))

    def describe(self):
        return f"cgroup v{self.version} at {self.directory}"

    def read(self):
        """{"ram": the memory the kernel cannot take back: usage minus the page cache (memory.stat's file, v1's
        total_cache), plus the shared memory that figure counts (shmem: tmpfs, which reclaim cannot drop), "ram_raw": usage
        with every cache, "ram_limit"}. A key memory.stat lacks counts 0."""
        usage = _int(self._files["usage"])
        stat = _read(self._files["stat"]) or ""
        cache, shmem = (int(found[1]) if found else 0 for found in (key.search(stat) for key in self._cache_keys))
        return {"ram": None if usage is None else max(0, usage - cache + shmem), "ram_raw": usage, "ram_limit": self.limit}

    def breakdown(self):
        """{"anon", "file", "active_file", "inactive_file", "shmem"} in bytes from memory.stat (None for a
        key the kernel does not write). anon is the processes' own memory; file is page cache, which the
        kernel reclaims under pressure and which a restart of the process does not free."""
        stat = _keyed(_read(self._files["stat"]))
        return {name: stat.get(key) for name, key in _STAT[self.version].items()}

    def oom_kills(self):
        return _keyed(_read(self._files["events"])).get("oom_kill")

    def identity(self, boot_id=BOOT_ID):
        """Which cgroup the oom_kill counter belongs to: the boot's id and the inode of the cgroup's
        directory. The kernel gives each cgroup it creates a new inode, so a container recreated (after an
        OOM kill, a pod restart) has another one, and its counter starts again at 0; a process restarted
        inside the same container keeps it. The boot id tells two boots apart."""
        return f"{(_read(boot_id) or '').strip()}:{os.stat(self.directory).st_ino}"

    def open_peak_window(self):
        """A PeakWindow over memory.peak reset to the current usage, or None when the kernel does not
        allow a per-reader reset (cgroup v1, kernels before 6.12, a read-only cgroup mount)."""
        if self.version != 2:
            return None
        try:
            fd = os.open(self._files["peak"], os.O_RDWR)
        except OSError:
            return None
        try:
            os.write(fd, b"reset\n")
        except OSError:
            os.close(fd)
            return None
        return PeakWindow(fd)


class PeakWindow:
    """memory.peak as seen through one file descriptor: the peak since that descriptor's reset. The descriptor
    belongs to the object: close() closes it, and so does dropping a window nobody closed (a node whose end the
    monitor never saw: it was turned off while the node ran, or its end record failed), so none is left open."""

    def __init__(self, fd):
        self.fd = fd
        self._release = weakref.finalize(self, os.close, fd)

    def close(self):
        """The peak in bytes since the reset; closes the descriptor."""
        try:
            os.lseek(self.fd, 0, os.SEEK_SET)
            return int(os.read(self.fd, 64).strip())
        except (OSError, ValueError):
            return None
        finally:
            self._release()


def find_cgroup(host_total, root=CGROUP_ROOT, proc_self_cgroup=PROC_SELF_CGROUP):
    """The cgroup whose memory limit is the tightest one at or below host_total (the RAM /proc/meminfo
    shows), or None (no container, no limit, or not Linux when the default paths are used). A
    container's /proc/meminfo can be its own (LXCFS, as on RunPod: MemTotal is the cgroup's limit), so
    the limit that binds can equal host_total; v1's "unlimited" is far above it."""
    best = None
    for directory, version in _candidates(root, proc_self_cgroup):
        limit = _int(os.path.join(directory, _FILES[version]["limit"]))
        if limit is not None and 0 < limit <= host_total and (best is None or limit < best.limit):
            best = CgroupMemory(directory, version, limit)
    return best


class ProcessMemory:
    """The process's own memory against the host's RAM (no container limit applies)."""

    kind = "process"
    version = None

    def __init__(self, proc_self_status=PROC_SELF_STATUS):
        import psutil

        self._psutil = psutil
        self._process = psutil.Process()
        self.limit = psutil.virtual_memory().total
        self._status = proc_self_status if os.path.isfile(proc_self_status) else None  # Linux

    def describe(self):
        own = "RssAnon + RssShmem (/proc/self/status)" if self._status else "RSS (psutil)"
        return f"process {own}, no container memory limit found"

    def read(self):
        """{"ram", "ram_limit": host RAM, "swap": host swap in use}, on Linux also "ram_raw" (the whole
        RSS). "ram" is on Linux RssAnon + RssShmem: the RSS without RssFile, the pages mapped from files
        (weights read through mmap), which are page cache the kernel takes back under pressure, so RAM is
        not short when they grow. macOS and Windows have no split: the RSS. macOS has no OOM kill: a run
        past the RAM limit falls into swap, so swap is part of the reading."""
        out = {"ram_limit": self.limit, "swap": self._psutil.swap_memory().used}
        if self._status is not None:
            rss = process_memory(self._status)
            out.update(ram=rss["rss_anon"] + rss["rss_shmem"], ram_raw=rss["rss"])
        else:
            out["ram"] = self._process.memory_info().rss
        return out

    def oom_kills(self):
        return None

    def identity(self):
        return None

    def open_peak_window(self):
        return None


def process_memory(proc_self_status=PROC_SELF_STATUS):
    """{"rss", "rss_anon", "rss_file", "rss_shmem", "uss"} of this process in bytes, None where this
    system has no such counter. Linux splits the RSS in /proc/self/status: RssAnon is the process's own
    memory (what a restart frees), RssFile pages mapped from files (model weights read through mmap:
    page cache), RssShmem shared memory. macOS has no split: the RSS through psutil, which keeps pages
    the process freed until the system needs them, and the USS (its own memory without them)."""
    fields = {"VmRSS": "rss", "RssAnon": "rss_anon", "RssFile": "rss_file", "RssShmem": "rss_shmem"}
    out = dict.fromkeys((*fields.values(), "uss"))
    for line in (_read(proc_self_status) or "").splitlines():
        key, _, value = line.partition(":")
        if key in fields and value.split():
            out[fields[key]] = int(value.split()[0]) * 1024  # kB
    if out["rss"] is None:
        import psutil

        full = psutil.Process().memory_full_info()
        out["rss"], out["uss"] = full.rss, getattr(full, "uss", None)
    return out


class Mallinfo2(ctypes.Structure):
    """glibc's struct mallinfo2 (glibc 2.33+): the counters of every malloc arena together."""
    _fields_ = [(name, ctypes.c_size_t) for name in
                ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]


class Glibc:
    """glibc's malloc: a freed block goes back to its arena (the main heap, or the arena of the thread
    that allocated it: ComfyUI's prompt worker is a thread), not to the system, unless it was mapped
    on its own (above the mmap threshold, which glibc raises up to 32 MB as blocks are freed) or sits
    at the top of the heap. The rest stays in the process's RSS, held for reuse."""

    def __init__(self, lib):
        self.lib = lib
        self.lib.malloc_trim.argtypes = [ctypes.c_size_t]
        self.lib.malloc_trim.restype = ctypes.c_int
        self._info = getattr(lib, "mallinfo2", None)
        if self._info is not None:
            self._info.restype = Mallinfo2

    def free_bytes(self):
        """Bytes freed by the program that the arenas still hold as free chunks (mallinfo2's fordblks,
        top included), or None on a glibc older than 2.33. Before a trim their pages are in the RSS;
        malloc_trim gives the pages back but the chunks stay free chunks, still counted here."""
        return None if self._info is None else int(self._info().fordblks)

    def trim(self):
        """malloc_trim(0): every arena gives every whole free page back to the system (madvise
        MADV_DONTNEED), the top of each heap included. True when memory was released."""
        return bool(self.lib.malloc_trim(0))


def glibc():
    """Glibc over this process's C library, or None when it is not glibc (macOS, musl)."""
    try:
        lib = ctypes.CDLL("libc.so.6")
        lib.malloc_trim  # glibc's own: musl has no malloc_trim
    except (OSError, AttributeError):
        return None
    return Glibc(lib)


def ram_source(root=CGROUP_ROOT, proc_self_cgroup=PROC_SELF_CGROUP):
    """CgroupMemory inside a memory-limited container, else ProcessMemory (macOS has no
    /proc/self/cgroup, so it always gets the process reading)."""
    process = ProcessMemory()
    return find_cgroup(process.limit, root, proc_self_cgroup) or process


class CpuLoad:
    """The CPU in use as a percentage of the CPUs this process may run on, averaged over at least WINDOW seconds
    (the sampler reads every 100 ms; a 100 ms slice of CPU time is noise). usage() gives CPU-seconds used so far,
    cores the CPUs the percentage is of."""

    WINDOW = 1.0

    def __init__(self, usage, cores, source):
        self._usage, self.cores, self.source = usage, cores, source
        self._base = None  # (monotonic time, CPU-seconds) the current window started at
        self._last = None

    def describe(self):
        return f"{self.source}, {self.cores:g} CPUs"

    def read(self):
        """{"cpu": percent of `cores` over the last window (None until one has passed), "cpu_cores"}."""
        used, now = self._usage(), time.monotonic()
        if used is not None and (self._base is None or now - self._base[0] >= self.WINDOW):
            if self._base is not None:
                t0, u0 = self._base
                self._last = round(min(100.0, max(0.0, 100 * (used - u0) / ((now - t0) * self.cores))), 1)
            self._base = (now, used)
        return {"cpu": self._last, "cpu_cores": self.cores}


def _cgroup_cpu(root):
    """(usage, quota cores or None, version) of the cgroup at the mount root, or None. In a container the mount root
    is the container's own cgroup (every process in it); on a host it is the whole machine."""
    stat = os.path.join(root, "cpu.stat")
    if os.path.isfile(stat):  # v2: usage_usec; cpu.max "<quota> <period>" or "max <period>"
        def usage():
            found = re.search(r"^usage_usec[ \t]+(\d+)", _read(stat) or "", re.MULTILINE)
            return int(found[1]) / 1e6 if found else None

        quota, _, period = (_read(os.path.join(root, "cpu.max")) or "").strip().partition(" ")
        cores = int(quota) / int(period) if quota.isdigit() and period.isdigit() and int(period) > 0 else None
        return usage, cores, 2
    for controller in ("cpuacct", "cpu,cpuacct"):  # v1: cpuacct.usage in ns; the CFS quota beside it or under cpu/
        acct = os.path.join(root, controller, "cpuacct.usage")
        if os.path.isfile(acct):
            def usage(acct=acct):
                ns = _int(acct)
                return ns / 1e9 if ns is not None else None

            cores = None
            for folder in ("cpu", "cpu,cpuacct"):
                quota = _int(os.path.join(root, folder, "cpu.cfs_quota_us"))
                period = _int(os.path.join(root, folder, "cpu.cfs_period_us"))
                if quota is not None and quota > 0 and period:
                    cores = quota / period
                    break
            return usage, cores, 1
    return None


def cpu_source(root=CGROUP_ROOT):
    """CpuLoad of the cgroup at the mount root on Linux (the container, or the machine), against its CPU quota or,
    without one, the CPUs this process may run on; elsewhere the machine's busy time through psutil."""
    found = _cgroup_cpu(root) if sys.platform.startswith("linux") else None
    if found is not None:
        usage, cores, version = found
        if cores is None:
            cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
            return CpuLoad(usage, cores, f"cgroup v{version} CPU usage, no CPU quota: of the CPUs it may run on")
        return CpuLoad(usage, cores, f"cgroup v{version} CPU usage against its CPU quota")
    import psutil

    def busy():
        t = psutil.cpu_times()
        return sum(t) - t.idle - getattr(t, "iowait", 0.0)

    return CpuLoad(busy, psutil.cpu_count() or 1, "the machine's CPU time (psutil)")


class CudaMemory:
    """torch's CUDA allocator counters of the current device, plus NVML when importable."""

    kind = "cuda"

    def __init__(self, nvml=None, nvml_error=None):
        self.device = torch.cuda.current_device()
        self.nvml = nvml
        # Why an installed NVML binding is not used: "could not start (...)" (open_nvml) or "stopped (...)" (read).
        self.nvml_error = nvml_error

    def describe(self):
        name = torch.cuda.get_device_name(self.device)
        if self.nvml:
            extra = "NVML for device use and GPU load"
        elif self.nvml_error:
            extra = f"NVML {self.nvml_error}: no GPU load, device use from cudaMemGetInfo"
        else:
            extra = "NVML not installed (PyPI package nvidia-ml-py): no GPU load, device use from cudaMemGetInfo"
        return f"CUDA {name}: torch allocator counters; {extra}"

    def info(self):
        """What does not change while the process runs: the GPU's name, NVML's power and clock figures for it (none
        without NVML) and NVIDIA's published figures for its model (gpu_specs; None for a model it does not list)."""
        from . import gpu_specs

        out = {"name": torch.cuda.get_device_name(self.device)}
        if self.nvml is not None:
            out.update({k: v for k, v in self.nvml.info.items() if v is not None})
        out["spec"] = gpu_specs.spec_for(out["name"])
        return out

    def enter_thread(self):
        """Lets the calling thread read these counters while another thread captures a CUDA graph.
        torch captures in CUDA's global mode by default: during a capture, a call CUDA counts as unsafe
        from any thread in the default (global) mode fails and invalidates that capture, and the
        process aborts. Under the cudaMallocAsync backend (ComfyUI's default) the allocator counters
        are such calls (cudaMemPoolGetAttribute), so is cudaMemGetInfo. The relaxed mode, which torch's
        own allocator takes for its cudaMalloc during a capture, lets this thread's calls through
        without touching the capture. The mode belongs to the thread: the sampler thread calls this
        once, never ComfyUI's prompt worker (the thread that captures)."""
        lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        mode = ctypes.c_int(CU_STREAM_CAPTURE_MODE_RELAXED)
        status = lib.cuThreadExchangeStreamCaptureMode(ctypes.byref(mode))
        if status != 0:
            raise RuntimeError(f"cuThreadExchangeStreamCaptureMode failed with CUresult {status}")

    def read(self):
        out = {"vram": torch.cuda.memory_allocated(self.device), "vram_reserved": torch.cuda.memory_reserved(self.device)}
        if self.nvml is not None:
            try:
                out.update(self.nvml.read())
                return out
            except Exception as e:  # a query this GPU does not answer, a GPU NVML lost: the monitor goes on without it
                self.nvml, self.nvml_error = None, f"stopped ({type(e).__name__}: {e})"
                logging.warning("[BCNodes] Process Monitor: NVML %s: no GPU load from here on, device use from "
                                "cudaMemGetInfo", self.nvml_error)
        free, total = torch.cuda.mem_get_info(self.device)
        out.update({"vram_device": total - free, "vram_total": total})
        return out

    def reset_peak(self):
        torch.cuda.reset_peak_memory_stats(self.device)

    def peak(self):
        return {"vram_peak": torch.cuda.max_memory_allocated(self.device),
                "vram_reserved_peak": torch.cuda.max_memory_reserved(self.device)}

    def pinned_cache(self):
        """Bytes of pinned host memory torch's host allocator holds (in use and cached for reuse,
        `Tensor.pin_memory()` and friends), or None when this torch does not count it."""
        stats = getattr(torch.cuda, "host_memory_stats", None)
        return stats().get("allocated_bytes.current") if stats is not None else None


class MpsMemory:
    """torch's MPS counters (Apple silicon: the GPU shares the RAM). MPS keeps no peak; the sampler's
    maximum stands in for it."""

    kind = "mps"

    def enter_thread(self):
        pass  # no graph capture to keep out of

    def info(self):
        return None  # no NVML, no published figures for Apple's GPUs here

    def describe(self):
        return "MPS (unified memory): torch.mps allocator counters, no device-wide use or GPU load"

    def read(self):
        out = {"vram": torch.mps.current_allocated_memory(), "vram_reserved": torch.mps.driver_allocated_memory()}
        if hasattr(torch.mps, "recommended_max_memory"):
            out["vram_total"] = torch.mps.recommended_max_memory()
        return out

    def reset_peak(self):
        pass

    def peak(self):
        return {}

    def pinned_cache(self):
        return None  # unified memory: no pinned host copies


class Nvml:
    """Device-wide memory, load, power and clock of one GPU through pynvml. Memory and load are the reading: their
    failure is the caller's (CudaMemory drops NVML). Power and clock are extras: one this GPU does not give (power on
    some virtual GPUs) is left out from its first failure on, the rest kept."""

    def __init__(self, pynvml, handle):
        self._nvml, self._handle = pynvml, handle
        n = pynvml
        self._extras = [
            ("power_w", lambda: n.nvmlDeviceGetPowerUsage(handle) / 1000),  # milliwatts
            ("power_limit_w", lambda: n.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000),  # the limit in force
            ("clock_mhz", lambda: n.nvmlDeviceGetClockInfo(handle, NVML_CLOCK_SM)),
        ]
        self.info = self._info()

    def _get(self, name, *args):
        """pynvml's `name`(handle, *args), or None when this binding lacks it or the GPU does not give it."""
        fn = getattr(self._nvml, name, None)
        try:
            return fn(self._handle, *args) if fn is not None else None
        except Exception:  # NVMLError_NotSupported and the rest of its family
            return None

    def _info(self):
        """The figures that do not change while the process runs: the card's default power limit (its VBIOS's) and the
        range it may be set in, its top SM clock, its CUDA cores, and its memory bandwidth (bus width x the top
        memory clock x 2: NVML gives GDDR and HBM clocks at half their data rate; 1792 GB/s on an RTX 5090, NVIDIA's
        figure). A figure NVML does not give is None."""
        watts = lambda mw: round(mw / 1000) if mw is not None else None
        limits = self._get("nvmlDeviceGetPowerManagementLimitConstraints") or (None, None)
        bus, mem_clock = self._get("nvmlDeviceGetMemoryBusWidth"), self._get("nvmlDeviceGetMaxClockInfo", NVML_CLOCK_MEM)
        return {"power_default_w": watts(self._get("nvmlDeviceGetPowerManagementDefaultLimit")),
                "power_min_w": watts(limits[0]), "power_max_w": watts(limits[1]),
                "clock_max_mhz": self._get("nvmlDeviceGetMaxClockInfo", NVML_CLOCK_SM),
                "cores": self._get("nvmlDeviceGetNumGpuCores"),
                "bandwidth_gbs": round(bus / 8 * mem_clock * 2 / 1000) if bus and mem_clock else None}

    def read(self):
        mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
        util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
        out = {"vram_device": mem.used, "vram_total": mem.total, "gpu_util": util.gpu}
        kept = []
        for key, fn in self._extras:
            try:
                out[key] = round(fn())
            except Exception:  # this GPU does not give it: not asked again
                continue
            kept.append((key, fn))
        self._extras = kept
        return out


def open_nvml(device):
    """(Nvml for torch's CUDA device, None), or (None, None) when no binding is importable, or (None, the error) when
    the binding is installed but NVML fails to start (a container without libnvidia-ml, a device it cannot find)."""
    try:
        import pynvml
    except ImportError:
        return None, None
    try:
        pynvml.nvmlInit()
        uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
        handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}") if uuid is not None else pynvml.nvmlDeviceGetHandleByIndex(device)
        return Nvml(pynvml, handle), None
    except Exception as e:  # pynvml raises its own NVMLError family; no NVML means the torch counters only
        return None, f"could not start ({type(e).__name__}: {e})"


def cuda_device():
    """(name, total memory in bytes) of the CUDA device ComfyUI runs on, or None: no CUDA, or not initialised yet (a
    read would create a context of its own). From the device's properties, which torch reads once: nothing a CUDA
    graph capture on another thread would trip on."""
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.name, props.total_memory


def gpu_source():
    """CudaMemory, MpsMemory or None. CUDA is read only once something initialised it (ComfyUI does
    at startup): a read before that would create a CUDA context of its own."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return CudaMemory(*open_nvml(torch.cuda.current_device()))
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return MpsMemory()
    return None
