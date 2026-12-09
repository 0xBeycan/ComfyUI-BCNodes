"""RAM / VRAM readers (libs/memory_sources.py) against fake cgroup trees and mocked torch counters.

This Mac has no cgroup and no CUDA: the cgroup v2 / v1 readers, the per-reader memory.peak reset,
the CUDA counters and the NVML path run here against fixtures only (files written by the test,
torch.cuda and pynvml replaced by fakes). The process reader (psutil) runs for real.
"""

import errno
import os
import sys
import types

import pytest

GIB = 1 << 30


@pytest.fixture
def ms(bcnodes):
    return bcnodes["libs.memory_sources"]


def tree(tmp_path, proc_line, files):
    """A fake /sys/fs/cgroup at tmp_path/cg and a /proc/self/cgroup holding proc_line."""
    root = tmp_path / "cg"
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    proc = tmp_path / "proc_self_cgroup"
    proc.write_text(proc_line + "\n")
    return str(root), str(proc)


V2_FILES = {
    "memory.max": f"{2 * GIB}\n",
    "memory.current": "1500000000\n",
    "memory.stat": "anon 1300000000\nfile 200000000\nactive_file 100000000\ninactive_file 100000000\n",
    "memory.peak": "1600000000\n",
    "memory.events": "low 0\nhigh 0\nmax 4\noom 2\noom_kill 1\noom_group_kill 0\n",
}


def test_v2_container_root(ms, tmp_path):
    root, proc = tree(tmp_path, "0::/", V2_FILES)
    cg = ms.find_cgroup(16 * GIB, root, proc)
    assert (cg.version, cg.limit, cg.directory) == (2, 2 * GIB, root)
    # what the kernel cannot take back: usage - file (the page cache, active and inactive) + shmem (none here)
    assert cg.read() == {"ram": 1300000000, "ram_raw": 1500000000, "ram_limit": 2 * GIB}
    assert cg.oom_kills() == 1


def test_v2_nested_path_takes_the_tightest_limit_of_the_lineage(ms, tmp_path):
    files = {f"docker/abc/{k}": v for k, v in V2_FILES.items()}
    files["docker/abc/memory.max"] = "max\n"  # no limit of its own
    files["docker/memory.max"] = f"{3 * GIB}\n"
    files["memory.max"] = f"{8 * GIB}\n"
    root, proc = tree(tmp_path, "0::/docker/abc", files)
    cg = ms.find_cgroup(16 * GIB, root, proc)
    assert cg.limit == 3 * GIB and cg.directory == os.path.join(root, "docker")


def test_no_limit_below_host_ram_is_no_container(ms, tmp_path):
    files = dict(V2_FILES, **{"memory.max": "max\n"})
    root, proc = tree(tmp_path, "0::/", files)
    assert ms.find_cgroup(16 * GIB, root, proc) is None
    files = dict(V2_FILES, **{"memory.max": f"{32 * GIB}\n"})
    root, proc = tree(tmp_path / "b", "0::/", files)
    assert ms.find_cgroup(16 * GIB, root, proc) is None


def test_v1_memory_controller(ms, tmp_path):
    files = {
        "memory/memory.limit_in_bytes": f"{GIB}\n",
        "memory/memory.usage_in_bytes": "900000000\n",
        "memory/memory.stat": "cache 300000000\ntotal_cache 300000000\ntotal_shmem 20000000\ntotal_inactive_file 50000000\n",
        "memory/memory.oom_control": "oom_kill_disable 0\nunder_oom 0\noom_kill 3\n",
    }
    root, proc = tree(tmp_path, "12:cpu,cpuacct:/docker/x\n4:memory:/docker/x", files)
    cg = ms.find_cgroup(16 * GIB, root, proc)
    assert cg.version == 1 and cg.limit == GIB
    # usage - total_cache (the hierarchy's page cache, shmem in it) + total_shmem
    assert cg.read() == {"ram": 620000000, "ram_raw": 900000000, "ram_limit": GIB}
    assert cg.oom_kills() == 3
    assert cg.open_peak_window() is None  # v1 has no per-reader reset


def test_the_reading_takes_the_page_cache_keys_of_its_cgroup_version(ms, tmp_path):
    """memory.stat as the kernel writes it: v1 has the cgroup's own cache and shmem before the hierarchy's total_cache
    and total_shmem, which the reading takes; v2 has file and shmem among many keys (file_mapped, shmem_thp... are
    others); without them nothing is taken off or added."""
    v1 = {
        "memory/memory.limit_in_bytes": f"{GIB}\n",
        "memory/memory.usage_in_bytes": "900000000\n",
        "memory/memory.stat": "cache 100000000\nrss 500000000\nshmem 1000\ninactive_file 10000000\nactive_file 2\n"
                              "hierarchical_memory_limit 1073741824\ntotal_cache 300000000\ntotal_rss 550000000\n"
                              "total_shmem 20000000\ntotal_inactive_file 50000000\ntotal_active_file 3\n",
    }
    root, proc = tree(tmp_path / "v1", "4:memory:/docker/x", v1)
    assert ms.find_cgroup(16 * GIB, root, proc).read()["ram"] == 620000000
    stat = "anon 1\nfile 300000000\nkernel 3\nkernel_stack 4\nshmem 50000000\nzswap 0\nfile_mapped 5\nfile_dirty 6\n" \
           "shmem_thp 7\ninactive_anon 6\nactive_anon 7\ninactive_file 100000000\nactive_file 150000000\nunevictable 0\n" \
           "workingset_refault_file 9\n"
    root, proc = tree(tmp_path / "v2", "0::/", dict(V2_FILES, **{"memory.stat": stat}))
    assert ms.find_cgroup(16 * GIB, root, proc).read()["ram"] == 1250000000
    root, proc = tree(tmp_path / "none", "0::/", dict(V2_FILES, **{"memory.stat": "anon 1\n"}))
    assert ms.find_cgroup(16 * GIB, root, proc).read()["ram"] == 1500000000


@pytest.mark.parametrize("version", [2, 1])
def test_page_cache_that_grows_leaves_the_reading_where_it_is(ms, tmp_path, version):
    """The reading is the memory the kernel cannot take back: files read or mapped (model weights) grow the active
    file pages and the cgroup's usage alike, and the reading stays; shared memory (tmpfs) counts, page cache does not."""
    if version == 2:
        names, line = ("memory.current", "file", "active_file", "shmem"), "0::/"
        files = {"memory.max": f"{2 * GIB}\n"}
    else:
        names, line = ("memory.usage_in_bytes", "total_cache", "total_active_file", "total_shmem"), "4:memory:/docker/x"
        files = {"memory/memory.limit_in_bytes": f"{2 * GIB}\n"}
    usage, file_key, active_key, shmem_key = names
    root, proc = tree(tmp_path, line, files)
    cg = ms.find_cgroup(16 * GIB, root, proc)

    def reading(grown):
        # anon 1.0 GB, kernel 0.1 GB, page cache 0.2 GB + grown (active), shmem 0.05 GB counted in the cache's figure too
        with open(os.path.join(cg.directory, usage), "w") as f:
            f.write(f"{1_350_000_000 + grown}\n")
        with open(os.path.join(cg.directory, "memory.stat"), "w") as f:
            f.write(f"anon 1000000000\n{file_key} {250_000_000 + grown}\n{shmem_key} 50000000\n"
                    f"{active_key} {150_000_000 + grown}\ninactive_file 50000000\ntotal_inactive_file 50000000\n")
        return cg.read()["ram"]

    assert reading(0) == reading(8 * GIB) == 1_150_000_000


def test_a_limit_equal_to_the_ram_the_container_shows_is_found(ms, tmp_path, monkeypatch):
    """A container whose /proc/meminfo is its own (LXCFS: MemTotal is the cgroup's limit, as on every
    RunPod pod measured, v2 and v1) shows psutil the limit as the machine's RAM: the cgroup is still
    the reading, not the process RSS."""
    files = dict(V2_FILES, **{"memory.max": f"{129490747392}\n"})
    root, proc = tree(tmp_path, "0::/", files)

    class Shown:  # psutil's reading inside such a container: MemTotal == memory.max
        kind, limit = "process", 129490747392

    monkeypatch.setattr(ms, "ProcessMemory", Shown)
    ram = ms.ram_source(root, proc)
    assert ram.kind == "cgroup" and (ram.version, ram.limit, ram.directory) == (2, 129490747392, root)
    files = {"memory/memory.limit_in_bytes": f"{GIB}\n", "memory/memory.usage_in_bytes": "900000000\n"}
    root, proc = tree(tmp_path / "v1", "4:memory:/docker/x", files)
    cg = ms.find_cgroup(GIB, root, proc)
    assert (cg.version, cg.limit) == (1, GIB)


def test_v1_unlimited_is_ignored(ms, tmp_path):
    files = {"memory/memory.limit_in_bytes": "9223372036854771712\n", "memory/memory.usage_in_bytes": "1\n"}
    root, proc = tree(tmp_path, "4:memory:/", files)
    assert ms.find_cgroup(16 * GIB, root, proc) is None


def test_no_proc_self_cgroup_means_no_cgroup(ms, tmp_path):
    assert ms.find_cgroup(16 * GIB, str(tmp_path), str(tmp_path / "missing")) is None


def test_peak_window_reads_through_its_descriptor(ms, tmp_path):
    path = tmp_path / "peak"
    path.write_text("1234567\n")
    window = ms.PeakWindow(os.open(path, os.O_RDWR))
    assert window.close() == 1234567


def test_a_peak_window_dropped_unclosed_closes_its_descriptor(ms, tmp_path):
    path = tmp_path / "peak"
    path.write_text("1\n")
    fd = os.open(path, os.O_RDWR)
    ms.PeakWindow(fd)  # dropped at once, as a node's window whose end the monitor never saw
    with pytest.raises(OSError):
        os.fstat(fd)


def test_a_closed_peak_window_closes_its_descriptor_once(ms, tmp_path):
    path = tmp_path / "peak"
    path.write_text("1\n")
    window = ms.PeakWindow(os.open(path, os.O_RDWR))
    assert window.close() == 1
    reused = os.open(path, os.O_RDONLY)  # the number freed by close() can come back for another file
    del window
    os.fstat(reused)  # still open: the dropped window did not close its old number again
    os.close(reused)


def test_peak_window_reset_is_refused_on_a_read_only_file(ms, tmp_path, monkeypatch):
    root, proc = tree(tmp_path, "0::/", V2_FILES)
    peak = os.path.join(root, "memory.peak")
    real_open = os.open

    def read_only_mount(path, flags, *args):  # what the kernel answers; a chmod does not stop root
        if path == peak and flags & (os.O_WRONLY | os.O_RDWR):
            raise OSError(errno.EROFS, os.strerror(errno.EROFS), path)
        return real_open(path, flags, *args)

    monkeypatch.setattr(os, "open", read_only_mount)
    cg = ms.find_cgroup(16 * GIB, root, proc)
    assert cg.open_peak_window() is None  # docker mounts cgroupfs read-only: the sampler max stands in


def test_peak_window_reset_writes_to_memory_peak(ms, tmp_path):
    root, proc = tree(tmp_path, "0::/", V2_FILES)
    cg = ms.find_cgroup(16 * GIB, root, proc)
    window = cg.open_peak_window()
    assert window is not None
    window.close()
    with open(os.path.join(root, "memory.peak")) as f:
        assert f.read().startswith("reset")  # a plain file keeps the write; the kernel resets instead


def test_process_reader_runs_for_real(ms, tmp_path):
    source = ms.ProcessMemory(str(tmp_path / "missing"))  # macOS, Windows: the RSS
    r = source.read()
    assert 0 < r["ram"] < r["ram_limit"] and r["swap"] >= 0 and "ram_raw" not in r
    assert source.oom_kills() is None and source.open_peak_window() is None and source.identity() is None
    assert source.describe().startswith("process RSS (psutil)")


def test_process_reader_on_linux_leaves_file_pages_out(ms, tmp_path):
    """Without a memory-limited cgroup, Linux reads RssAnon + RssShmem: the pages mapped from files
    (weights read through mmap) are page cache and would cross the threshold on their own."""
    status = tmp_path / "status"
    status.write_text("VmRSS:\t  9000 kB\nRssAnon:\t  2000 kB\nRssFile:\t  6900 kB\nRssShmem:\t 100 kB\n")
    source = ms.ProcessMemory(str(status))
    r = source.read()
    assert (r["ram"], r["ram_raw"]) == (2100 * 1024, 9000 * 1024)
    assert "RssAnon + RssShmem" in source.describe()


def test_cgroup_identity_changes_with_a_recreated_cgroup(ms, tmp_path):
    """The oom_kill counter belongs to one cgroup: the identity is the boot id and the inode of the
    cgroup's directory, which a recreated container (a new cgroup) does not share."""
    boot = tmp_path / "boot_id"
    boot.write_text("b0\n")
    root, proc = tree(tmp_path / "a", "0::/", V2_FILES)
    cg = ms.find_cgroup(16 * GIB, root, proc)
    first = cg.identity(str(boot))
    assert first == cg.identity(str(boot)) == f"b0:{os.stat(root).st_ino}"
    os.rename(root, root + ".old")  # keep the old inode alive, so the new directory cannot reuse it
    root, proc = tree(tmp_path / "a", "0::/", V2_FILES)  # the same path, a new cgroup
    assert ms.find_cgroup(16 * GIB, root, proc).identity(str(boot)) != first
    boot.write_text("b1\n")
    assert not ms.find_cgroup(16 * GIB, root, proc).identity(str(boot)).startswith("b0:")


class FakeCuda:
    def __init__(self):
        self.reset = 0

    def is_available(self):
        return True

    def is_initialized(self):
        return True

    def current_device(self):
        return 0

    def memory_allocated(self, d):
        return 3 * GIB

    def memory_reserved(self, d):
        return 4 * GIB

    def mem_get_info(self, d):
        return (18 * GIB, 24 * GIB)

    def max_memory_allocated(self, d):
        return 5 * GIB

    def max_memory_reserved(self, d):
        return 6 * GIB

    def reset_peak_memory_stats(self, d):
        self.reset += 1

    def get_device_name(self, d):
        return "Fake GPU"

    def get_device_properties(self, d):
        return types.SimpleNamespace(uuid="1234")


def test_cuda_counters_without_nvml(ms, monkeypatch):
    fake = FakeCuda()
    monkeypatch.setattr(ms.torch, "cuda", fake)
    monkeypatch.setitem(sys.modules, "pynvml", None)  # import pynvml -> ImportError
    gpu = ms.gpu_source()
    assert isinstance(gpu, ms.CudaMemory) and gpu.nvml is None
    assert gpu.read() == {"vram": 3 * GIB, "vram_reserved": 4 * GIB, "vram_device": 6 * GIB, "vram_total": 24 * GIB}
    gpu.reset_peak()
    assert fake.reset == 1 and gpu.peak() == {"vram_peak": 5 * GIB, "vram_reserved_peak": 6 * GIB}
    assert "NVML not installed" in gpu.describe()


def test_cuda_with_nvml(ms, monkeypatch):
    monkeypatch.setattr(ms.torch, "cuda", FakeCuda())
    seen = {}
    nvml = types.ModuleType("pynvml")
    vars(nvml).update(nvmlInit=lambda: None,
                      nvmlDeviceGetHandleByUUID=lambda uuid: seen.setdefault("uuid", uuid),
                      nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(used=7 * GIB, total=32 * GIB),
                      nvmlDeviceGetUtilizationRates=lambda h: types.SimpleNamespace(gpu=87))
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    gpu = ms.gpu_source()
    assert seen["uuid"] == "GPU-1234"
    r = gpu.read()
    assert r["vram_device"] == 7 * GIB and r["vram_total"] == 32 * GIB and r["gpu_util"] == 87 and r["vram"] == 3 * GIB


def test_nvml_installed_but_failing_to_start_says_why(ms, monkeypatch):
    """pynvml imports, NVML does not start (libnvidia-ml not mounted in the container): the torch counters only, and
    the source names NVML's error instead of telling the user to install a package they have."""
    monkeypatch.setattr(ms.torch, "cuda", FakeCuda())
    nvml = types.ModuleType("pynvml")

    def init():
        raise RuntimeError("NVML Shared Library Not Found")

    vars(nvml).update(nvmlInit=init)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    gpu = ms.gpu_source()
    assert gpu.nvml is None and gpu.read()["vram_device"] == 6 * GIB
    text = gpu.describe()
    assert "not installed" not in text and "NVML could not start (RuntimeError: NVML Shared Library Not Found)" in text


def test_nvml_failing_a_read_is_dropped_for_cudamemgetinfo_once(ms, monkeypatch, caplog):
    """NVML starts, then a query fails (a GPU that does not report its load, a GPU NVML lost): the read goes on from
    cudaMemGetInfo, without a GPU load, instead of stopping the sampler; one warning, and the source says why."""
    monkeypatch.setattr(ms.torch, "cuda", FakeCuda())
    nvml = types.ModuleType("pynvml")

    def utilization(handle):
        raise RuntimeError("Not Supported")

    vars(nvml).update(nvmlInit=lambda: None, nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
                      nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(used=7 * GIB, total=32 * GIB),
                      nvmlDeviceGetUtilizationRates=utilization)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    gpu = ms.gpu_source()
    assert gpu.nvml is not None
    with caplog.at_level("WARNING"):
        first, second = gpu.read(), gpu.read()
    expected = {"vram": 3 * GIB, "vram_reserved": 4 * GIB, "vram_device": 6 * GIB, "vram_total": 24 * GIB}
    assert first == second == expected and gpu.nvml is None
    assert [r.getMessage() for r in caplog.records] == [
        "[BCNodes] Process Monitor: NVML stopped (RuntimeError: Not Supported): no GPU load from here on, device use "
        "from cudaMemGetInfo"]
    assert "NVML stopped (RuntimeError: Not Supported): no GPU load" in gpu.describe()


def test_cuda_not_initialised_is_not_read(ms, monkeypatch):
    fake = FakeCuda()
    fake.is_initialized = lambda: False
    monkeypatch.setattr(ms.torch, "cuda", fake)
    monkeypatch.setattr(ms.torch.backends.mps, "is_available", lambda: False)
    assert ms.gpu_source() is None


def test_mps_counters(ms, monkeypatch):
    monkeypatch.setattr(ms.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(ms.torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(ms.torch.mps, "current_allocated_memory", lambda: 11)
    monkeypatch.setattr(ms.torch.mps, "driver_allocated_memory", lambda: 22)
    monkeypatch.setattr(ms.torch.mps, "recommended_max_memory", lambda: 33, raising=False)
    gpu = ms.gpu_source()
    assert isinstance(gpu, ms.MpsMemory)
    assert gpu.read() == {"vram": 11, "vram_reserved": 22, "vram_total": 33}
    assert gpu.peak() == {}


# --- what the full clear reads: the RAM's parts, glibc's free blocks, pinned host memory -------------

def test_v2_breakdown(ms, tmp_path):
    root, proc = tree(tmp_path, "0::/", dict(V2_FILES, **{"memory.stat": V2_FILES["memory.stat"] + "shmem 4096\n"}))
    cg = ms.find_cgroup(16 * GIB, root, proc)
    assert cg.breakdown() == {"anon": 1300000000, "file": 200000000, "active_file": 100000000,
                              "inactive_file": 100000000, "shmem": 4096}


def test_v1_breakdown_reads_the_total_keys(ms, tmp_path):
    files = {
        "memory/memory.limit_in_bytes": f"{GIB}\n",
        "memory/memory.usage_in_bytes": "900000000\n",
        "memory/memory.stat": "rss 1\ncache 2\ntotal_rss 700000000\ntotal_cache 200000000\ntotal_active_file 150000000\n"
                              "total_inactive_file 50000000\n",
    }
    root, proc = tree(tmp_path, "4:memory:/docker/x", files)
    cg = ms.find_cgroup(16 * GIB, root, proc)
    assert cg.breakdown() == {"anon": 700000000, "file": 200000000, "active_file": 150000000,
                              "inactive_file": 50000000, "shmem": None}  # a key the kernel does not write


def test_process_memory_splits_the_rss_from_proc_status(ms, tmp_path):
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmRSS:\t  3000 kB\nRssAnon:\t  2000 kB\nRssFile:\t   900 kB\nRssShmem:\t 100 kB\n")
    assert ms.process_memory(str(status)) == {"rss": 3000 * 1024, "rss_anon": 2000 * 1024, "rss_file": 900 * 1024,
                                              "rss_shmem": 100 * 1024, "uss": None}


def test_process_memory_without_proc_status_runs_for_real(ms, tmp_path):
    r = ms.process_memory(str(tmp_path / "missing"))  # macOS: psutil's RSS and USS
    assert r["rss"] > 0 and r["uss"] is not None and 0 < r["uss"] <= r["rss"] and r["rss_anon"] is None


class FakeLibc:
    """glibc's malloc_trim and mallinfo2 as ctypes functions look to Glibc (attributes settable)."""

    def __init__(self, mallinfo2_type, fordblks):
        self.trims = []

        def malloc_trim(pad):
            self.trims.append(pad)
            return 1

        def mallinfo2():
            return mallinfo2_type(arena=10 * GIB, fordblks=fordblks)

        self.malloc_trim, self.mallinfo2 = malloc_trim, mallinfo2


def test_glibc_counts_its_free_blocks_and_trims(ms):
    lib = FakeLibc(ms.Mallinfo2, fordblks=3 * GIB)
    g = ms.Glibc(lib)
    assert g.free_bytes() == 3 * GIB
    assert g.trim() is True and lib.trims == [0]
    del lib.mallinfo2  # glibc before 2.33
    assert ms.Glibc(lib).free_bytes() is None


def test_no_glibc_here_or_on_musl(ms, monkeypatch):
    def cdll(name):
        raise OSError(f"{name}: cannot open shared object file")

    monkeypatch.setattr(ms.ctypes, "CDLL", cdll)
    assert ms.glibc() is None
    monkeypatch.setattr(ms.ctypes, "CDLL", lambda name: types.SimpleNamespace())  # a libc without malloc_trim
    assert ms.glibc() is None


def test_cuda_pinned_host_cache(ms, monkeypatch):
    fake = FakeCuda()
    monkeypatch.setattr(fake, "host_memory_stats", lambda: {"allocated_bytes.current": 2 * GIB,
                                                         "active_bytes.current": GIB}, raising=False)
    monkeypatch.setattr(ms.torch, "cuda", fake)
    assert ms.CudaMemory(None).pinned_cache() == 2 * GIB
    monkeypatch.delattr(fake, "host_memory_stats")
    assert ms.CudaMemory(None).pinned_cache() is None
    assert ms.MpsMemory().pinned_cache() is None


def test_cuda_enter_thread_switches_the_calling_thread_to_relaxed_capture(ms, monkeypatch):
    """The sampler thread's reads must not break a CUDA graph capture in another thread: the driver's
    per-thread capture mode goes to relaxed (2), and a driver error is raised, never ignored."""
    fake = FakeCuda()
    monkeypatch.setattr(ms.torch, "cuda", fake)
    opened, modes = [], []

    def exchange(ref):
        modes.append(ref._obj.value)
        ref._obj.value = 0  # the previous mode, global
        return status[0]

    def cdll(name):
        opened.append(name)
        return types.SimpleNamespace(cuThreadExchangeStreamCaptureMode=exchange)

    status = [0]
    monkeypatch.setattr(ms.ctypes, "CDLL", cdll)
    monkeypatch.setattr(ms.sys, "platform", "linux")
    ms.CudaMemory(None).enter_thread()
    assert opened == ["libcuda.so.1"] and modes == [2]
    monkeypatch.setattr(ms.sys, "platform", "win32")
    status[0] = 201  # CUDA_ERROR_INVALID_CONTEXT
    with pytest.raises(RuntimeError, match="CUresult 201"):
        ms.CudaMemory(None).enter_thread()
    assert opened[-1] == "nvcuda.dll"
    ms.MpsMemory().enter_thread()  # nothing to do


# --- CPU ---------------------------------------------------------------------------------------------------


def cpu_at(ms, monkeypatch, root, clock):
    """cpu_source over the fake tree at root, as on Linux, its clock the list's first item."""
    monkeypatch.setattr(ms.sys, "platform", "linux")
    monkeypatch.setattr(ms.time, "monotonic", lambda: clock[0])
    return ms.cpu_source(root)


def test_cpu_of_a_v2_container_against_its_quota_averaged_over_a_second(ms, monkeypatch, tmp_path):
    root, _ = tree(tmp_path, "0::/", {"cpu.stat": "usage_usec 10000000\nuser_usec 1\n", "cpu.max": "400000 100000\n"})
    clock = [100.0]
    cpu = cpu_at(ms, monkeypatch, root, clock)
    assert cpu.cores == 4 and "against its CPU quota" in cpu.describe()
    assert cpu.read() == {"cpu": None, "cpu_cores": 4}  # no window has passed yet
    (tmp_path / "cg" / "cpu.stat").write_text("usage_usec 11000000\n")
    clock[0] = 100.5  # a sampler tick inside the window: the window goes on
    assert cpu.read()["cpu"] is None
    (tmp_path / "cg" / "cpu.stat").write_text("usage_usec 13000000\n")
    clock[0] = 101.0  # 3 CPU-seconds in 1 s on 4 CPUs
    assert cpu.read() == {"cpu": 75.0, "cpu_cores": 4}
    clock[0] = 101.4  # the next window has not passed: the last average stays
    assert cpu.read()["cpu"] == 75.0


def test_cpu_of_a_v2_cgroup_without_a_quota_is_of_the_cpus_it_may_run_on(ms, monkeypatch, tmp_path):
    root, _ = tree(tmp_path, "0::/", {"cpu.stat": "usage_usec 0\n", "cpu.max": "max 100000\n"})
    monkeypatch.setattr(ms.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3, 4, 5, 6, 7}, raising=False)
    cpu = cpu_at(ms, monkeypatch, root, [0.0])
    assert cpu.cores == 8 and "no CPU quota" in cpu.describe()


def test_cpu_of_a_v1_container(ms, monkeypatch, tmp_path):
    root, _ = tree(tmp_path, "4:cpu,cpuacct:/", {"cpu,cpuacct/cpuacct.usage": "0\n", "cpu,cpuacct/cpu.cfs_quota_us": "200000\n",
                                                 "cpu,cpuacct/cpu.cfs_period_us": "100000\n"})
    clock = [0.0]
    cpu = cpu_at(ms, monkeypatch, root, clock)
    assert cpu.cores == 2 and cpu.describe().startswith("cgroup v1")
    cpu.read()
    (tmp_path / "cg" / "cpu,cpuacct" / "cpuacct.usage").write_text(f"{10**9}\n")  # 1 CPU-second, in ns
    clock[0] = 2.0
    assert cpu.read()["cpu"] == 25.0


def test_cpu_off_linux_is_the_machines_through_psutil(ms, monkeypatch, tmp_path):
    monkeypatch.setattr(ms.sys, "platform", "darwin")
    cpu = ms.cpu_source(str(tmp_path / "none"))
    assert "psutil" in cpu.describe() and cpu.cores >= 1 and cpu.read()["cpu_cores"] == cpu.cores


# --- NVML's power, clock and the card's figures ---------------------------------------------------------------


def full_nvml(power=lambda h: 412_000):
    """A pynvml stand-in for an RTX 5090 a host limited to 500 W: every call the monitor makes."""
    nvml = types.ModuleType("pynvml")
    vars(nvml).update(
        nvmlInit=lambda: None, nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(used=7 * GIB, total=32 * GIB),
        nvmlDeviceGetUtilizationRates=lambda h: types.SimpleNamespace(gpu=87),
        nvmlDeviceGetPowerUsage=power, nvmlDeviceGetEnforcedPowerLimit=lambda h: 500_000,
        nvmlDeviceGetClockInfo=lambda h, kind: {1: 2610}[kind],
        nvmlDeviceGetPowerManagementDefaultLimit=lambda h: 600_000,
        nvmlDeviceGetPowerManagementLimitConstraints=lambda h: (400_000, 600_000),
        nvmlDeviceGetMaxClockInfo=lambda h, kind: {1: 3135, 2: 14001}[kind],
        nvmlDeviceGetNumGpuCores=lambda h: 21760, nvmlDeviceGetMemoryBusWidth=lambda h: 512)
    return nvml


class Named(FakeCuda):
    def get_device_name(self, d):
        return "NVIDIA GeForce RTX 5090"


def test_nvml_gives_power_clock_and_the_cards_figures(ms, monkeypatch):
    monkeypatch.setattr(ms.torch, "cuda", Named())
    monkeypatch.setitem(sys.modules, "pynvml", full_nvml())
    gpu = ms.gpu_source()
    r = gpu.read()
    assert (r["gpu_util"], r["power_w"], r["power_limit_w"], r["clock_mhz"]) == (87, 412, 500, 2610)
    info = gpu.info()
    assert info["name"] == "NVIDIA GeForce RTX 5090"
    assert (info["power_default_w"], info["power_min_w"], info["power_max_w"]) == (600, 400, 600)
    # 512-bit bus x 14001 MHz x 2: NVIDIA's 1792 GB/s for the card
    assert (info["clock_max_mhz"], info["cores"], info["bandwidth_gbs"]) == (3135, 21760, 1792)
    assert info["spec"] == {"power_w": 575, "ai_tops": 3352, "ai_tops_at": "FP4, sparse"}


def test_a_reading_the_gpu_does_not_give_is_left_out_and_not_asked_again(ms, monkeypatch):
    """Power on a GPU that does not report it: left out from its first failure, the load and the rest kept."""
    calls = []

    def power(h):
        calls.append(1)
        raise RuntimeError("Not Supported")

    nvml = full_nvml(power)
    del nvml.nvmlDeviceGetNumGpuCores  # an older binding without it
    monkeypatch.setattr(ms.torch, "cuda", Named())
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    gpu = ms.gpu_source()
    first, second = gpu.read(), gpu.read()
    assert "power_w" not in first and "power_w" not in second and len(calls) == 1
    assert first["gpu_util"] == 87 and first["power_limit_w"] == 500 and gpu.nvml is not None
    assert "cores" not in gpu.info()  # a figure NVML does not give is left out of the info


def test_a_card_without_nvml_still_gets_its_figures_by_name(ms, monkeypatch):
    monkeypatch.setattr(ms.torch, "cuda", Named())
    monkeypatch.setitem(sys.modules, "pynvml", None)
    info = ms.gpu_source().info()
    assert info == {"name": "NVIDIA GeForce RTX 5090", "spec": info["spec"]} and info["spec"]["ai_tops"] == 3352
