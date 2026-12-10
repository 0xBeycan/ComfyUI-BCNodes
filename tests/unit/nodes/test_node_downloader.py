"""Auto Model Downloader (nodes/downloader.py): the node and the Download button's background job never write one
file at once. A queued node that needs the file the job is downloading waits for it and then finds it there; the
job passes over a file the node downloaded meanwhile (libs/download's one writer per file). The node's own download
gets ComfyUI's interrupt check; the job's never does (ComfyUI's interrupt flag belongs to the prompt). The transport
under that lock is a stand-in.

The job downloads up to three files at once, and one that fails stops none of the others.

A queued run that downloaded files tells every open browser, as the job does when it ends: one "downloaded" event
naming them (a run that stops on a failure, the files it finished first), so each node checks its files again; a run
with nothing to download sends none.
"""

import json
import os
import threading

import pytest

URL = "https://huggingface.co/o/r/resolve/main/m.safetensors"
ENTRIES = json.dumps([{"url": URL, "dir": "checkpoints"}])


class Transport:
    """Stands in for libs/download._fetch, the transport under download_file's one-writer lock: records each call;
    `gate`, when set, holds a call until it is set, so another caller can arrive meanwhile."""

    def __init__(self):
        self.calls, self.entered, self.gate = [], threading.Event(), None

    def __call__(self, url, path, on_progress=None, interrupt=None):
        self.calls.append((path, interrupt))
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(10)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"weights")


@pytest.fixture
def env(bcnodes, comfy_folders, monkeypatch):
    """(the node module, the transport stand-in, the missing item as describe gives it); ComfyUI's folders in
    tmp_path."""
    module = bcnodes["downloader"]
    monkeypatch.setattr(module, "_send", lambda data: None)
    transport = Transport()
    monkeypatch.setattr(bcnodes["libs.download"], "_fetch", transport)
    md = bcnodes["pipelines.model_download"]
    items = [i for i in md.describe(md.parse_entries(ENTRIES)) if not i["exists"]]
    assert len(items) == 1
    return module, transport, items


def finished(job):
    for _ in range(200):
        if not job["running"]:
            return True
        threading.Event().wait(0.05)
    return False


def test_the_node_waits_for_the_file_the_job_is_downloading(env, tmp_path):
    module, transport, items = env
    transport.gate = threading.Event()
    job, started = module.start_job(items)
    assert started and transport.entered.wait(10)
    out = {}
    node = threading.Thread(target=lambda: out.setdefault("result", module.AutoModelDownloader().download(ENTRIES)))
    node.start()
    node.join(0.3)
    assert node.is_alive()  # waiting for the job, not writing the same .part
    transport.gate.set()
    node.join(10)
    assert not node.is_alive() and out["result"]["ui"]["text"] == ["0/1 present, 1 downloaded"]
    assert finished(job) and not job["errors"]
    path = str(tmp_path / "models" / "checkpoints" / "m.safetensors")
    assert transport.calls == [(path, None)]  # written once, by the job, which gets no interrupt check


def test_the_job_passes_over_a_file_the_node_downloaded_meanwhile(env, tmp_path):
    import comfy.model_management

    module, transport, items = env
    module.AutoModelDownloader().download(ENTRIES)
    path = str(tmp_path / "models" / "checkpoints" / "m.safetensors")
    # the node's own download stops on Cancel
    assert transport.calls == [(path, comfy.model_management.throw_exception_if_processing_interrupted)]
    job, started = module.start_job(items)  # the button's list, made before the node's run
    assert started and finished(job) and not job["errors"] and len(transport.calls) == 1


def test_a_run_that_downloads_tells_every_open_browser(env, monkeypatch):
    module, transport, _items = env
    sent = []
    monkeypatch.setattr(module, "_send", sent.append)
    module.AutoModelDownloader().download(ENTRIES)
    assert sent == [{"event": "downloaded", "files": ["m.safetensors"]}]
    sent.clear()
    assert module.AutoModelDownloader().download(ENTRIES)["ui"]["text"] == ["1/1 present, 0 downloaded"]
    assert sent == []  # nothing changed on disk


def test_a_run_that_fails_midway_still_names_what_it_downloaded(env, bcnodes, monkeypatch):
    module, transport, _items = env
    broken = "https://huggingface.co/o/r/resolve/main/broken.safetensors"

    def fetch(url, path, on_progress=None, interrupt=None):
        if url == broken:
            raise RuntimeError(f"HTTP 500 for {url}")
        transport(url, path, on_progress, interrupt)

    monkeypatch.setattr(bcnodes["libs.download"], "_fetch", fetch)
    sent = []
    monkeypatch.setattr(module, "_send", sent.append)
    entries = json.dumps([{"url": URL, "dir": "checkpoints"}, {"url": broken, "dir": "checkpoints"}])
    with pytest.raises(RuntimeError, match="HTTP 500"):
        module.AutoModelDownloader().download(entries)
    assert sent == [{"event": "downloaded", "files": ["m.safetensors"]}]


def test_the_job_downloads_three_files_at_once_and_a_failure_stops_none(env, bcnodes, monkeypatch):
    module, transport, _items = env
    md = bcnodes["pipelines.model_download"]
    names = [f"m{n}.safetensors" for n in range(5)]
    entries = json.dumps([{"url": f"https://huggingface.co/o/r/resolve/main/{n}", "dir": "checkpoints"} for n in names])
    together, now, peak, guard = threading.Barrier(3), 0, 0, threading.Lock()

    def fetch(url, path, on_progress=None, interrupt=None):
        nonlocal now, peak
        with guard:
            now += 1
            peak = max(peak, now)
        try:
            if os.path.basename(path) in names[:3]:
                together.wait(10)  # passes only with the first three under way at once
            if path.endswith(names[1]):
                raise RuntimeError("HTTP 500")
            transport(url, path, on_progress, interrupt)
        finally:
            with guard:
                now -= 1

    monkeypatch.setattr(bcnodes["libs.download"], "_fetch", fetch)
    sent = []
    monkeypatch.setattr(module, "_send", sent.append)
    job, started = module.start_job([i for i in md.describe(md.parse_entries(entries)) if not i["exists"]])
    assert started and finished(job) and peak == 3
    assert job["errors"] == [{"filename": names[1], "error": "HTTP 500"}]
    assert sorted(os.path.basename(path) for path, _ in transport.calls) == [n for n in names if n != names[1]]
    assert sorted(e["filename"] for e in sent if e["event"] == "file_done") == [n for n in names if n != names[1]]
    assert sent[-1] == {"event": "done", "job": job["id"], "errors": job["errors"], "count": 5}
