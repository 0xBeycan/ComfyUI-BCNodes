"""models/common/download.py: a weight download the pack's nodes start (fetch_with_progress) stops on ComfyUI's Cancel:
the transport gets comfy.model_management's interrupt check (a stand-in here), which it calls after each chunk. It
takes libs/download's one writer per file: a file the downloader's job is writing is waited for, not written twice.
"""

import os
import sys
import threading


def test_fetch_with_progress_hands_the_transport_comfyuis_interrupt_check(bcnodes, comfy_stubs, monkeypatch, tmp_path):
    download = bcnodes["models.common.download"]
    calls = []

    def check():
        pass

    monkeypatch.setattr(sys.modules["comfy.model_management"], "throw_exception_if_processing_interrupted", check,
                        raising=False)
    monkeypatch.setattr(download, "download_file", lambda url, path, on_progress, interrupt=None:
                        calls.append((url, path, interrupt)))
    path = str(tmp_path / "w.safetensors")
    assert download.fetch_with_progress("https://huggingface.co/o/r/resolve/main/w.safetensors", path, "w") == path
    assert calls == [("https://huggingface.co/o/r/resolve/main/w.safetensors", path, check)]


def test_fetch_with_progress_waits_for_the_downloaders_job_on_the_same_file(bcnodes, comfy_stubs, monkeypatch, tmp_path):
    download, lib = bcnodes["models.common.download"], bcnodes["libs.download"]
    monkeypatch.setattr(sys.modules["comfy.model_management"], "throw_exception_if_processing_interrupted",
                        lambda: None, raising=False)
    gate, entered, calls = threading.Event(), threading.Event(), []

    def transport(url, path, on_progress=None, interrupt=None):  # libs/download._fetch, held until the gate opens
        calls.append(path)
        entered.set()
        assert gate.wait(10)
        with open(path, "wb") as f:
            f.write(b"weights")

    monkeypatch.setattr(lib, "_fetch", transport)
    url, path = "https://huggingface.co/o/r/resolve/main/w.safetensors", str(tmp_path / "w.safetensors")
    job = threading.Thread(target=lib.download_file, args=(url, path))  # the Download button's job
    job.start()
    assert entered.wait(10)
    out = []
    node = threading.Thread(target=lambda: out.append(download.fetch_with_progress(url, path, "w")))
    node.start()
    node.join(0.3)
    assert node.is_alive()  # waiting for the job
    gate.set()
    job.join(10)
    node.join(10)
    assert out == [path] and calls == [path] and os.path.isfile(path)
