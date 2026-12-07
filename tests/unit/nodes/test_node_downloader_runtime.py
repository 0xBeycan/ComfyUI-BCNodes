"""Auto Model Downloader queued through ComfyUI's executor in this process (comfy_runtime), models/ in the test's
folder and the transport (libs/download._fetch) replaced by one that writes the file (no network): the run downloads
the missing file and sends the server's bcnodes.downloader event "downloaded" naming it, which every open browser's
node refreshes on; the same prompt again finds the file there and sends none."""

import json
import os

from _prompt import N

URL = "https://huggingface.co/o/r/resolve/main/m.safetensors"
PROMPT = {"1": N("BC_AutoModelDownloader", entries=json.dumps([{"url": URL, "dir": "checkpoints"}]))}


def test_a_queued_run_downloads_the_missing_file_and_tells_every_open_browser_once(bcnodes, comfy_runtime, comfy_folders,
                                                                                    monkeypatch):
    fetched, sent = [], []

    def fetch(url, path, on_progress=None, interrupt=None):
        fetched.append(url)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"weights")

    def send_sync(event, data, sid=None):
        if event == "bcnodes.downloader":
            sent.append(data)

    monkeypatch.setattr(bcnodes["libs.download"], "_fetch", fetch)
    monkeypatch.setattr(comfy_runtime.server, "send_sync", send_sync)

    executor, valid = comfy_runtime.run(PROMPT)
    assert valid[0], valid[1]
    # a queued run downloads the missing file
    assert executor.history_result["outputs"]["1"]["text"] == ["0/1 present, 1 downloaded"] and fetched == [URL]
    assert (comfy_folders / "models" / "checkpoints" / "m.safetensors").is_file()
    # the run tells every open browser the files it fetched
    assert sent == [{"event": "downloaded", "files": ["m.safetensors"]}]

    # a run that finds the file there downloads and sends nothing
    sent.clear()
    executor, valid = comfy_runtime.run(PROMPT)
    assert executor.history_result["outputs"]["1"]["text"] == ["1/1 present, 0 downloaded"]
    assert fetched == [URL] and sent == []
