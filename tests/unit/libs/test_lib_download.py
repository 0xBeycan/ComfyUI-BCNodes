"""libs/download.py's token store with the Claude node's Anthropic key: saved and read back (stripped), reported only
as present, removed by an empty value, the file readable by its owner only; no download URL, Anthropic's own host
included, ever gets it (it has no HOSTS entry), while the Hugging Face token still goes to huggingface.co. A token
file that cannot be read is named on the console once and never overwritten; the file is written through a temp file
created owner-only.

The download (urllib's opener replaced by a stand-in server, 4-byte chunks): the interrupt check stops it after a
chunk and the next call resumes with Range and If-Range; a .part is downloaded again from the start, with a console
line, when the file changed upstream (If-Range answered whole), a 416 names another size, a 206 starts elsewhere or
the .part came from another URL or has no readable record (v2.1.1's, a record cut while written); a 416 of the
.part's own size renames it. A .part or a record that is a link leading out of the file's folder stops the download,
naming it, before anything is fetched, read or written.

One writer per file: a second call for a file another thread is writing (the downloader's job, a node's own
download) waits for it, its interrupt check ending the wait, and then finds the file there and fetches nothing.
"""

import json
import os
import pathlib
import re
import stat
import threading

import pytest


@pytest.fixture
def dl(bcnodes, comfy_folders):
    """libs.download, its token file under comfy_folders' user folder."""
    return bcnodes["libs.download"]


def test_anthropic_key_kept_reported_as_present_and_removed(dl):
    assert dl.tokens_present() == {"huggingface": False, "civitai": False, "anthropic": False}
    dl.save_tokens({"anthropic": " sk-ant-test \n", "huggingface": "hf_x"})
    assert dl.read_tokens() == {"anthropic": "sk-ant-test", "huggingface": "hf_x"}
    assert dl.tokens_present() == {"huggingface": True, "civitai": False, "anthropic": True}
    assert stat.S_IMODE(os.stat(dl.tokens_file()).st_mode) == 0o600
    dl.save_tokens({"anthropic": ""})
    assert dl.read_tokens() == {"huggingface": "hf_x"}


def test_no_download_gets_the_anthropic_key(dl):
    dl.save_tokens({"anthropic": "sk-ant-test", "huggingface": "hf_x"})
    for url in ("https://api.anthropic.com/v1/files/x", "https://example.com/model.safetensors"):
        request_url, headers = dl._auth(url)
        assert request_url == url and "Authorization" not in headers
    assert dl._auth("https://huggingface.co/a/b/resolve/main/c.safetensors")[1]["Authorization"] == "Bearer hf_x"


# --- the token file ----------------------------------------------------------------------------------


def test_an_unreadable_token_file_is_named_once_and_never_overwritten(dl, caplog):
    path = dl.tokens_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write('{"huggingface": "hf_x", "anthropic": "sk-ant')  # cut while written
    with caplog.at_level("WARNING"):
        assert dl.read_tokens() == {} and dl.tokens_present()["huggingface"] is False
    assert [r.getMessage().count(path) for r in caplog.records] == [1]  # named, once for both reads
    with pytest.raises(ValueError, match="fix or delete it"):
        dl.save_tokens({"civitai": "c"})
    with open(path, encoding="utf-8") as f:
        assert f.read() == '{"huggingface": "hf_x", "anthropic": "sk-ant'  # left for the user to repair


def test_the_token_file_is_written_whole_and_owner_only_from_its_first_byte(dl, monkeypatch):
    modes = []
    real_open = os.open

    def recorded(path, flags, mode=0o777, *args, **kwargs):
        modes.append((os.path.basename(path), mode))
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(dl.os, "open", recorded)
    dl.save_tokens({"huggingface": "hf_x"})
    assert modes and all(mode == 0o600 for _, mode in modes)  # created owner-only, never chmod-ed afterwards
    assert dl.read_tokens() == {"huggingface": "hf_x"}
    assert os.listdir(os.path.dirname(dl.tokens_file())) == ["downloader_tokens.json"]  # no temp file left


# --- resume ------------------------------------------------------------------------------------------


class Remote:
    """Stands in for the server behind urllib's opener: one file with its ETag; Range / If-Range as HTTP
    specifies them (an If-Range that does not match: the whole file, 200; a range past the end: 416 with
    'bytes */<size>'). `answer` overrides the next reply ((status, content_range, body))."""

    def __init__(self, body, etag='"a"'):
        self.body, self.etag, self.answer, self.requests = body, etag, None, []

    def open(self, req, timeout=None):
        import email.message
        import io
        import urllib.error
        import urllib.response

        self.requests.append({"range": req.get_header("Range"), "if_range": req.get_header("If-range")})
        rng, if_range = req.get_header("Range"), req.get_header("If-range")
        headers = email.message.Message()
        headers["Content-Type"] = "application/octet-stream"
        if self.etag:
            headers["ETag"] = self.etag
        if self.answer is not None:
            (status, content_range, body), self.answer = self.answer, None
        elif rng and (if_range is None or if_range == self.etag):
            start = int(rng.split("=")[1].rstrip("-"))
            if start >= len(self.body):
                headers["Content-Range"] = f"bytes */{len(self.body)}"
                raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", headers, io.BytesIO())
            status, content_range, body = 206, f"bytes {start}-{len(self.body) - 1}/{len(self.body)}", self.body[start:]
        else:
            status, content_range, body = 200, None, self.body
        if content_range:
            headers["Content-Range"] = content_range
        headers["Content-Length"] = str(len(body))
        return urllib.response.addinfourl(io.BytesIO(body), headers, req.full_url, status)


@pytest.fixture
def remote(dl, monkeypatch):
    server = Remote(b"0123456789")
    monkeypatch.setattr(dl.urllib.request, "build_opener", lambda *handlers: server)
    monkeypatch.setattr(dl, "CHUNK", 4)
    return server


URL = "https://huggingface.co/o/r/resolve/main/m.safetensors"


class Cancelled(Exception):
    """Stands in for comfy.model_management.InterruptProcessingException (an Exception)."""


def stop_after(n):
    """An interrupt check that raises at its n-th call (once per chunk), as ComfyUI's Cancel does."""
    calls = []

    def check():
        calls.append(1)
        if len(calls) >= n:
            raise Cancelled()

    return check


def test_cancel_stops_the_download_and_the_next_call_resumes(dl, remote, tmp_path):
    path = str(tmp_path / "models" / "m.safetensors")
    with pytest.raises(Cancelled):
        dl.download_file(URL, path, interrupt=stop_after(1))
    assert not os.path.exists(path) and pathlib.Path(path + ".part").read_bytes() == b"0123"  # the first chunk kept
    dl.download_file(URL, path)
    assert pathlib.Path(path).read_bytes() == b"0123456789" and remote.requests[-1] == {"range": "bytes=4-", "if_range": '"a"'}
    assert sorted(os.listdir(tmp_path / "models")) == ["m.safetensors"]  # .part and its record gone


def test_a_part_of_a_file_changed_upstream_starts_over(dl, remote, tmp_path, caplog):
    path = str(tmp_path / "m.safetensors")
    with pytest.raises(Cancelled):
        dl.download_file(URL, path, interrupt=stop_after(1))
    remote.body, remote.etag = b"abcdefghijkl", '"b"'  # the repo's file was replaced meanwhile
    with caplog.at_level("WARNING"):
        dl.download_file(URL, path)
    assert pathlib.Path(path).read_bytes() == b"abcdefghijkl"  # not b"0123" + the new file's tail
    assert remote.requests[-1]["if_range"] == '"a"' and "from the start" in caplog.text


def leave_part(path, data, url=URL, validator='"a"'):
    """A .part with its record, as an interrupted download of url leaves them."""
    pathlib.Path(path + ".part").write_bytes(data)
    pathlib.Path(path + ".part.meta").write_text(json.dumps({"url": url, "validator": validator}), encoding="utf-8")


def test_a_416_renames_only_a_part_of_the_files_own_size(dl, remote, tmp_path, caplog):
    path = str(tmp_path / "m.safetensors")
    leave_part(path, b"0123456789")  # complete: the range past it is refused with 'bytes */10'
    dl.download_file(URL, path)
    assert pathlib.Path(path).read_bytes() == b"0123456789" and remote.requests[-1]["range"] == "bytes=10-"
    remote.body = b"01234"
    leave_part(path, b"0123456789")  # longer than the file: never renamed into place
    os.remove(path)
    with caplog.at_level("WARNING"):
        dl.download_file(URL, path)
    assert pathlib.Path(path).read_bytes() == b"01234" and "from the start" in caplog.text


def test_a_206_for_another_range_starts_over(dl, remote, tmp_path):
    path = str(tmp_path / "m.safetensors")
    leave_part(path, b"0123")
    remote.answer = (206, "bytes 0-9/10", b"0123456789")  # the server answered from byte 0, not from 4
    dl.download_file(URL, path)
    assert pathlib.Path(path).read_bytes() == b"0123456789" and remote.requests[0]["range"] == "bytes=4-"


def test_a_part_of_another_url_is_not_resumed(dl, remote, tmp_path):
    path = str(tmp_path / "m.safetensors")
    with pytest.raises(Cancelled):
        dl.download_file("https://huggingface.co/o/other/resolve/main/m.safetensors", path, interrupt=stop_after(1))
    remote.requests.clear()
    dl.download_file(URL, path)
    assert pathlib.Path(path).read_bytes() == b"0123456789" and remote.requests == [{"range": None, "if_range": None}]


@pytest.mark.parametrize("record", [None, '{"url": "https://hugg'])  # v2.1.1 wrote none; one cut while written
def test_a_part_without_a_readable_record_starts_over_and_says_so(dl, remote, tmp_path, caplog, record):
    (tmp_path / "models").mkdir()
    path = str(tmp_path / "models" / "m.safetensors")
    pathlib.Path(path + ".part").write_bytes(b"abcd")  # nothing says which file these bytes are the start of
    if record is not None:
        pathlib.Path(path + ".part.meta").write_text(record, encoding="utf-8")
    with caplog.at_level("WARNING"):
        dl.download_file(URL, path)
    assert pathlib.Path(path).read_bytes() == b"0123456789" and remote.requests == [{"range": None, "if_range": None}]
    assert "no record" in caplog.text and "from the start" in caplog.text and "m.safetensors.part" in caplog.text
    assert os.listdir(tmp_path / "models") == ["m.safetensors"]  # the .part's record, if any, gone with it


@pytest.mark.parametrize("suffix", [".part", ".part.meta"])
@pytest.mark.parametrize("planted", [b"", None])  # a link to a file there, a link to none yet
def test_a_part_or_its_record_that_is_a_link_out_stops_before_anything_is_fetched(dl, remote, tmp_path, suffix, planted):
    folder, elsewhere = tmp_path / "models", tmp_path / "elsewhere"
    folder.mkdir()
    elsewhere.mkdir()
    if planted is not None:
        (elsewhere / "planted").write_bytes(planted)
    path = str(folder / "m.safetensors")
    os.symlink(elsewhere / "planted", path + suffix)
    with pytest.raises(ValueError, match=f"m.safetensors{re.escape(suffix)} is a link that leads out of its folder"):
        dl.download_file(URL, path)
    assert remote.requests == [] and os.listdir(folder) == ["m.safetensors" + suffix]
    assert os.listdir(elsewhere) == ([] if planted is None else ["planted"])
    assert planted is None or (elsewhere / "planted").read_bytes() == planted


# --- one writer per file ---------------------------------------------------------------------------------


def held_remote(remote, monkeypatch):
    """remote's replies held until the returned gate is set; `entered` is set at the first request."""
    gate, entered, reply = threading.Event(), threading.Event(), remote.open

    def held(req, timeout=None):
        entered.set()
        assert gate.wait(10)
        return reply(req, timeout)

    monkeypatch.setattr(remote, "open", held)
    return gate, entered


def test_a_second_writer_of_a_file_waits_and_fetches_nothing(dl, remote, tmp_path, monkeypatch, caplog):
    path = str(tmp_path / "m.safetensors")
    gate, entered = held_remote(remote, monkeypatch)
    first = threading.Thread(target=dl.download_file, args=(URL, path))
    with caplog.at_level("INFO"):
        first.start()
        assert entered.wait(10)
        second = threading.Thread(target=dl.download_file, args=(URL, str(tmp_path / "." / "m.safetensors")))
        second.start()
        second.join(0.3)
        assert second.is_alive()  # the same file by another spelling: waiting, not writing the same .part
        gate.set()
        first.join(10)
        second.join(10)
    assert not first.is_alive() and not second.is_alive()
    assert pathlib.Path(path).read_bytes() == b"0123456789" and len(remote.requests) == 1
    assert "m.safetensors is being downloaded already" in caplog.text and "m.safetensors is there already" in caplog.text


def test_an_interrupt_ends_the_wait_for_another_writer(dl, remote, tmp_path, monkeypatch):
    path = str(tmp_path / "m.safetensors")
    gate, entered = held_remote(remote, monkeypatch)
    first = threading.Thread(target=dl.download_file, args=(URL, path))
    first.start()
    assert entered.wait(10)
    try:
        with pytest.raises(Cancelled):
            dl.download_file(URL, path, interrupt=stop_after(1))
    finally:
        gate.set()
        first.join(10)
    assert pathlib.Path(path).read_bytes() == b"0123456789" and len(remote.requests) == 1


def test_progress_log_steps_at_most_every_5_seconds_then_the_end_once(dl, monkeypatch, caplog):
    """ProgressLog: no 0% line; a new 10% step logs once 5 s have passed since the previous line or the start; the end
    (downloaded == total, which _fetch reports again after the rename) logs the size and the time once."""
    clock = [100.0]
    monkeypatch.setattr(dl.time, "monotonic", lambda: clock[0])
    log = dl.ProgressLog("m.safetensors")
    total = 1000 * 10**6
    with caplog.at_level("INFO"):
        for t, done in ((100.5, 1), (102.0, 150), (105.5, 240), (106.0, 390), (111.0, 420), (111.5, 990)):
            clock[0] = t
            log(done * 10**6, total)
        clock[0] = 112.0
        log(total, total)
        log(total, total)
    assert caplog.messages == ["[BCNodes] m.safetensors 20% (240/1000 MB)", "[BCNodes] m.safetensors 40% (420/1000 MB)",
                               "[BCNodes] m.safetensors downloaded: 1000 MB in 12.0 s"]


def test_progress_log_without_a_size_logs_only_the_end(dl, monkeypatch, caplog):
    """A server that sends no Content-Length (total 0): no step lines; _fetch's last call gives the size."""
    clock = [0.0]
    monkeypatch.setattr(dl.time, "monotonic", lambda: clock[0])
    log = dl.ProgressLog("m.safetensors")
    with caplog.at_level("INFO"):
        for t in (10.0, 20.0):
            clock[0] = t
            log(int(t) * 10**6, 0)
        log(30 * 10**6, 30 * 10**6)
    assert caplog.messages == ["[BCNodes] m.safetensors downloaded: 30 MB in 20.0 s"]
