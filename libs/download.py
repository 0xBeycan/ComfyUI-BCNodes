"""HTTP download with resume (by aria2 where it is installed), the allowed hosts and the token store.

Tokens are entered in the UI and kept server side
(user/BCNodes/downloader_tokens.json), never in the workflow: the
downloader's Hugging Face and Civitai tokens, and the Claude node's
Anthropic API key (pipelines/claude/messages.py), which no download ever sends.
"""

import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request

CHUNK = 1 << 20
ARIA2_CONNECTIONS = 8
USER_AGENT = "ComfyUI-BCNodes"
# The only hosts the pack downloads from, and the service whose token they get. A shared workflow or a user's LM catalog
# carries its URLs, so anything else - a lookalike domain, a machine on the local network - is refused: download_file
# checks every download, whoever asks for it.
HOSTS = {"huggingface.co": "huggingface", "civitai.com": "civitai"}
# Where a listed host hands its files to by a redirect: Hugging Face's CDN, Civitai's own Cloudflare R2 account.
FILE_HOSTS = ("hf.co", "5ac0637cfd0766c97916cefa3764fbdf.r2.cloudflarestorage.com")
# The LM catalog's file name (pipelines/lm.py reads one in each model folder): its entries name files to download, so
# it is written by hand and never downloaded.
CATALOG_FILE = "models.yaml"


def _domain(url, domains):
    """The one of `domains` that is url's exact host or a parent of it; None for any other host or scheme."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https"):
        return None
    return next((d for d in domains if host == d or host.endswith("." + d)), None)


def service_of(url):
    """The HOSTS service for url's exact host or a subdomain of it, else None."""
    domain = _domain(url, HOSTS)
    return HOSTS[domain] if domain else None


def check_not_catalog(name):
    """ValueError for a file name that is the LM catalog's (casefold: a file system may ignore letter case)."""
    if name.casefold() == CATALOG_FILE:
        raise ValueError(f"{name} is an LM catalog, whose entries name files to download: the pack never downloads one. "
                         "Write it by hand")


# The token store's services. "anthropic" is the Claude node's API key: it has no HOSTS entry, so a
# download never gets it.
SERVICE_NAMES = {"huggingface": "Hugging Face", "civitai": "Civitai", "anthropic": "Anthropic"}


def user_file(name):
    import folder_paths

    return os.path.join(folder_paths.get_user_directory(), "BCNodes", name)


def tokens_file():
    return user_file("downloader_tokens.json")


def _load_tokens(path):
    """The stored tokens; {} when there is no file. ValueError naming the file when it exists but cannot be read."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise ValueError(f"the token file {path} cannot be read ({type(e).__name__}: {e}): fix or delete it, then enter "
                         "the tokens again") from e
    if not isinstance(data, dict):
        raise ValueError(f"the token file {path} does not hold a JSON object: fix or delete it, then enter the tokens again")
    return {k: v for k, v in data.items() if k in SERVICE_NAMES and isinstance(v, str) and v}


_reported = set()  # what the console was told once: the token file's errors (read every check and download), no aria2


def read_tokens():
    """The stored tokens; {} without a file, and {} with a console warning (once per error) for a file that cannot
    be read: every download then runs without a token, and Claude without its key."""
    try:
        return _load_tokens(tokens_file())
    except ValueError as e:
        if str(e) not in _reported:
            _reported.add(str(e))
            logging.warning("[BCNodes] %s; until then no download gets a token and Claude has no key", e)
        return {}


def save_tokens(update):
    """Merges {service: token}; an empty string removes that token. ValueError, the file left as it is, when the
    token file exists but cannot be read: rewriting it would drop every other token it holds. The file is written
    whole (a temp file renamed over it) and is owner-only from its creation."""
    path = tokens_file()
    tokens = _load_tokens(path)
    for service, value in update.items():
        if service not in SERVICE_NAMES:
            continue
        value = (value or "").strip()
        if value:
            tokens[service] = value
        else:
            tokens.pop(service, None)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    _remove(tmp)  # left by a crash: O_EXCL then creates the file with this mode, never keeps an older one's
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump(tokens, f)
    os.replace(tmp, path)
    return tokens


def _remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def tokens_present():
    tokens = read_tokens()
    return {s: bool(tokens.get(s)) for s in SERVICE_NAMES}


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _auth(url):
    headers = {"User-Agent": USER_AGENT}
    tokens = read_tokens()
    service = service_of(url)
    token = tokens.get(service) if service else None
    if token and (service == "huggingface" or (service == "civitai" and "token=" not in url)) and url[:7].lower() == "http://":
        url = "https://" + url[7:]  # a stored token is sent over TLS only: same host, path and query
    if token and service == "huggingface":
        headers["Authorization"] = f"Bearer {token}"
    if token and service == "civitai" and "token=" not in url:
        url += ("&" if "?" in url else "?") + "token=" + urllib.parse.quote(token)
    return url, headers


class _ListedRedirects(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to one of HOSTS or FILE_HOSTS. urllib copies every
    request header to a redirect target, whatever its host: the token stays with
    the host it was sent to; huggingface.co hands file bodies to a CDN on another
    host, which does not need it (signed URL)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if _domain(newurl, (*HOSTS, *FILE_HOSTS)) is None:
            fp.close()  # not followed: its connection is closed here
            # Only the host: the link may be signed, and opens the file by itself.
            raise ValueError(f"{_host(req.full_url)} redirects to {_host(newurl)}, which is not a host the pack downloads "
                             f"from ({', '.join((*HOSTS, *FILE_HOSTS))}): not followed")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlparse(newurl).hostname != urllib.parse.urlparse(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


def _content_range(value):
    """(first byte, file size) of a Content-Range header ("bytes 4-9/10", "bytes */10"), each None where it gives none."""
    m = re.fullmatch(r"\s*bytes\s+(?:(\d+)-\d+|\*)/(\d+|\*)\s*", value or "")
    if m is None:
        return None, None
    return (int(m[1]) if m[1] else None), (int(m[2]) if m[2] != "*" else None)


def _validator(headers):
    """The response's strong ETag, else its Last-Modified (both are what If-Range takes), else None."""
    etag = headers.get("ETag")
    return etag if etag and not etag.startswith("W/") else headers.get("Last-Modified")


def _read_record(meta):
    """{"url", "validator"} of the download a .part came from, or None: no record (a .part v2.1.1 left, or another
    program's), or one that cannot be read (its write was cut short)."""
    try:
        with open(meta, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _start_over(part, meta, url, why):
    """Drops a .part that does not fit url's file and its record, with a console line; -> 0, the bytes kept."""
    logging.warning("[BCNodes] %s not resumed (%s): downloading %s from the start", os.path.basename(part), why, url)
    _remove(part)
    _remove(meta)
    return 0


# One lock per file (its realpath), across every thread that downloads: the downloader's job, a node's download, and
# ComfyUI-BCVideoNodes', which downloads some of the same files and finds these locks in sys.modules.
_WRITERS = sys.modules.setdefault("bc_packs_downloads", types.ModuleType("bc_packs_downloads")).__dict__.setdefault("locks", {})


class ProgressLog:
    """A download's console progress under `label`, as download_file's on_progress: a line at a new 10% step once
    `every` seconds have passed since the previous line (or the start), so a file that comes in a few seconds gets
    none and a slow one at most ten; no 0% line (the start line names the download). The end (downloaded == total,
    or the call _fetch makes when the file is complete) logs the size and the time once."""

    def __init__(self, label, every=5.0):
        self.label, self.every = label, every
        self.start = self.last = time.monotonic()
        self.step, self.done = 0, False

    def __call__(self, downloaded, total):
        now = time.monotonic()
        if total and downloaded >= total:
            if not self.done:
                self.done = True
                logging.info("[BCNodes] %s downloaded: %.0f MB in %.1f s", self.label, total / 1e6, now - self.start)
            return
        step = int(10 * downloaded / total) if total else 0
        if step > self.step and now - self.last >= self.every:
            self.step, self.last = step, now
            logging.info("[BCNodes] %s %d%% (%.0f/%.0f MB)", self.label, step * 10, downloaded / 1e6, total / 1e6)


def download_file(url, path, on_progress=None, interrupt=None):
    """Every download of the pack. A url off HOSTS, or a path that is an LM catalog's, is a ValueError before anything
    is fetched or written. Streams url into path via path + ".part" (_fetch), one writer per file: a call for a file
    another thread is writing (the downloader's job, a node's own download) waits for it, then finds the file there and fetches
    nothing (two writers would interleave their bytes in one .part); a file already at `path` is not fetched again.
    on_progress(downloaded, total). interrupt(): called after each chunk and while waiting, raises to stop
    (ComfyUI's Cancel); the .part and its record stay, so the next call resumes."""
    name = os.path.basename(path)
    if service_of(url) is None:
        raise ValueError(f"{url} is not on a host the pack downloads from ({', '.join(HOSTS)}): put {name} into "
                         f"{os.path.dirname(path)} by hand")
    check_not_catalog(name)
    lock = _WRITERS.setdefault(os.path.realpath(path), threading.Lock())
    if not lock.acquire(blocking=False):
        logging.info("[BCNodes] %s is being downloaded already (the downloader's job or a node): waiting for it", name)
        while not lock.acquire(timeout=0.5):
            if interrupt is not None:
                interrupt()
    try:
        if os.path.isfile(path):
            logging.info("[BCNodes] %s is there already: not downloaded again", name)
            return
        _fetch(url, path, on_progress, interrupt)
    finally:
        lock.release()


def _fetch(url, path, on_progress, interrupt, plain=False):
    """download_file's transfer. A previous .part is resumed only while it fits: its record (path + ".part.meta": the
    URL and the server's validator, ETag or Last-Modified) names this url, and the range is asked with If-Range, so a
    file changed since comes whole. A .part that does not fit (no readable record, another URL, a changed file,
    longer than the file, a range the server starts elsewhere) is downloaded again from the start, with a console
    line: bytes nothing vouches for never become part of a model file. A .part or record that is a link leading out
    of the file's folder is a ValueError naming it, before anything is fetched, read or written.

    A file the host hands to another host (Hugging Face and Civitai both do, with a link of its own) is aria2's to
    transfer where aria2c is installed and no .part is there to go on from. plain: not by aria2, which could not
    fetch the file."""
    from .files import check_in_folder  # here, not at the top: this module loads at the pack's import

    os.makedirs(os.path.dirname(path), exist_ok=True)
    part, meta = path + ".part", path + ".part.meta"
    check_in_folder((part, meta), os.path.dirname(path), "The download's file")
    request_url, headers = _auth(url)  # url itself stays token-free: it goes into every message below

    have = os.path.getsize(part) if os.path.isfile(part) else 0
    record = _read_record(meta) if have else None
    if have and (record is None or record.get("url") != url):
        why = "no record of the URL and file it came from" if record is None else f"it came from {record.get('url')}"
        have, record = _start_over(part, meta, url, why), None
    if have:
        headers["Range"] = f"bytes={have}-"
        if record is not None and record.get("validator"):
            headers["If-Range"] = record["validator"]

    req = urllib.request.Request(request_url, headers=headers)
    try:
        resp = urllib.request.build_opener(_ListedRedirects).open(req, timeout=60)
    except urllib.error.HTTPError as e:
        e.close()  # the error holds the server's response open; only its status and headers are read
        if e.code == 416 and have:  # nothing after the .part's end
            size = _content_range(e.headers.get("Content-Range"))[1]
            if size == have:  # the .part is the whole file
                return _finish(part, meta, path)
            _start_over(part, meta, url, f"it holds {have} bytes, the file {'?' if size is None else size}")
            return _fetch(url, path, on_progress, interrupt)
        hint = ""
        if e.code in (401, 403):
            service = service_of(url)
            hint = f" ({SERVICE_NAMES[service]} token missing or not accepted)" if service else ""
        raise RuntimeError(f"HTTP {e.code} for {url}{hint}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"cannot reach {url}: {e.reason}") from e

    with resp:
        if resp.headers.get("Content-Type", "").startswith("text/html"):
            raise RuntimeError(f"{url} returned a web page instead of a file (login or consent required?)")
        validator = _validator(resp.headers)
        handed_over = not (plain or have) and validator and _host(resp.url) != _host(request_url)
        aria2 = _aria2c() if handed_over else None
        length = resp.headers.get("Content-Length")
        total = int(length) + (have if resp.status == 206 else 0) if length else 0
        if aria2 and validator:
            pieces = f"{part}.pieces-{re.sub(r'[^0-9A-Za-z]', '', validator)}"
            check_in_folder((pieces, pieces + ".aria2"), os.path.dirname(path), "The download's file")
            kept = os.path.isfile(pieces)
            link = resp.url
            resp.close()
            try:
                received = _aria2(aria2, link, pieces, total, on_progress, interrupt)
                if received is not None:
                    os.replace(pieces, part)
            except Aria2Error as e:
                if kept:
                    raise RuntimeError(f"{e} for {url} (run again to resume)") from e
                logging.warning("[BCNodes] %s for %s: downloading it over one connection", e, url)
                received, plain = None, True
        else:
            kept = _kept(resp, url, part, meta, have)
            received = None if kept is None else _receive(resp, part, kept, total, on_progress, interrupt)
    if received is None:  # a range the .part cannot take, a link that ran out on aria2: asked again
        return _fetch(url, path, on_progress, interrupt, plain)
    downloaded, total = received
    if total and downloaded < total:
        raise RuntimeError(f"connection closed early for {url}: {downloaded}/{total} bytes (run again to resume)")
    _finish(part, meta, path)
    if on_progress:
        on_progress(downloaded, total or downloaded)


def _finish(part, meta, path):
    """The whole .part becomes the file; its record goes, and any pieces aria2 left of the file."""
    os.replace(part, path)
    _remove(meta)
    for pieces in glob.glob(glob.escape(part) + ".pieces-*"):
        _remove(pieces)


def _host(url):
    return urllib.parse.urlparse(url).hostname


def _kept(resp, url, part, meta, have):
    """The .part's bytes the response goes on from: `have`, or 0 when the server sent the whole file (a new .part,
    its record written first). None, the .part dropped, for a range that starts elsewhere than at `have`."""
    if have and resp.status == 206:
        start = _content_range(resp.headers.get("Content-Range"))[0]
        if start != have:
            _start_over(part, meta, url, f"the server sent the range from byte {start}, not {have}")
            return None
    elif have:
        have = _start_over(part, meta, url, "the server sent the whole file: it changed since, or takes no ranges")
    if not have:
        with open(meta, "w", encoding="utf-8") as f:
            json.dump({"url": url, "validator": _validator(resp.headers)}, f)
    return have


def _aria2c():
    """aria2's program, or None, said on the console once."""
    program = shutil.which("aria2c")
    if program is None and "aria2" not in _reported:
        _reported.add("aria2")
        logging.info("[BCNodes] aria2 is not installed: each file downloads over one connection. Installed (apt install "
                     "aria2, brew install aria2), it downloads them faster")
    return program


_ARIA2_PROGRESS = re.compile(r"\[#\w+ (\d+)B?/(\d+)B?\b")


class Aria2Error(RuntimeError):
    """aria2 fetched nothing."""


def _aria2(program, link, pieces, total, on_progress, interrupt):
    """aria2's transfer of `link` into the file `pieces`, over ARIA2_CONNECTIONS connections, going on from what it
    holds; -> (its bytes, `total`). None when it failed after it fetched something: the link ran out, and _fetch asks
    for a new one. `link` is the one the host answered with: the token is not in it, but it opens the file by itself,
    so aria2 reads it from stdin (a command line is public on the machine) and no message names it.

    The file has holes until it is whole: only aria2, with the control file it keeps beside it, can go on from it,
    never a plain download, this pack's or ComfyUI-BCVideoNodes', which goes on from a .part's size. So it is never
    the .part: it is <file>.part.pieces-<the validator>, the name ComfyUI-BCVideoNodes gives it too."""
    folder, name = os.path.split(pieces)
    if not name.isprintable():  # it goes into aria2's input below, where a line break would start another option
        raise Aria2Error(f"aria2 cannot take the file name {name!r}")
    command = [program, "--no-conf=true", "--no-netrc=true", "--follow-torrent=false", "--follow-metalink=false",
               "--input-file=-", f"--dir={folder}", "--auto-file-renaming=false",
               "--allow-overwrite=true",  # pieces without their control file: from the start
               "--file-allocation=none", f"--split={ARIA2_CONNECTIONS}",
               f"--max-connection-per-server={ARIA2_CONNECTIONS}", f"--stop-with-process={os.getpid()}",
               "--human-readable=false", "--summary-interval=0", "--download-result=hide", "--console-log-level=error",
               "--stderr=true"]  # into a pipe, its stdout holds the progress lines back until it ends
    first, downloaded, error = None, 0, ""
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as aria2:
        assert aria2.stdin is not None and aria2.stdout is not None
        try:
            aria2.stdin.write(f"{link}\n out={name}\n")
            aria2.stdin.close()
            for line in aria2.stdout:  # its progress line, once a second
                found = _ARIA2_PROGRESS.search(line)
                if found:
                    downloaded = int(found[1])
                    first = downloaded if first is None else first
                    if on_progress:
                        on_progress(downloaded, total)
                elif "errorCode=" in line and "URI=" not in line:
                    error = line.split("errorCode=", 1)[1].strip()
                if interrupt is not None:
                    interrupt()
        except BaseException:
            aria2.terminate()  # it writes its control file, then ends
            aria2.wait()
            raise
    if aria2.returncode == 0:
        return os.path.getsize(pieces), total
    error = f"aria2 stopped (error {error or aria2.returncode})"
    if first is None or downloaded <= first:
        raise Aria2Error(error)
    logging.warning("[BCNodes] %s: %s is asked for again and goes on", error, name.rsplit(".part", 1)[0])
    return None


def _receive(resp, part, have, total, on_progress, interrupt):
    """Writes the response body after the .part's first `have` bytes; -> (bytes in the .part, `total`)."""
    downloaded = have
    last = 0.0
    with open(part, "ab" if have else "wb") as f:
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            now = time.monotonic()
            if on_progress and (now - last >= 0.5 or downloaded == total):
                last = now
                on_progress(downloaded, total)
            if interrupt is not None:
                interrupt()
    return downloaded, total
