"""HTTP download with resume, the allowed hosts and the token store.

Tokens are entered in the UI and kept server side
(user/BCNodes/downloader_tokens.json), never in the workflow: the
downloader's Hugging Face and Civitai tokens, and the Claude node's
Anthropic API key (pipelines/claude/messages.py), which no download ever sends.
"""

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

CHUNK = 1 << 20
USER_AGENT = "ComfyUI-BCNodes"
# The only hosts a line may download from, and the service whose token they get.
# A shared workflow carries its URLs, so anything else - a lookalike domain, a
# machine on the local network - is refused.
HOSTS = {"huggingface.co": "huggingface", "civitai.com": "civitai"}


def service_of(url):
    """The HOSTS service for url's exact host or a subdomain of it, else None."""
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    for domain, service in HOSTS.items():
        if host == domain or host.endswith("." + domain):
            return service
    return None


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


_reported = set()  # the token file errors already logged: read_tokens runs on every check and every download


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


class _StripAuthOnHostChange(urllib.request.HTTPRedirectHandler):
    """urllib copies every request header to a redirect target, whatever its host.
    The token stays with the host it was sent to; huggingface.co hands file
    bodies to a CDN on another host, which does not need it (signed URL)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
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
    """{"url", "validator"} of the download a .part came from, or None (no record: a .part of an older pack)."""
    try:
        with open(meta, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _start_over(part, meta, url, why):
    """Drops a .part that does not fit url's file, and its record, with a console line; -> 0, the bytes kept."""
    logging.warning("[BCNodes] %s not resumed (%s): downloading %s from the start", os.path.basename(part), why, url)
    _remove(part)
    _remove(meta)
    return 0


# One lock per file (its realpath), across every thread that downloads: the downloader's job, a node's download.
_WRITERS_GUARD = threading.Lock()
_WRITERS = {}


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
    """Streams url into path via path + ".part" (_fetch), one writer per file: a call for a file another thread is
    writing (the downloader's job, a node's own download) waits for it, then finds the file there and fetches
    nothing (two writers would interleave their bytes in one .part); a file already at `path` is not fetched again.
    on_progress(downloaded, total). interrupt(): called after each chunk and while waiting, raises to stop
    (ComfyUI's Cancel); the .part and its record stay, so the next call resumes."""
    name = os.path.basename(path)
    with _WRITERS_GUARD:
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


def _fetch(url, path, on_progress, interrupt):
    """download_file's transfer. A previous .part is resumed only while it fits: its record (path + ".part.meta": the
    URL and the server's validator, ETag or Last-Modified) names this url, and the range is asked with If-Range, so a
    file changed since comes whole. A .part that does not fit (another URL, a changed file, longer than the file, a
    range the server starts elsewhere) is downloaded again from the start, with a console line. A .part without a
    record (one an older pack left, or whose record could not be written) is resumed unchecked, with a console
    line: only the 416 size and the 206 start below guard it. A .part or record that is a link leading out of the
    file's folder is a ValueError naming it, before anything is fetched, read or written."""
    from .files import check_in_folder  # here, not at the top: this module loads at the pack's import

    os.makedirs(os.path.dirname(path), exist_ok=True)
    part, meta = path + ".part", path + ".part.meta"
    check_in_folder((part, meta), os.path.dirname(path), "The download's file")
    request_url, headers = _auth(url)  # url itself stays token-free: it goes into every message below

    have = os.path.getsize(part) if os.path.isfile(part) else 0
    record = _read_record(meta) if have else None
    if record is not None and record.get("url") != url:
        have, record = _start_over(part, meta, url, f"it came from {record.get('url')}"), None
    if have and record is None:
        logging.warning("[BCNodes] %s has no record of the URL and file it came from (an older pack's download, or "
                        "its record could not be written): resumed at byte %d unchecked; delete it to download %s "
                        "from the start", os.path.basename(part), have, url)
    if have:
        headers["Range"] = f"bytes={have}-"
        if record is not None and record.get("validator"):
            headers["If-Range"] = record["validator"]

    req = urllib.request.Request(request_url, headers=headers)
    try:
        resp = urllib.request.build_opener(_StripAuthOnHostChange).open(req, timeout=60)
    except urllib.error.HTTPError as e:
        e.close()  # the error holds the server's response open; only its status and headers are read
        if e.code == 416 and have:  # nothing after the .part's end
            size = _content_range(e.headers.get("Content-Range"))[1]
            if size == have:  # the .part is the whole file
                os.replace(part, path)
                _remove(meta)
                return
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
        received = _receive(resp, url, part, meta, have, on_progress, interrupt)
    if received is None:  # a range the .part cannot take: asked again for the whole file
        return _fetch(url, path, on_progress, interrupt)
    downloaded, total = received
    if total and downloaded < total:
        raise RuntimeError(f"connection closed early for {url}: {downloaded}/{total} bytes (run again to resume)")
    os.replace(part, path)
    _remove(meta)
    if on_progress:
        on_progress(downloaded, total or downloaded)


def _receive(resp, url, part, meta, have, on_progress, interrupt):
    """Writes the response body after the .part's first `have` bytes, or into a new .part (its record written first)
    when the server sent the whole file; -> (bytes in the .part, the file size or 0). None, the .part dropped, for a
    range that starts elsewhere than at `have`."""
    if resp.headers.get("Content-Type", "").startswith("text/html"):
        raise RuntimeError(f"{url} returned a web page instead of a file (login or consent required?)")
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
    length = resp.headers.get("Content-Length")
    total = (int(length) + have) if length else 0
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
