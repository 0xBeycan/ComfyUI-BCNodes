"""Model downloader.

    BC_AutoModelDownloader (Auto Model Downloader)

Each line on the node is a model URL, a directory under ComfyUI/models and two
flags: "HF token needed" (gated Hugging Face repos) and "Civitai token needed".
The node has two halves:

  * the node itself — when the prompt runs it fetches whatever is missing, so
    a workflow queued through the API (no browser) still gets its models, and
    tells every open browser which files it fetched (EVENT, "downloaded");
  * HTTP routes the frontend (web/js/auto_model_downloader.js) uses to check
    what is missing, start a download job, follow it and remember that the
    first-open prompt was already answered.

`server` and `aiohttp` are loaded long before custom nodes, so importing them
here costs nothing; the import is guarded so the module also loads outside
ComfyUI (tests), where the routes are simply not registered. libs/download.py
and pipelines/model_download.py are imported inside the functions that use
them, `folder_paths` inside those modules' functions.
"""

import collections
import hashlib
import logging
import shutil
import threading
import time

try:
    from server import PromptServer  # first: missing outside ComfyUI, so aiohttp is never touched there
    from aiohttp import web
except ImportError:
    PromptServer = None
    web = None

EVENT = "bcnodes.downloader"
PARALLEL_FILES = 3  # the files a job downloads at once


# ---------------------------------------------------------------------------
# Background job driven from the frontend
# ---------------------------------------------------------------------------

class _Job:
    lock = threading.Lock()
    current = None  # {"id", "items", "index", "running", "errors", "progress"}

    @classmethod
    def snapshot(cls):
        job = cls.current
        if job is None:
            return {"running": False}
        return {
            "running": job["running"], "id": job["id"], "index": job["index"], "count": len(job["items"]),
            "files": [i["filename"] for i in job["items"]], "errors": job["errors"], "progress": job["progress"],
        }


def _send(data):
    instance = getattr(PromptServer, "instance", None)
    if instance is not None:
        instance.send_sync(EVENT, data)


def _download_item(item, on_progress, interrupt=None):
    """One resolved item, announced on the console first (the job runner and the node). libs/download writes a file
    from one thread at a time: the job, the node or another node's own download; a file another one finished
    meanwhile is not fetched again. `interrupt`: the node's (ComfyUI's interrupt check), which also ends a wait for
    another writer; never the job's (the interrupt flag belongs to the running prompt)."""
    from ..libs.download import download_file

    logging.info("[BCNodes] downloading %s -> models/%s/%s", item["url"], item["dir"], item["filename"])
    download_file(item["url"], item["path"], on_progress, interrupt=interrupt)


def _run_item(job, index, item):
    job["index"] = index
    base = {"job": job["id"], "index": index, "count": len(job["items"]), "filename": item["filename"], "dir": item["dir"]}

    def on_progress(downloaded, total):
        job["progress"] = {"downloaded": downloaded, "total": total, **base}
        _send({"event": "progress", "downloaded": downloaded, "total": total, **base})

    try:
        _download_item(item, on_progress)
        _send({"event": "file_done", **base})
    except Exception as e:  # keep going with the next file, report at the end
        job["errors"].append({"filename": item["filename"], "error": str(e)})
        logging.warning("[BCNodes] failed %s: %s", item["filename"], e)
        _send({"event": "file_error", "error": str(e), **base})


def _run_job(job):
    items = job["items"]
    todo = collections.deque(enumerate(items))

    def work():
        while True:
            try:
                index, item = todo.popleft()
            except IndexError:
                return
            _run_item(job, index, item)

    # Daemon threads, not a ThreadPoolExecutor: ComfyUI's exit would wait for the pool's downloads to end.
    threads = [threading.Thread(target=work, name="bcnodes-downloader", daemon=True) for _ in items[:PARALLEL_FILES]]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    job["running"] = False
    _send({"event": "done", "job": job["id"], "errors": job["errors"], "count": len(items)})


def start_job(items):
    with _Job.lock:
        if _Job.current is not None and _Job.current["running"]:
            return _Job.current, False
        job = {"id": hashlib.sha1(f"{time.time()}".encode()).hexdigest()[:8], "items": items, "index": 0,
               "running": True, "errors": [], "progress": None}
        _Job.current = job
    threading.Thread(target=_run_job, args=(job,), name="bcnodes-downloader", daemon=True).start()
    return job, True


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

# PromptServer.__init__ sets the class's `instance`: there is none outside a running server. The handlers take
# json_response bound here, where aiohttp is known to be imported.
_server = getattr(PromptServer, "instance", None)
if _server is not None and web is not None:
    routes = _server.routes
    json_response = web.json_response

    @routes.post("/bcnodes/downloader/check")
    async def _check(request):
        from ..libs.download import tokens_present
        from ..pipelines.model_download import describe, entries_key, missing_tokens, read_seen

        body = await request.json()
        items = describe(body.get("entries") or [])
        valid = [i for i in items if not i.get("error")]
        key = entries_key(valid)
        return json_response({
            "items": items, "key": key, "seen": key in read_seen(),
            "missing": sum(1 for i in valid if not i["exists"]), "errors": sum(1 for i in items if i.get("error")),
            "tokens": tokens_present(), "missing_tokens": missing_tokens(valid), "aria2": shutil.which("aria2c") is not None,
            "job": _Job.snapshot(),
        })

    @routes.get("/bcnodes/downloader/tokens")
    async def _tokens_get(request):
        from ..libs.download import tokens_present

        return json_response({"tokens": tokens_present()})

    @routes.post("/bcnodes/downloader/tokens")
    async def _tokens_set(request):
        from ..libs.download import SERVICE_NAMES, save_tokens, tokens_present

        body = await request.json()
        try:
            save_tokens({k: body.get(k) for k in SERVICE_NAMES if k in body})
        except (OSError, ValueError) as e:  # a token file that cannot be read is never overwritten: the UI shows why
            return json_response({"error": str(e), "tokens": tokens_present()}, status=500)
        return json_response({"tokens": tokens_present()})

    @routes.post("/bcnodes/downloader/dismiss")
    async def _dismiss(request):
        from ..pipelines.model_download import mark_seen

        body = await request.json()
        key = body.get("key")
        if key:
            mark_seen(key)
        return json_response({"ok": True})

    @routes.post("/bcnodes/downloader/start")
    async def _start(request):
        from ..pipelines.model_download import describe, entries_key, mark_seen, missing_tokens, missing_tokens_message

        body = await request.json()
        valid = [i for i in describe(body.get("entries") or []) if not i.get("error")]
        missing = [i for i in valid if not i["exists"]]
        if not missing:
            return json_response({"started": False, "reason": "nothing to download", "job": _Job.snapshot()})
        needed = missing_tokens(valid)
        if needed:
            return json_response({"started": False, "error": missing_tokens_message(needed), "missing_tokens": needed}, status=400)
        mark_seen(entries_key(valid))  # the user chose to download; no need to ask again
        job, started = start_job(missing)
        return json_response({"started": started, "job": _Job.snapshot()})

    @routes.get("/bcnodes/downloader/status")
    async def _status(request):
        return json_response({"job": _Job.snapshot()})


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class AutoModelDownloader:
    """Lists the models a workflow needs; when queued it downloads the ones that
    are missing. The lines are edited on the node (web/js/auto_model_downloader.js)
    and stored in `entries` as JSON."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"entries": ("STRING", {"default": "[]", "multiline": False})}}

    RETURN_TYPES = ()
    FUNCTION = "download"
    OUTPUT_NODE = True
    CATEGORY = "BCNodes/loaders"
    SEARCH_ALIASES = ['BCNodes', 'auto model downloader', 'download models', 'model downloader']

    @classmethod
    def IS_CHANGED(cls, entries):
        return float("nan")  # always check: a file may have been deleted meanwhile

    def download(self, entries):
        import comfy.model_management
        from comfy.utils import ProgressBar

        from ..libs.download import ProgressLog
        from ..pipelines.model_download import describe, entries_key, mark_seen, missing_tokens, missing_tokens_message, parse_entries

        items = describe(parse_entries(entries))
        # A DescribedError's message. A TypedDict is open, so "error" in an item does not rule out a DescribedItem
        # for the checker: the value's type is the test.
        errors = [error for i in items if isinstance(error := i.get("error"), str)]
        if errors:
            raise ValueError("; ".join(errors))
        missing = [i for i in items if not i["exists"]]
        needed = missing_tokens(items)
        if needed:
            raise ValueError(missing_tokens_message(needed) + " — enter it on the node or in Settings -> BCNodes -> Downloads")
        if items:
            mark_seen(entries_key(items))

        pbar = ProgressBar(max(len(missing), 1))
        fetched = []
        try:
            for item in missing:
                _download_item(item, ProgressLog(item["filename"]),
                               interrupt=comfy.model_management.throw_exception_if_processing_interrupted)
                fetched.append(item["filename"])
                pbar.update(1)
        finally:
            # The files on disk changed: every open browser checks its nodes again, as after the job's "done" (a run
            # stopped by a failure or Cancel names the files it finished first).
            if fetched:
                _send({"event": "downloaded", "files": fetched})
        if not missing:
            pbar.update(1)

        text = f"{len(items) - len(missing)}/{len(items)} present, {len(missing)} downloaded" if items else "no models listed"
        return {"ui": {"text": [text]}}


NODE_CLASS_MAPPINGS = {
    "BC_AutoModelDownloader": AutoModelDownloader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_AutoModelDownloader": "Auto Model Downloader",
}
