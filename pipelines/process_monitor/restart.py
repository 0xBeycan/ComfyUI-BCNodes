"""Restart ComfyUI in place: the process replaced by a new one started with the same command line in the same working
directory, as ComfyUI-Manager's reboot did (the built-in manager has none).

Refused (Busy) while a prompt runs or waits in the queue, or while a full clear runs. Once it is accepted the prompt
queue stays held (its lock: no prompt starts and a POST /prompt waits) until the process is replaced, so nothing
queued after the check is lost without a word. The route answers first; the process is replaced once that answer is
sent, or ANSWER_WAIT_S later at the latest.

The command line is `sys.orig_argv`, the interpreter's own arguments included (`python -s main.py --listen ...`,
`python -m ...`): argv[0] stays as it was started, which a launcher or a container that finds ComfyUI by its command
line relies on; `sys.executable` is the program run. On Linux and macOS os.execv replaces the process: the same PID,
the same parent (a container's init, a supervisor), sockets closed (Python opens them non-inheritable), the working
directory kept. On Windows os.execv starts a new process and ends this one, and it joins the arguments into one
command line without quoting them: each is quoted (subprocess.list2cmdline) and `--windows-standalone-build`, which
opens a browser tab at every start, is left out, as ComfyUI-Manager does. Under comfy-cli (`__COMFY_CLI_SESSION__`)
the process ends after leaving comfy-cli's `.reboot` file, and comfy-cli starts ComfyUI again, as with
ComfyUI-Manager.

The probe is the node layer's adapter over ComfyUI's server (clear.py's): busy(action) -> message or None,
hold() -> the prompt queue's lock.
"""

import logging
import os
import subprocess
import sys
import threading
from concurrent.futures import Future

from .clear import Busy

ANSWER_WAIT_S = 2.0  # the longest the restart waits for the route's answer to be sent
STANDALONE_FLAG = "--windows-standalone-build"
COMFY_CLI_SESSION = "__COMFY_CLI_SESSION__"


def restart_command(argv, platform):
    """The arguments os.execv gets for `argv` (sys.orig_argv) on `platform` (sys.platform)."""
    if platform.startswith("win32"):
        return [subprocess.list2cmdline([arg]) for arg in argv if arg != STANDALONE_FLAG]
    return list(argv)


def flush_logs():
    """Everything logged so far written out: os.execv and os._exit drop what a buffer still holds."""
    for handler in logging.getLogger().handlers:
        handler.flush()
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.flush()


def restart_process():
    """Replace this process with ComfyUI started again; returns only when os.execv fails (it raises then)."""
    logging.info("[BCNodes] Restart ComfyUI: %s", " ".join(sys.orig_argv))
    flush_logs()
    session = os.environ.get(COMFY_CLI_SESSION)
    if session:
        with open(session + ".reboot", "w"):
            pass
        os._exit(0)
    os.execv(sys.executable, restart_command(sys.orig_argv, sys.platform))


def start(probe, clear):
    """-> (decided, answered). `decided` (a concurrent Future) resolves to None once the restart is certain, or raises
    Busy (nothing done); set `answered` once the client has its answer: the process is replaced then."""
    decided, answered = Future(), threading.Event()
    threading.Thread(target=_run, args=(probe, clear, decided, answered), name="BCNodes restart", daemon=True).start()
    return decided, answered


def _run(probe, clear, decided, answered):
    try:
        with probe.hold(), clear.excluded():
            message = probe.busy("restart")
            if message:
                raise Busy(message)
            decided.set_result(None)
            answered.wait(ANSWER_WAIT_S)
            restart_process()
    except Exception as e:
        if not decided.done():
            decided.set_exception(e)
        else:  # os.execv failed: this process goes on as it was
            logging.exception("[BCNodes] Restart ComfyUI failed; ComfyUI keeps running. Restart it by hand.")
