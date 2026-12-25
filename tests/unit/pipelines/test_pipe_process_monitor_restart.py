"""Restart ComfyUI (pipelines/process_monitor/restart.py): the command line per platform, the logs flushed before the
process is replaced, comfy-cli's reboot file. os.execv and os._exit are replaced by recorders: the test process is never
replaced. The route on ComfyUI's real prompt queue (refused while busy, os.execv with sys.executable and sys.orig_argv):
tests/unit/nodes/test_node_process_monitor_runtime.py."""

import logging
import os
import subprocess
import sys

import pytest

ARGV = ["python", "-s", "main.py", "--listen", "0.0.0.0", "--output-directory", "/path/with space"]


@pytest.fixture
def restart(bcnodes):
    return bcnodes["pipelines.process_monitor.restart"]


def test_linux_and_macos_get_the_command_line_unchanged(restart):
    for platform in ("linux", "darwin"):
        assert restart.restart_command(ARGV, platform) == ARGV


def test_windows_gets_each_argument_quoted_and_the_standalone_flag_left_out(restart):
    """os.execv on Windows joins the arguments with spaces and the new process splits them again; the standalone flag
    opens a browser tab at every start (ComfyUI-Manager leaves it out too)."""
    argv = [r"C:\ComfyUI portable\python_embeded\python.exe", "-s", r"ComfyUI\main.py", "--windows-standalone-build",
            "--output-directory", r"D:\my outputs"]
    command = restart.restart_command(argv, "win32")
    assert command == [r'"C:\ComfyUI portable\python_embeded\python.exe"', "-s", r"ComfyUI\main.py",
                       "--output-directory", r'"D:\my outputs"']
    # joined as Windows joins them, the arguments come back as they were, the flag left out
    assert " ".join(command) == subprocess.list2cmdline(
        [a for a in argv if a != "--windows-standalone-build"])


class Recorder(logging.Handler):
    """A handler that records its flushes into the shared event list."""

    def __init__(self, events):
        super().__init__()
        self.events = events

    def emit(self, record):
        pass

    def flush(self):
        self.events.append("flush")


@pytest.fixture
def events(monkeypatch):
    """The order of the log flushes, os.execv and os._exit: os.execv(path, args) records ("execv", path, args),
    os._exit(code) records ("exit", code) and then stops the call (as the real one never returns)."""
    seen = []
    handler = Recorder(seen)
    logging.getLogger().addHandler(handler)

    class Exited(Exception):
        pass

    def exit_(code):
        seen.append(("exit", code))
        raise Exited

    monkeypatch.setattr(os, "execv", lambda path, args: seen.append(("execv", path, list(args))))
    monkeypatch.setattr(os, "_exit", exit_)
    monkeypatch.setattr(sys, "orig_argv", ARGV)
    monkeypatch.delenv("__COMFY_CLI_SESSION__", raising=False)
    yield seen, Exited
    logging.getLogger().removeHandler(handler)


def test_the_logs_are_flushed_then_the_process_replaced_with_its_own_command_line(restart, events, monkeypatch):
    seen, _ = events
    monkeypatch.setattr(sys, "platform", "linux")
    restart.restart_process()
    assert "flush" in seen and seen[-1] == ("execv", sys.executable, ARGV) and seen.index("flush") < len(seen) - 1, seen


def test_under_comfy_cli_the_reboot_file_is_left_and_the_process_ends(restart, events, monkeypatch, tmp_path):
    """comfy-cli starts ComfyUI again when it finds <session>.reboot after the process ended."""
    seen, exited = events
    session = tmp_path / "session"
    monkeypatch.setenv("__COMFY_CLI_SESSION__", str(session))
    with pytest.raises(exited):
        restart.restart_process()
    assert (tmp_path / "session.reboot").is_file() and seen[-1] == ("exit", 0) \
        and not any(isinstance(e, tuple) and e[0] == "execv" for e in seen), seen
