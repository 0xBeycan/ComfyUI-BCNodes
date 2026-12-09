"""Console lines a prompt would repeat with nothing new: each distinct line once per prompt.

A sampler-run wrapper (Krea 2 Shift, Qwen Image Shift, Patch Sage Attention) logs its setting at the start of every
sampler run, and one prompt holds many runs of the same model at the same setting: a Detailer's regions, a stage
sampler's passes, a batch of prompts in one queue entry. ComfyUI sets the executing node's context (core's
comfy_execution.utils, the one place the pack reads it) while a node runs, its sampler runs included; the prompt id
there keys the lines already logged. Outside a node (a test, a call from no prompt) every line is logged.
"""

import logging
import threading

class _Seen:
    """The lines the running prompt has logged."""

    lock = threading.Lock()
    prompt: str | None = None
    lines: set[str] = set()


def prompt_id():
    """The id of the prompt whose node is running in this context, or None outside one."""
    from comfy_execution.utils import get_executing_context

    context = get_executing_context()
    return None if context is None else context.prompt_id


def info_once_per_prompt(line):
    """Logs `line` at INFO unless the running prompt has logged the same line already."""
    prompt = prompt_id()
    if prompt is not None:
        with _Seen.lock:
            if _Seen.prompt != prompt:
                _Seen.prompt, _Seen.lines = prompt, set()
            if line in _Seen.lines:
                return
            _Seen.lines.add(line)
    logging.info(line)
