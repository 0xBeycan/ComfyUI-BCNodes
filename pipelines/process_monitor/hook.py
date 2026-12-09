"""The execution.py hook point: ComfyUI's per-node coroutine `execution.execute`.

PromptExecutor.execute_async looks `execute` up as a module global at every node, so replacing the
module attribute puts the wrapper around every node of every prompt; restoring it removes it. The
wrapper always awaits the original and returns its result untouched: the monitor's own work runs
before and after it, and an error in that work turns the measurement off with a visible message,
never the node.

Detection is by feature, not by version string: the coroutine with the parameters read here, and
the output cache's side-effect-free `get_local` (ComfyUI 0.17.0). Without them the hook layers
(node-start records, per-node measurement) are off and the status says why.
"""

import functools
import inspect
import logging
import time
from typing import NamedTuple

MIN_COMFYUI = "0.17.0"
_PARAMS = ("dynprompt", "caches", "current_item", "extra_data", "executed", "prompt_id", "execution_list")
_ORIGINAL = "__bcnodes_monitor_original__"


class Call(NamedTuple):
    """The arguments of one execute call the monitor reads."""
    dynprompt: object
    caches: object
    current_item: str
    extra_data: dict
    executed: set
    prompt_id: str
    execution_list: object


def in_chain(current, wrapper, left_under=None):
    """Whether `wrapper` still runs when `current`, the hooked attribute now, is called: it is `current`, or
    `current` reaches it through __wrapped__ (functools.wraps), or reaches `left_under`, the wrapper another
    pack had put around it when it was uninstalled (left in place as a pass-through)."""
    seen = set()
    fn = current
    while fn is not None and id(fn) not in seen:
        if fn is wrapper or (left_under is not None and fn is left_under):
            return True
        seen.add(id(fn))
        fn = getattr(fn, "__wrapped__", None)
    return False


def find():
    """(execution module, None) when the hook point is there, else (None, reason)."""
    try:
        import execution
        from comfy_execution.caching import BasicCache
    except Exception as e:  # anything a foreign or broken ComfyUI raises on import
        return None, f"ComfyUI's execution module cannot be imported ({e})"
    fn = getattr(execution, "execute", None)
    fn = getattr(fn, _ORIGINAL, fn)
    if fn is None or not inspect.iscoroutinefunction(fn):
        return None, "execution.execute is missing or not a coroutine"
    names = list(inspect.signature(fn).parameters)
    missing = [p for p in _PARAMS if p not in names]
    if missing:
        return None, f"execution.execute has no parameter(s) {', '.join(missing)}"
    if not hasattr(BasicCache, "get_local"):
        return None, "the output cache has no get_local"
    return execution, None


class Hook:
    """Wraps execution.execute around a recorder with node_start(call) -> token and
    node_end(token, call, result, seconds), called after every node (token None when node_start
    returned None): the execution thread's own moment between two nodes."""

    def __init__(self, execution, recorder):
        self.module = execution
        self.original = getattr(execution.execute, _ORIGINAL, execution.execute)
        names = list(inspect.signature(self.original).parameters)
        self.index = [names.index(p) for p in _PARAMS]
        self.recorder = recorder
        self.active = False
        self.error = None
        self.seconds = 0.0  # the monitor's own time inside the wrapper
        self.wrapper = self._wrap()
        self.placed = False  # the wrapper is on execute, or in another pack's chain there
        self.left_under = None  # that pack's wrapper, when uninstall left this one in its chain

    def install(self):
        """Puts the wrapper on execute; when it is still in another pack's chain (uninstall left it there),
        only turns it on again: putting it on top would cut that pack out."""
        self.error = None
        self.active = True
        if not in_chain(self.module.execute, self.wrapper, self.left_under):
            self.module.execute = self.wrapper
        self.placed = True

    def uninstall(self):
        """Restores the original. When another pack wrapped execute after this one, the wrapper stays
        in its chain as a plain pass-through instead of cutting that pack out. Again after that, or
        before any install, it changes nothing."""
        self.active = False
        if not self.placed:
            return
        current = self.module.execute
        if current is self.wrapper:
            self.module.execute = self.original
            self.placed, self.left_under = False, None
        else:
            self.left_under = current

    def _failed(self, stage, error):
        self.active = False
        self.error = (f"per-node measurement stopped after an error in the monitor ({stage}: {error!r}); "
                      "the workflow is not affected. Turn the monitor off and on to retry.")
        logging.exception("[BCNodes] Process Monitor: %s", self.error)

    def _call(self, args, kwargs):
        return Call(*(args[i] if i < len(args) else kwargs[p] for i, p in zip(self.index, _PARAMS)))

    def _wrap(self):
        original, hook = self.original, self

        @functools.wraps(original)
        async def execute(*args, **kwargs):
            if not hook.active:
                return await original(*args, **kwargs)
            t0 = time.perf_counter()
            call = token = result = None
            try:
                call = hook._call(args, kwargs)
                token = hook.recorder.node_start(call)
            except Exception as e:  # the monitor's error, never the node's
                hook._failed("node start", e)
            t1 = time.perf_counter()
            try:
                result = await original(*args, **kwargs)
                return result
            finally:
                t2 = time.perf_counter()
                if call is not None and hook.active:
                    try:
                        hook.recorder.node_end(token, call, result, t2 - t1)
                    except Exception as e:
                        hook._failed("node end", e)
                hook.seconds += (t1 - t0) + (time.perf_counter() - t2)

        setattr(execute, _ORIGINAL, original)
        return execute
