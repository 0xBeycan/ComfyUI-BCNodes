import contextlib
import importlib
import sys

import pytest

import _harness


@pytest.fixture
def execution_blocker():
    """Core's ExecutionBlocker (comfy_execution.graph): what a blocked output holds."""
    from comfy_execution.graph import ExecutionBlocker

    return ExecutionBlocker


@pytest.fixture
def server_routes(comfy_runtime, monkeypatch):
    """The real PromptServer's route table, empty for the test: the routes the test registers, apart from the
    server's own."""
    from aiohttp import web

    routes = web.RouteTableDef()
    monkeypatch.setattr(comfy_runtime.server, "routes", routes)
    return routes


@pytest.fixture
def prompt_server(comfy_runtime, monkeypatch):
    """The real PromptServer (comfy_runtime's) with an on_prompt handler list and an aiohttp app of its own for the
    test (the session's server keeps its own): the handlers and the startup hooks the test adds, apart from the
    server's."""
    from aiohttp import web

    monkeypatch.setattr(comfy_runtime.server, "on_prompt_handlers", [])
    monkeypatch.setattr(comfy_runtime.server, "app", web.Application())
    return comfy_runtime.server


@pytest.fixture
def start_server(comfy_runtime, prompt_server):
    """start(): starts prompt_server's app as ComfyUI's main.py does, no socket: aiohttp's AppRunner.setup runs the
    app's on_startup; the runner cleaned up after the test."""
    from aiohttp import web

    runner = web.AppRunner(prompt_server.app)
    yield lambda: comfy_runtime.loop.run_until_complete(runner.setup())
    comfy_runtime.loop.run_until_complete(runner.cleanup())


class _Clones(list):
    """(the patcher cloned, its clone) of each ModelPatcher.clone call, in order."""

    def of(self, patcher):
        """The clones made of `patcher`, in order."""
        return [clone for source, clone in self if source is patcher]


@pytest.fixture
def clones(monkeypatch):
    """Core's ModelPatcher.clone with each call recorded, in order, as (the patcher cloned, its clone) (`.of(patcher)`:
    the clones made of it); every call runs core's own."""
    from comfy.model_patcher import ModelPatcher

    made = _Clones()

    def clone(self, *args, _clone=ModelPatcher.clone, **kwargs):
        made.append((self, _clone(self, *args, **kwargs)))
        return made[-1][1]

    monkeypatch.setattr(ModelPatcher, "clone", clone)
    return made


@contextlib.contextmanager
def _process_monitor_anew(monkeypatch):
    """nodes/process_monitor.py imported anew, as the pack's load imports it, an earlier import set aside until the test
    ends: its load (_register) runs with the PromptServer there is at that moment, or none. Dropped after the test, its
    monitor stopped."""
    name = f"{_harness.PKG_NAME}.nodes.process_monitor"
    parent = sys.modules[f"{_harness.PKG_NAME}.nodes"]
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delattr(parent, "process_monitor", raising=False)
    module = importlib.import_module(name)
    try:
        yield module
    finally:
        if module.MONITOR is not None:
            module.MONITOR.stop()
        sys.modules.pop(name, None)
        parent.__dict__.pop("process_monitor", None)


@pytest.fixture
def process_monitor(bcnodes, monkeypatch):
    """nodes/process_monitor.py imported outside a running server (no PromptServer instance): no monitor, no routes.
    Imported while a PromptServer instance exists (comfy_runtime's) it registers its routes on it and starts the
    monitor's sampler thread: that import is pack_monitor."""
    import server

    monkeypatch.delattr(server.PromptServer, "instance", raising=False)
    with _process_monitor_anew(monkeypatch) as module:
        yield module


@pytest.fixture
def pack_monitor(bcnodes, comfy_runtime, comfy_folders, monkeypatch):
    """nodes/process_monitor.py imported with the server here (comfy_runtime's PromptServer), as the pack's load
    imports it: on a route table, an app and a full-clear hook list of its own, in a user folder with no saved setting.
    -> (the module, its routes by (method, path)). Its import outside a server is process_monitor."""
    from aiohttp import web

    server = comfy_runtime.server
    routes = web.RouteTableDef()
    monkeypatch.setattr(server, "routes", routes)
    monkeypatch.setattr(server, "app", web.Application())
    monkeypatch.setattr(server, "bc_full_clear_hooks", None, raising=False)  # the pack creates the list
    monkeypatch.setattr(server, "bc_performance_metadata", None, raising=False)  # the pack sets it
    with _process_monitor_anew(monkeypatch) as module:
        yield module, {(route.method, route.path): route.handler for route in routes if isinstance(route, web.RouteDef)}


@pytest.fixture
def model_sampling_calls(monkeypatch):
    """Core's flow model_sampling classes record, on each object, the model config it was made on (`model_config`)
    and the set_parameters calls it gets after its __init__ (`calls`): (shift, multiplier) on
    ModelSamplingDiscreteFlow and its subclasses, the shift on ModelSamplingFlux. Every call runs core's own."""
    from comfy.model_sampling import ModelSamplingDiscreteFlow, ModelSamplingFlux

    for cls, record in ((ModelSamplingDiscreteFlow, lambda s: (s.shift, s.multiplier)),
                        (ModelSamplingFlux, lambda s: s.shift)):
        def __init__(self, model_config=None, *args, _init=cls.__init__, **kwargs):
            _init(self, model_config, *args, **kwargs)
            self.model_config, self.calls = model_config, []

        def set_parameters(self, *args, _set=cls.set_parameters, _record=record, **kwargs):
            _set(self, *args, **kwargs)
            if "calls" in self.__dict__:
                self.calls.append(_record(self))

        monkeypatch.setattr(cls, "__init__", __init__)
        monkeypatch.setattr(cls, "set_parameters", set_parameters)
