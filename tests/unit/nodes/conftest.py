import pytest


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
def process_monitor(bcnodes, monkeypatch):
    """nodes/process_monitor.py as imported outside a running server: imported while a PromptServer instance exists
    (comfy_runtime's) it would register its routes on it and start the monitor's sampler thread."""
    import server

    monkeypatch.delattr(server.PromptServer, "instance", raising=False)
    return bcnodes["nodes.process_monitor"]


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
