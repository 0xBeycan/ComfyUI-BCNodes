"""The unit tests run in this process against the real ComfyUI, its folder on PYTHONPATH, as it runs under --cpu: no
ComfyUI module is stood in for. A test sets a condition by replacing one function with monkeypatch, never a module.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit

The pack is bound by tests/_harness.py (tests/ is on sys.path through tests/conftest.py).
"""

import gc
import importlib.util
import os
import sys
import uuid

import pytest

import _harness

# `python -m pytest` puts the working directory, the repo root, first on sys.path, where the pack's nodes/ folder would
# stand in for ComfyUI's nodes module: the pack is reached only through its binding (_harness).
sys.path[:] = [path for path in sys.path if os.path.realpath(path or os.curdir) != _harness.PKG_DIR]

# comfy.model_management picks its device when it is first imported, and on a torch built without CUDA its default
# device fails: every test runs on the CPU, as ComfyUI does under --cpu.
COMFY = importlib.util.find_spec("comfy") is not None
if COMFY:
    from comfy.cli_args import args as _comfy_args

    _comfy_args.cpu = True


def pytest_configure(config):
    if not COMFY:
        raise pytest.UsageError('ComfyUI is not importable: put its folder on PYTHONPATH '
                                '(PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit)')


@pytest.fixture(scope="session")
def bcnodes():
    """The pack bound as bcnodes_under_test (no root __init__): the ModuleMap of _harness.load_package."""
    return _harness.load_package()


def _folders_into(root, setattr):
    """Points ComfyUI's folder_paths (the real module) into `root`: each model folder under ComfyUI's models folder to
    the same place under root/models, input, output, temp and user to root/<name>, created; `setattr` is a
    MonkeyPatch's, which puts everything back."""
    import folder_paths

    models = os.path.join(root, "models")

    def moved(path):
        rel = os.path.relpath(path, folder_paths.models_dir)
        return path if rel.startswith("..") else os.path.join(models, rel)

    setattr(folder_paths, "folder_names_and_paths", {name: ([moved(p) for p in paths], extensions)
                                                     for name, (paths, extensions) in folder_paths.folder_names_and_paths.items()})
    setattr(folder_paths, "models_dir", models)
    setattr(folder_paths, "filename_list_cache", {})
    for kind in ("input", "output", "temp", "user"):
        os.makedirs(os.path.join(root, kind), exist_ok=True)
        setattr(folder_paths, f"{kind}_directory", os.path.join(root, kind))


@pytest.fixture
def comfy_folders(tmp_path, monkeypatch):
    """ComfyUI's folder_paths with every folder in tmp_path (models/<folder>, input, output, temp, user); returns
    tmp_path."""
    _folders_into(str(tmp_path), monkeypatch.setattr)
    return tmp_path


class Events:
    """The executor's server, as ComfyUI's own unit tests give it (tests-unit/execution_test): the events it is
    sent, in order."""

    client_id = None
    last_node_id = None

    def __init__(self):
        self.events = []
        self.sockets_metadata = {}

    def send_sync(self, event, data, sid=None):
        self.events.append((event, data))

    def queue_updated(self):
        pass

    def executed(self):
        """Node ids announced as "executing", in order (the executor announces them when extra_data has a
        client_id)."""
        return [data["node"] for event, data in self.events if event == "executing" and data.get("node") is not None]


class Runtime:
    """ComfyUI in this process (the comfy_runtime fixture): prompts validated and run by core's PromptExecutor."""

    def __init__(self, loop, server):
        self.loop = loop
        self.server = server

    def executor(self, cache_type="CLASSIC", lru=0, ram=0.0, ram_inactive=0.0):
        """A PromptExecutor with its own Events, caching as ComfyUI's --cache-* flags set it."""
        import execution

        return execution.PromptExecutor(Events(), cache_type=getattr(execution.CacheType, cache_type),
                                        cache_args={"lru": lru, "ram": ram, "ram_inactive": ram_inactive})

    def run(self, prompt, executor=None, extra_data=None):
        """Validates `prompt` and, when it is valid, runs it on `executor` (a new CLASSIC one by default), its events
        cleared first. -> (executor, validate_prompt's tuple)."""
        import execution

        # The earlier prompts' unreachable models go first: core's free_memory indexes current_loaded_models while a
        # model's weakref finalizer can shrink that list, and a collection inside it raises IndexError.
        gc.collect()
        executor = executor or self.executor()
        prompt_id = str(uuid.uuid4())
        valid = self.loop.run_until_complete(execution.validate_prompt(prompt_id, prompt, None))
        if valid[0]:
            executor.server.events.clear()
            self.loop.run_until_complete(executor.execute_async(prompt, prompt_id, extra_data or {}, valid[2]))
        return executor, valid


@pytest.fixture(scope="session")
def comfy_runtime(bcnodes, tmp_path_factory):
    """ComfyUI in this process as a prompt runs on it: the PromptServer instance (no socket), core's nodes and
    comfy_extras', and the pack's node classes in ComfyUI's registry; its folders in a temporary folder. For the
    checks that read what a prompt leaves inside ComfyUI (its caches, a function's calls); a prompt whose result a
    client sees runs in tests/execution."""
    import asyncio

    import nodes
    import server
    from app.assets.manager import default_asset_manager

    loop = asyncio.new_event_loop()
    with pytest.MonkeyPatch.context() as mp:
        _folders_into(str(tmp_path_factory.mktemp("comfy_runtime")), mp.setattr)
        mp.setattr(_comfy_args, "disable_metadata", True)
        instance = server.PromptServer(loop, default_asset_manager())
        loop.run_until_complete(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
        for name in _harness.NODE_MODULES:
            for key, cls in bcnodes[name].NODE_CLASS_MAPPINGS.items():
                mp.setitem(nodes.NODE_CLASS_MAPPINGS, key, cls)
        yield Runtime(loop, instance)
    loop.close()


@pytest.fixture(scope="session")
def krea2edit_original():
    """tests/_krea2edit_original.py, the original Krea 2 Edit nodes (a test-only oracle), loaded on the real ComfyUI it
    imports, as tests/test_runtime.py loads it."""
    path = os.path.join(_harness.PKG_DIR, "tests", "_krea2edit_original.py")
    spec = importlib.util.spec_from_file_location("krea2edit_original", path)
    if spec is None or spec.loader is None:  # a .py path always gets a source loader; None means a broken checkout
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- tests-d: the console lines of a module's runs; a tiny Wan 2.1 T2V and its test nodes ---


@pytest.fixture(scope="session")
def log_lines():
    """For the module fixtures caplog cannot serve: `with log_lines() as lines:` collects the messages logged on the
    root logger, INFO and up, while it is open."""
    import contextlib
    import logging

    class Lines(logging.Handler):
        def __init__(self):
            super().__init__()
            self.lines = []

        def emit(self, record):
            self.lines.append(record.getMessage())

    @contextlib.contextmanager
    def collect():
        handler, root = Lines(), logging.getLogger()
        level = root.level
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        try:
            yield handler.lines
        finally:
            root.removeHandler(handler)
            root.setLevel(level)

    return collect


@pytest.fixture(scope="module")
def tiny_wan(comfy_runtime):
    """A tiny Wan 2.1 T2V (one block of 128, random weights) for the module's prompts: tiny_wan(name) saves it as
    <name> in comfy_runtime's diffusion_models folder and returns the list BCTest_KeepLatent appends each latent it
    gets to. The test-only nodes BCTest_WanCond (a zero Wan text conditioning, 8 tokens of 4096) and BCTest_KeepLatent
    (an output node keeping the latent it gets) are registered for the module."""
    import comfy.ops
    import folder_paths
    import nodes
    import torch
    from comfy.ldm.wan.model import WanModel
    from safetensors.torch import save_file

    kept = []

    class WanCond:
        """A test-only node: a zero Wan text conditioning (8 tokens of 4096)."""
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ([[torch.zeros(1, 8, 4096), {}]],)

    class KeepLatent:
        """A test-only output node: keeps the latent it gets."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"samples": ("LATENT",)}}

        def keep(self, samples):
            kept.append(samples["samples"].clone())
            return {}

    def make(name):
        folder = folder_paths.get_folder_paths("diffusion_models")[0]
        os.makedirs(folder, exist_ok=True)
        net = WanModel(model_type="t2v", dim=128, ffn_dim=256, num_heads=1, num_layers=1,
                       operations=comfy.ops.disable_weight_init)
        save_file({key: torch.randn(t.shape) * 0.02 for key, t in net.state_dict().items()}, os.path.join(folder, name))
        return kept

    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_WanCond", WanCond)
        mp.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_KeepLatent", KeepLatent)
        yield make
