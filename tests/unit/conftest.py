"""The unit tests run in this process against the real ComfyUI, its folder on PYTHONPATH, as it runs under --cpu: no
ComfyUI module is stood in for. A test sets a condition by replacing one function with monkeypatch, never a module.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit

The pack is bound by tests/_harness.py (tests/ is on sys.path through tests/conftest.py).
"""

import contextlib
import gc
import importlib.util
import logging
import os
import sys
import uuid
from typing import Any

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


@pytest.fixture(autouse=True)
def model_center():
    """Every test starts and ends with an empty model center (models/shared/center.py): its registry is the
    process's, so a model one test loads would otherwise serve the next."""
    registry = "bc_packs_model_center"  # center.REGISTRY
    sys.modules.pop(registry, None)
    yield
    sys.modules.pop(registry, None)


@pytest.fixture(scope="session")
def center_held():
    """center_held() -> {(kind, real path): object} of every model center entry, read from its registry (the shape
    models/shared/center.py locks)."""
    def entries():
        registry = sys.modules.get("bc_packs_model_center")  # center.REGISTRY
        return {key[1:]: entry["value"] for key, entry in registry.entries.items()} if registry else {}

    return entries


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


# A prompt's outcome: on the PromptExecutor before ComfyUI 0.48; from 0.48 on (concurrent prompts) on the PromptRun its
# execute_async returns, which Runtime.run copies onto the executor.
RUN_RESULT = ("success", "history_result", "status_messages")


class Runtime:
    """ComfyUI in this process (the comfy_runtime fixture): prompts validated and run by core's PromptExecutor."""

    def __init__(self, loop, server):
        self.loop = loop
        self.server = server

    def executor(self, cache_type="CLASSIC", lru=0, ram=0.0, ram_inactive=0.0):
        """A PromptExecutor with its own Events, caching as ComfyUI's --cache-* flags set it."""
        import execution

        # untyped: ComfyUI 0.48 types the server as its ExecutionServer, which this stand-in is not declared as
        server: Any = Events()
        return execution.PromptExecutor(server, cache_type=getattr(execution.CacheType, cache_type),
                                        cache_args={"lru": lru, "ram": ram, "ram_inactive": ram_inactive})

    def run(self, prompt, executor=None, extra_data=None):
        """Validates `prompt` and, when it is valid, runs it on `executor` (a new CLASSIC one by default), its events
        cleared first. -> (executor, validate_prompt's tuple); the run's success, history_result and status_messages
        are the executor's, and its caches readable after the run, on every ComfyUI version (RUN_RESULT)."""
        import execution
        import torch

        # The earlier prompts' unreachable models go first: core's free_memory indexes current_loaded_models while a
        # model's weakref finalizer can shrink that list, and a collection inside it raises IndexError.
        gc.collect()
        executor = executor or self.executor()
        prompt_id = str(uuid.uuid4())
        valid = self.loop.run_until_complete(execution.validate_prompt(prompt_id, prompt, None))
        if valid[0]:
            executor.server.events.clear()
            # Nodes run in torch's inference mode: entered by execute_async before 0.48, by main.py's prompt worker
            # around it from 0.48 on, as here (nested before 0.48, which changes nothing).
            with torch.inference_mode():
                run = self.loop.run_until_complete(executor.execute_async(prompt, prompt_id, extra_data or {}, valid[2]))
            if run is not None:
                import comfy_execution.utils

                for name in RUN_RESULT:
                    setattr(executor, name, getattr(run, name))
                # 0.48 reads a cache through the prompt bound in a context variable, which execute_async set in its own
                # task: bound here too, a test reads the cache the run left, as it reads it before 0.48.
                # read by name: ComfyUI before 0.48 has no current_prompt_id (a run is None there)
                getattr(comfy_execution.utils, "current_prompt_id").set(prompt_id)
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
    imports."""
    path = os.path.join(_harness.PKG_DIR, "tests", "_krea2edit_original.py")
    spec = importlib.util.spec_from_file_location("krea2edit_original", path)
    if spec is None or spec.loader is None:  # a .py path always gets a source loader; None means a broken checkout
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- the runtime tests' tiny models, test nodes and helpers ---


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


class _Lines(logging.Handler):
    """The messages logged while it is on the root logger."""

    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@contextlib.contextmanager
def _log_lines():
    handler, root = _Lines(), logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        yield handler.lines
    finally:
        root.removeHandler(handler)
        root.setLevel(level)


@pytest.fixture(scope="session")
def log_lines():
    """`with log_lines() as lines:` -> the list of messages logged meanwhile, INFO and up: caplog for a module-scoped
    fixture that runs a prompt once for several tests."""
    return _log_lines


def _tiny_zimage(kind="ZImage"):
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models
    import torch

    config = getattr(comfy.supported_models, kind)({
        "image_model": "lumina2", "patch_size": 2, "in_channels": 16, "dim": 256, "n_layers": 1, "n_refiner_layers": 1,
        "n_heads": 2, "n_kv_heads": 2, "multiple_of": 32, "ffn_dim_multiplier": 8.0 / 3.0, "norm_eps": 1e-5, "qk_norm": True,
        "cap_feat_dim": 32, "axes_dims": [32, 48, 48], "axes_lens": [1536, 512, 512], "rope_theta": 256.0,
        "z_image_modulation": True, "time_scale": 1000.0, "pad_tokens_multiple": 32})
    config.set_inference_dtype(torch.float32, None)
    model = comfy.model_base.Lumina2(config, device="cpu")
    generator = torch.Generator().manual_seed(0)
    model.diffusion_model.load_state_dict({key: torch.randn(t.shape, generator=generator) * 0.05
                                           for key, t in model.diffusion_model.state_dict().items()})
    return comfy.model_patcher.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


@pytest.fixture(scope="session")
def tiny_zimage():
    """tiny_zimage(kind="ZImage") -> a tiny Z-Image on the CPU in a ModelPatcher: core's ZImage config (or another of
    core's configs of the same model: `kind`) and Lumina 2 NextDiT with Z-Image's RoPE (axes 32 / 48 / 48 of one
    128-wide head, theta 256, axes_lens 1536 / 512 / 512) and modulation, dim 256, one layer of each kind, seeded random
    weights."""
    return _tiny_zimage


def _model_patcher(model=None, weights=(), load_device="cpu", **attributes):
    import comfy.model_patcher
    import torch

    model = torch.nn.Module() if model is None else model
    for name in weights:
        *path, leaf = name.split(".")
        module = model
        for part in path:
            if part not in module._modules:
                module.add_module(part, torch.nn.Module())
            module = module.get_submodule(part)
        module.register_parameter(leaf, torch.nn.Parameter(torch.zeros(1), requires_grad=False))
    for name, value in attributes.items():
        setattr(model, name, value)
    return comfy.model_patcher.ModelPatcher(model, load_device=torch.device(load_device), offload_device=torch.device("cpu"))


@pytest.fixture(scope="session")
def model_patcher():
    """model_patcher(model=None, weights=(), load_device="cpu", **attributes) -> core's ModelPatcher, offloading to the
    CPU, around `model` (a torch module; an empty one by default): a one-value weight at each dotted name in `weights`
    (core's add_patches takes only a key the model's state dict holds) and `attributes` set on the module (a module
    value becomes a submodule). For a node that patches a MODEL where the network itself is not what the test reads."""
    return _model_patcher


class _StandInVAE:
    """A stand-in VAE at 8 px per cell: decodes 3 latent channels through a sigmoid, encodes their inverse into 16
    channels. frames: the latent has a frame axis, (B, C, 1, h, w), and the decode one too, (B, 1, H, W, 3), as core's
    Wan 2.1 VAE gives Qwen-Image."""
    output_channels = 3

    def __init__(self, frames):
        self.frames = frames

    def decode(self, samples):
        import torch

        return torch.sigmoid(samples[:, :3]).repeat_interleave(8, -2).repeat_interleave(8, -1).movedim(1, -1).contiguous()

    def encode(self, pixels):
        import torch
        import torch.nn.functional as F

        x = torch.logit(F.avg_pool2d(pixels[..., :3].movedim(-1, 1), 8).clamp(1e-3, 1 - 1e-3))
        x = x.repeat(1, 6, 1, 1)[:, :16].contiguous()
        return x.unsqueeze(2) if self.frames else x

    def spacial_compression_encode(self):
        return 8

    def spacial_compression_decode(self):
        return 8

    def vae_output_dtype(self):
        import torch

        return torch.float32


@pytest.fixture(scope="session")
def stand_in_vae():
    """The stand-in VAE class (a scripted stand-in of a model): stand_in_vae(frames) -> a VAE at 8 px per cell."""
    return _StandInVAE


@pytest.fixture(scope="session")
def sampling_test_nodes(comfy_runtime):
    """register(mp, patcher, caption, vae, kept, control=None, patch=None, image=None) registers, with the MonkeyPatch
    `mp`, the test-only nodes a sampling prompt is built from: BCTest_DModel (the model), BCTest_DCond (a caption
    conditioning), BCTest_DVAE, BCTest_DControl (a control net), BCTest_DPatch (a model patch), BCTest_DImage, and
    BCTest_DKeep (an output node keeping a LATENT's samples or an IMAGE in `kept` under its tag). -> the base prompt
    (model "1", conditioning "2", VAE "3")."""
    import nodes

    from _prompt import N

    def maker(name, rtype, value):
        """A test-only node class giving `value` as its one `rtype` output."""
        return type(name, (), {"RETURN_TYPES": (rtype,), "FUNCTION": "make", "CATEGORY": "testing",
                               "INPUT_TYPES": classmethod(lambda cls: {"required": {}}), "make": lambda self: (value,)})

    def register(mp, patcher, caption, vae, kept, control=None, patch=None, image=None):
        class Keep:
            RETURN_TYPES = ()
            FUNCTION = "keep"
            OUTPUT_NODE = True
            CATEGORY = "testing"

            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"tag": ("STRING", {"default": ""})},
                        "optional": {"latent": ("LATENT",), "image": ("IMAGE",)}}

            def keep(self, tag, latent=None, image=None):
                tensor = latent["samples"] if latent is not None else image
                if tensor is None:
                    raise ValueError(f"BCTest_DKeep {tag!r}: link latent or image")
                kept[tag] = tensor.clone()
                return {}

        for key, cls in {"BCTest_DModel": maker("Model", "MODEL", patcher),
                         "BCTest_DCond": maker("Cond", "CONDITIONING", [[caption, {}]]),
                         "BCTest_DVAE": maker("VAE", "VAE", vae), "BCTest_DKeep": Keep,
                         "BCTest_DControl": maker("Control", "CONTROL_NET", control),
                         "BCTest_DPatch": maker("Patch", "MODEL_PATCH", patch),
                         "BCTest_DImage": maker("Image", "IMAGE", image)}.items():
            mp.setitem(nodes.NODE_CLASS_MAPPINGS, key, cls)
        return {"1": N("BCTest_DModel"), "2": N("BCTest_DCond"), "3": N("BCTest_DVAE")}

    return register


def _same(a, b):
    import torch
    from comfy.weight_adapter import WeightAdapterBase

    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, WeightAdapterBase):
        return type(a) is type(b) and _same(vars(a), vars(b))
    return a == b


@pytest.fixture(scope="session")
def same():
    """same(a, b): equal patch structures: tensors of one dtype and shape with every value equal, core's weight adapters
    of one type with equal fields, dicts with the same keys in the same order."""
    return _same


@pytest.fixture(scope="session")
def tracked_after_gc():
    """tracked_after_gc(make, connected) -> (the model ComfyUI's record (comfy.model_management.LoadedModel) of the
    MODEL `make()` returns tracks once that MODEL is freed by the garbage collector, as an interrupted sampling leaves
    it: held by a reference cycle; whether that MODEL was a clone of `connected`). Core moves a record to the parent of
    a freed clone only while that parent lives: one clone below the model connected keeps it, a temporary clone between
    them dies in the same collection."""
    import comfy.model_management as mm

    def tracked(make, connected):
        out = make()
        below, record = out.parent is connected, mm.LoadedModel(out)
        cycle = [out]
        cycle.append(cycle)
        del out, cycle
        gc.collect()
        return record.model, below

    return tracked
