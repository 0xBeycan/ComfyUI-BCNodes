import pytest

import _harness

# The other test_*.py files here are scripts (they exit or chdir at import); only
# the pytest-style modules are collected.
collect_ignore = ["test_import_time.py", "test_nodes.py", "test_runtime.py"]


class _RepoRootAsDirectory:
    """The repo root is pytest's rootdir (pyproject.toml), so pytest-testmon, which traces only files under the
    rootdir, sees the pack's modules. The root is also the ComfyUI package entry (its __init__.py does relative
    imports), which pytest would import as a Package before the first test; this collects it as a plain directory.
    Registered as a plugin: pytest asks only the conftest files above a directory how to collect it."""

    @pytest.hookimpl(tryfirst=True)
    def pytest_collect_directory(self, path, parent):
        if str(path) == _harness.PKG_DIR:
            return pytest.Dir.from_parent(parent, path=path)


def pytest_configure(config):
    config.pluginmanager.register(_RepoRootAsDirectory())


@pytest.fixture(scope="session")
def comfy_stubs(tmp_path_factory):
    """The stub_comfy set (folder_paths, comfy, comfy.model_management, comfy.utils,
    comfy.ldm.seedvr.*) in sys.modules for the session; returns the stubs' temp root. Any other
    stub is installed by the file that needs it, with monkeypatch.setitem(sys.modules, ...)."""
    tmp = str(tmp_path_factory.mktemp("comfy"))
    _harness.stub_comfy(tmp)
    return tmp


@pytest.fixture(scope="session")
def bcnodes(comfy_stubs):
    """The pack bound as bcnodes_under_test (no root __init__) under the stub_comfy set: the
    ModuleMap of _harness.load_package."""
    return _harness.load_package()


class ExecutionBlocker:
    """Stands in for comfy_execution.graph.ExecutionBlocker: the message it was made with."""

    def __init__(self, message):
        self.message = message


@pytest.fixture
def execution_blocker(monkeypatch):
    """comfy_execution.graph holding the ExecutionBlocker stand-in, in sys.modules for the test (the blocked outputs of
    Cond Pipe Unpack, PreFlight Report, Image Scale By Aspect Ratio, Math Expression); returns the stand-in class."""
    import sys
    import types

    graph = types.ModuleType("comfy_execution.graph")
    graph.ExecutionBlocker = ExecutionBlocker
    monkeypatch.setitem(sys.modules, "comfy_execution", types.ModuleType("comfy_execution"))
    monkeypatch.setitem(sys.modules, "comfy_execution.graph", graph)
    return ExecutionBlocker


@pytest.fixture
def krea2edit_original(bcnodes, monkeypatch):
    """tests/_krea2edit_original.py, the original Krea 2 Edit nodes (a test-only oracle), loaded under stand-ins for
    the ComfyUI modules it imports at module level: core's pad_to_patch_size restated (comfy/ldm/common_dit.py),
    WrappersMP's names, placeholders for the rest (the original's forward runs on core in tests/test_runtime.py). The
    pack's modules see the same stand-ins."""
    import importlib.util
    import os
    import sys
    import types

    import torch

    def pad_to_patch_size(img, patch_size=(2, 2), padding_mode="circular"):
        pad = ()
        for i in range(img.ndim - 2):
            pad = (0, (patch_size[i] - img.shape[i + 2] % patch_size[i]) % patch_size[i]) + pad
        return torch.nn.functional.pad(img, pad, mode=padding_mode)

    def unused(*args, **kwargs):
        raise AssertionError("a ComfyUI function the unit tests do not stand in for")

    attrs = {
        "comfy.patcher_extension": {"WrappersMP": types.SimpleNamespace(DIFFUSION_MODEL="diffusion_model",
                                                                        OUTER_SAMPLE="outer_sample",
                                                                        PREPARE_SAMPLING="prepare_sampling")},
        "comfy.ldm.common_dit": {"pad_to_patch_size": pad_to_patch_size},
        "comfy.ldm.flux": {},
        "comfy.ldm.flux.layers": {"timestep_embedding": unused},
        "comfy.ldm.flux.math": {"apply_rope": unused},
        "comfy.ldm.modules": {},
        "comfy.ldm.modules.attention": {"optimized_attention_masked": unused},
    }
    for name, values in attrs.items():
        module = types.ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        monkeypatch.setattr(sys.modules[parent], child, module, raising=False)
    path = os.path.join(os.path.dirname(__file__), "_krea2edit_original.py")
    spec = importlib.util.spec_from_file_location("krea2edit_original", path)
    if spec is None or spec.loader is None:  # a .py path always gets a source loader; None means a broken checkout
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
