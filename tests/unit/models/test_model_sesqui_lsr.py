"""SesquiLSR's Wan 2.1 upscaler (models/sesqui_lsr): without the sesqui_lsr package (ComfyUI has not loaded the
SesquiLSR custom node) an error that says to install it, and one naming the missing module when its own import fails;
otherwise its LatentUpscaler(in_channels=16) with the weights
beside the package (models/upscaler_Wan21.safetensors), built once and loaded through load_models_gpu with the working
memory asked for at every call, float32 on the compute device; unload drops it and names its bytes. upscale: 4-D and
5-D latents frame by frame at the target size, in the input's dtype; other shapes are an error. The SesquiLSR package
and its weights file are stand-ins; the upscaler sits in core's CoreModelPatcher, loaded by core's load_models_gpu.
"""

import sys
import types

import pytest
import torch


class Upscaler(torch.nn.Module):
    """Stands in for sesqui_lsr.LatentUpscaler: nearest resize, plus a weight so it has bytes."""

    built = 0

    def __init__(self, in_channels):
        super().__init__()
        assert in_channels == 16
        self.weight = torch.nn.Parameter(torch.ones(4, dtype=torch.float64))
        Upscaler.built += 1

    def forward(self, x, size):
        assert x.dtype == torch.float32 and x.shape[:2] == (1, 16)
        return torch.nn.functional.interpolate(x, size=size, mode="nearest") * 2


@pytest.fixture
def sesqui(bcnodes, monkeypatch, tmp_path):
    """The sesqui_lsr package stood in for (a custom node pack, with its weights file read as a stand-in); each
    load_models_gpu call recorded, then run by core."""
    import comfy.model_management as mm
    import comfy.utils

    seen = {"loads": [], "files": []}
    package = types.ModuleType("sesqui_lsr")
    package.__file__ = str(tmp_path / "SesquiLSR" / "sesqui_lsr" / "__init__.py")
    vars(package).update(LatentUpscaler=Upscaler)
    monkeypatch.setitem(sys.modules, "sesqui_lsr", package)
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda path, safe_load: seen["files"].append(path) or
                        {"weight": torch.full((4,), 3.0, dtype=torch.float64)})
    load_models_gpu = mm.load_models_gpu

    def recorded_load_models_gpu(models, memory_required=0, force_full_load=False, **kwargs):
        seen["loads"].append((models[0], memory_required, force_full_load))
        return load_models_gpu(models, memory_required=memory_required, force_full_load=force_full_load, **kwargs)

    monkeypatch.setattr(mm, "load_models_gpu", recorded_load_models_gpu)
    loader = bcnodes["models.sesqui_lsr.loader"]
    loader.unload()
    Upscaler.built = 0
    yield seen
    loader.unload()


def test_without_the_package(bcnodes, monkeypatch):
    monkeypatch.setitem(sys.modules, "sesqui_lsr", None)  # import fails
    with pytest.raises(RuntimeError, match=r"^Install SesquiLSR in custom_nodes and restart ComfyUI to use sesquilsr_wan21\.$"):
        bcnodes["models.sesqui_lsr.inference"].upscale(torch.zeros(1, 16, 4, 4), 8, 8)


def test_an_installed_package_whose_own_import_fails_names_what_is_missing(bcnodes, monkeypatch, tmp_path):
    """SesquiLSR is there, one of its own dependencies is not: the error names that module, never "Install SesquiLSR"."""
    package = tmp_path / "sesqui_lsr"
    package.mkdir()
    (package / "__init__.py").write_text("import bcnodes_test_missing_dependency\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "sesqui_lsr", raising=False)
    with pytest.raises(RuntimeError) as caught:
        bcnodes["models.sesqui_lsr.loader"].package()
    assert "Install SesquiLSR" not in str(caught.value)
    assert str(caught.value) == ("SesquiLSR is installed, but its import failed: No module named "
                                 "'bcnodes_test_missing_dependency'. Install what it needs (the module "
                                 "bcnodes_test_missing_dependency) and restart ComfyUI to use sesquilsr_wan21.")
    monkeypatch.delitem(sys.modules, "sesqui_lsr", raising=False)


@pytest.mark.parametrize("source, message", [
    # a module of its own missing: a broken install, installed again
    ("from .gone import upscaler\n", "Install SesquiLSR in custom_nodes again (its module sesqui_lsr.gone is missing) and "
                             "restart ComfyUI to use sesquilsr_wan21."),
    # a name a module it needs does not have (a version mismatch): no module to install is named
    ("from torch import bcnodes_test_no_such_name\n",
     "SesquiLSR is installed, but its import failed: cannot import name 'bcnodes_test_no_such_name' from 'torch'"),
])
def test_an_installed_package_with_a_broken_import(bcnodes, monkeypatch, tmp_path, source, message):
    package = tmp_path / "sesqui_lsr"
    package.mkdir()
    (package / "__init__.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "sesqui_lsr", raising=False)
    with pytest.raises(RuntimeError) as caught:
        bcnodes["models.sesqui_lsr.loader"].package()
    assert str(caught.value).startswith(message) and "(the module torch)" not in str(caught.value)
    monkeypatch.delitem(sys.modules, "sesqui_lsr", raising=False)


def test_upscale_4d_and_the_cache(bcnodes, sesqui, tmp_path):
    up = bcnodes["models.sesqui_lsr.inference"].upscale
    x = torch.arange(2 * 16 * 2 * 3, dtype=torch.float16).reshape(2, 16, 2, 3)
    out = up(x, 4, 6)
    assert out.shape == (2, 16, 4, 6) and out.dtype == torch.float16
    assert torch.equal(out, (torch.nn.functional.interpolate(x.float(), size=(4, 6), mode="nearest") * 2).half())
    up(x, 4, 6)
    assert Upscaler.built == 1 and sesqui["files"] == [str(tmp_path / "SesquiLSR" / "models" / "upscaler_Wan21.safetensors")]
    (patcher, memory, full), _ = sesqui["loads"]
    assert memory == max(4 * 2 * 3, 4 * 6) * 128 * 4 * 16 and full is True
    model = patcher.model
    assert model.weight.dtype == torch.float32 and float(model.weight[0].detach()) == 3.0 and not model.training
    assert bcnodes["models.sesqui_lsr.loader"].unload() == {"upscaler_Wan21.safetensors": 16}
    assert bcnodes["models.sesqui_lsr.loader"].unload() == {}


def test_the_working_memory_asked_for_is_made_room_for(bcnodes, sesqui, monkeypatch):
    """The room asked of core at each load is made (models/shared/memory.py): under dynamic VRAM memory_required
    alone unloads no other idle model."""
    rooms = []
    monkeypatch.setattr(bcnodes["models.shared.memory"], "make_room", lambda patchers, need: rooms.append((patchers, need)))
    bcnodes["models.sesqui_lsr.inference"].upscale(torch.zeros(1, 16, 2, 3), 4, 6)
    assert rooms == [([patcher], memory) for patcher, memory, _ in sesqui["loads"]] and len(rooms) == 1


def test_upscale_5d_frame_by_frame(bcnodes, sesqui):
    x = torch.randn(1, 16, 3, 2, 2)
    out = bcnodes["models.sesqui_lsr.inference"].upscale(x, 4, 4)
    assert out.shape == (1, 16, 3, 4, 4)
    for t in range(3):
        assert torch.equal(out[:, :, t], torch.nn.functional.interpolate(x[:, :, t], size=(4, 4), mode="nearest") * 2)


@pytest.mark.parametrize("shape", [(1, 4, 8, 8), (16, 8, 8)])
def test_other_shapes_are_an_error(bcnodes, sesqui, shape):
    with pytest.raises(ValueError, match="sesquilsr_wan21 expects \\[B, 16, H, W\\] or \\[B, 16, T, H, W\\] latents"):
        bcnodes["models.sesqui_lsr.inference"].upscale(torch.zeros(shape), 16, 16)
