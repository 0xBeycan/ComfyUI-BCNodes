"""SesquiLSR's Wan 2.1 upscaler (models/sesqui_lsr): without the sesqui_lsr package (ComfyUI has not loaded the
SesquiLSR custom node) an error that says to install it; otherwise its LatentUpscaler(in_channels=16) with the weights
beside the package (models/upscaler_Wan21.safetensors), built once and loaded through load_models_gpu with the working
memory asked for at every call, float32 on the compute device; unload drops it and names its bytes. upscale: 4-D and
5-D latents frame by frame at the target size, in the input's dtype; other shapes are an error. comfy.model_patcher,
comfy.utils and comfy.model_management are stand-ins.
"""

import os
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
def sesqui(bcnodes, comfy_stubs, monkeypatch, tmp_path):
    seen = {"loads": [], "files": []}
    package = types.ModuleType("sesqui_lsr")
    package.__file__ = str(tmp_path / "SesquiLSR" / "sesqui_lsr" / "__init__.py")
    package.LatentUpscaler = Upscaler
    monkeypatch.setitem(sys.modules, "sesqui_lsr", package)
    patcher_mod = types.ModuleType("comfy.model_patcher")
    patcher_mod.CoreModelPatcher = lambda model, load_device, offload_device: types.SimpleNamespace(
        model=model, load_device=load_device, offload_device=offload_device)
    monkeypatch.setitem(sys.modules, "comfy.model_patcher", patcher_mod)
    monkeypatch.setattr(sys.modules["comfy"], "model_patcher", patcher_mod, raising=False)
    utils = sys.modules["comfy.utils"]
    monkeypatch.setattr(utils, "load_torch_file", lambda path, safe_load: seen["files"].append(path) or
                        {"weight": torch.full((4,), 3.0, dtype=torch.float64)}, raising=False)
    mm = sys.modules["comfy.model_management"]
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"), raising=False)
    monkeypatch.setattr(mm, "unet_offload_device", lambda: torch.device("cpu"), raising=False)
    monkeypatch.setattr(mm, "soft_empty_cache", lambda: None, raising=False)
    monkeypatch.setattr(mm, "load_models_gpu", lambda models, memory_required=0, force_full_load=False:
                        seen["loads"].append((models[0], memory_required, force_full_load)), raising=False)
    loader = bcnodes["models.sesqui_lsr.loader"]
    loader.unload()
    Upscaler.built = 0
    yield seen
    loader.unload()


def test_without_the_package(bcnodes, comfy_stubs, monkeypatch):
    monkeypatch.setitem(sys.modules, "sesqui_lsr", None)  # import fails
    with pytest.raises(RuntimeError, match=r"^Install SesquiLSR in custom_nodes and restart ComfyUI to use sesquilsr_wan21\.$"):
        bcnodes["models.sesqui_lsr.inference"].upscale(torch.zeros(1, 16, 4, 4), 8, 8)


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
