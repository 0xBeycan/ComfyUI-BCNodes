"""BiRefNet, Depth Anything V2 Small and the Wan 2.1 latent upscaler under ComfyUI's model management, in this process:
each loader's module is in a ModelPatcher the model center holds, which load_models_gpu loads at every call, so
current_loaded_models holds it, a second call keeps it loaded, ComfyUI's unload_all_models (its free; its memory
pressure frees through the same unload) takes it out, and the next call brings the same module back. Every output
equals the path before (the module moved to the device in its dtype by the loader itself), bit for bit. Stand-in architectures (one convolution) for
BiRefNet and Depth Anything, the upscaler's own LatentModel3d, seeded weights in temporary files; on the CPU the device
and the offload device are one, so the move itself is core's."""

import pytest

MODELS = ("BiRefNet", "Depth Anything V2 Small", "Wan 2.1 2x latent upscaler")


@pytest.fixture(scope="module")
def cycles(bcnodes, tmp_path_factory, center_held):
    """-> {label: ((loaded, kept loaded, freed, back), (first, second, again, before))}: each model's call through its
    loader, a second call, unload_all_models and the next call, and the output of the path before."""
    import comfy.model_management as mm
    import torch
    from safetensors.torch import save_file

    root = tmp_path_factory.mktemp("managed")
    device = mm.get_torch_device()

    class Matting(torch.nn.Module):
        """BiRefNet's place: (B, 3, res, res) -> (B, 1, res, res) logits."""

        def __init__(self, backbone=None):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 1, 3, padding=1)

        def forward(self, x):
            return self.conv(x)

    class Depth(Matting):
        """Depth Anything V2's place: (B, 3, H, W) -> (B, H, W)."""

        def forward(self, x):
            return self.conv(x)[:, 0]

    def reference(cls, state, dtype):
        """The module as the loader built it before: loaded, eval, moved to the device in its dtype."""
        net = cls()
        net.load_state_dict(state)
        return net.eval().to(device=device, dtype=dtype)

    def managed(patcher):
        return any(lm.model is patcher for lm in mm.current_loaded_models)

    def held():
        """The ModelPatcher the model center holds: the one model of a cycle (each ends with its loader's unload)."""
        (patcher,) = center_held().values()
        return patcher

    def cycle(loader, run, before):
        """`run()` through the loader twice, then after unload_all_models; `before()` the output of the path before."""
        first = run()
        patcher = held()
        module, loaded = patcher.model, managed(patcher)
        second = run()
        kept = held() is patcher and managed(patcher)
        mm.unload_all_models()
        freed = not managed(patcher)
        again = run()
        back = held() is patcher and patcher.model is module and managed(patcher)
        outputs = first, second, again, before()
        loader.unload()
        return (loaded, kept, freed, back), outputs

    torch.manual_seed(5)
    rgb = torch.rand(2, 48, 64, 3)
    results = {}
    with pytest.MonkeyPatch.context() as mp:
        birefnet = {name: bcnodes[f"models.birefnet.{name}"] for name in ("loader", "inference", "arch")}
        state = Matting().state_dict()
        save_file(state, str(root / "birefnet.safetensors"))
        mp.setattr(birefnet["loader"], "weights_path", lambda name: str(root / "birefnet.safetensors"))
        mp.setattr(birefnet["arch"], "BiRefNet", Matting)

        def birefnet_before():
            with pytest.MonkeyPatch.context() as before:
                before.setattr(birefnet["inference"], "load",
                               lambda name: (reference(Matting, state, torch.float32), device, torch.float32))
                return torch.stack(list(birefnet["inference"].matte("BiRefNet_lite", rgb)))

        results["BiRefNet"] = cycle(birefnet["loader"], lambda: torch.stack(list(birefnet["inference"].matte("BiRefNet_lite", rgb))),
                                    birefnet_before)

        depth = {name: bcnodes[f"models.depth_anything_v2.{name}"] for name in ("loader", "inference", "arch")}
        depth_state = Depth().state_dict()
        save_file(depth_state, str(root / "depth.safetensors"))
        mp.setattr(depth["loader"], "weights_path", lambda: str(root / "depth.safetensors"))
        mp.setattr(depth["arch"], "DepthAnythingV2", Depth)

        def depth_before():
            with pytest.MonkeyPatch.context() as before:
                before.setattr(depth["inference"], "load", lambda: (reference(Depth, depth_state, torch.float32), device))
                return depth["inference"].predictor()(rgb[0], 28, (48, 64))

        results["Depth Anything V2 Small"] = cycle(depth["loader"], lambda: depth["inference"].predictor()(rgb[0], 28, (48, 64)),
                                                   depth_before)

    upscaler = {name: bcnodes[f"models.wan_latent_upscale.{name}"] for name in ("loader", "inference", "arch")}
    upscaler_state = upscaler["arch"].LatentModel3d().state_dict()
    path = str(root / "upscaler.safetensors")
    save_file({key: t.contiguous() for key, t in upscaler_state.items()}, path)
    latent = torch.randn(1, 16, 2, 6, 8, generator=torch.Generator().manual_seed(6))

    def upscaler_before():
        with pytest.MonkeyPatch.context() as before:
            before.setattr(upscaler["inference"], "load", lambda path, memory_required: (
                reference(upscaler["arch"].LatentModel3d, upscaler_state, torch.float32), device))
            return upscaler["inference"].upscale(latent, path)

    results["Wan 2.1 2x latent upscaler"] = cycle(upscaler["loader"], lambda: upscaler["inference"].upscale(latent, path),
                                                  upscaler_before)
    return results


@pytest.mark.parametrize("label", MODELS)
def test_the_module_in_a_model_patcher_in_comfyui_loaded_models_kept_freed_and_loaded_back(cycles, label):
    """In a ModelPatcher in ComfyUI's loaded models, kept loaded by a second call, taken out by unload_all_models, the
    same module loaded back by the next call."""
    loaded, kept, freed, back = cycles[label][0]
    assert (loaded, kept, freed, back) == (True, True, True, True)


@pytest.mark.parametrize("label", MODELS)
def test_the_output_equals_the_path_before_bit_for_bit_every_time(cycles, label):
    import torch

    first, second, again, before = cycles[label][1]
    assert torch.equal(first, before)
    assert torch.equal(second, first)
    assert torch.equal(again, first)
