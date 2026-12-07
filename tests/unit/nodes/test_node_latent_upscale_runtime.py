"""Latent Upscale ("Wan 2.1 2x") through ComfyUI's executor in this process (comfy_runtime), on a seeded random
LatentModel3d saved as a file the node picks from the latent_upscale_models folder. A video-shaped Wan latent
(1, 16, 2, 6, 8) and Empty SD3 Latent Image's (1, 16, 6, 8) come out doubled on height and width, equal to the network
run directly, with the latent's other fields kept; test-only output nodes keep the latents."""

import os

import pytest

from _prompt import N


@pytest.fixture(scope="module")
def upscaled(bcnodes, comfy_runtime):
    """-> (the latent dicts kept by key or None when the prompt failed, the network the file holds)."""
    import folder_paths
    import nodes
    import torch
    from safetensors.torch import save_file

    loader = bcnodes["models.wan_latent_upscale.loader"]
    arch = bcnodes["models.wan_latent_upscale.arch"]
    root = folder_paths.get_folder_paths("latent_upscale_models")[0]
    os.makedirs(root, exist_ok=True)
    torch.manual_seed(0)
    net = arch.LatentModel3d().eval()
    save_file({key: t.contiguous() for key, t in net.state_dict().items()}, os.path.join(root, "tiny_upscaler.safetensors"))
    kept = {}

    class VideoLatent:
        """A test-only node: a seeded noise Wan latent, 2 frames of 6 x 8."""
        RETURN_TYPES = ("LATENT",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ({"samples": torch.randn(1, 16, 2, 6, 8, generator=torch.Generator().manual_seed(2)), "batch_index": [0]},)

    class KeepLatent:
        """A test-only output node: keeps the latent dict it gets under `key`."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"value": ("LATENT",), "key": ("STRING", {"default": ""})}}

        def keep(self, value, key):
            kept[key] = dict(value)
            return {}

    prompt = {
        "1": N("BCTest_VideoLatent"),
        "2": N("BC_LatentUpscale", samples=["1", 0], model="Wan 2.1 2x", upscale_model_name="tiny_upscaler.safetensors"),
        "3": N("BCTest_KeepLatentDict", value=["2", 0], key="video"), "4": N("BCTest_KeepLatentDict", value=["1", 0], key="video_in"),
        "5": N("EmptySD3LatentImage", width=64, height=48, batch_size=1),
        "6": N("BC_LatentUpscale", samples=["5", 0], model="Wan 2.1 2x", upscale_model_name="tiny_upscaler.safetensors"),
        "7": N("BCTest_KeepLatentDict", value=["6", 0], key="image"), "8": N("BCTest_KeepLatentDict", value=["5", 0], key="image_in"),
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_VideoLatent", VideoLatent)
        mp.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_KeepLatentDict", KeepLatent)
        try:
            executor, valid = comfy_runtime.run(prompt)
        finally:
            loader.unload()
    return (kept if valid[0] and executor.success else None), net


@pytest.fixture
def kept(upscaled):
    assert upscaled[0] is not None, "the prompt failed"
    return upscaled[0]


def test_the_prompt_validates_and_runs(upscaled):
    assert upscaled[0] is not None


def test_a_video_latent_comes_out_doubled_the_networks_own_output(kept, upscaled):
    import torch

    with torch.no_grad():
        video, reference = kept["video"]["samples"], upscaled[1](kept["video_in"]["samples"])
    assert video.shape == (1, 16, 2, 12, 16)
    # float32 rounding only: the executor's CPU convolutions differ from this call's in the last bits (4e-6 seen)
    assert torch.allclose(video, reference, rtol=0, atol=1e-5), (video - reference).abs().max()


def test_an_image_latent_4d_comes_out_doubled_the_network_on_its_single_frame(kept, upscaled):
    import torch

    with torch.no_grad():
        image, reference = kept["image"]["samples"], upscaled[1](kept["image_in"]["samples"].unsqueeze(2)).squeeze(2)
    assert image.shape == (1, 16, 12, 16)
    assert torch.allclose(image, reference, rtol=0, atol=1e-5), (image - reference).abs().max()


def test_the_latents_other_fields_are_kept(kept):
    assert kept["video"]["batch_index"] == [0]
    assert {k for k in kept["image"] if k != "samples"} == {k for k in kept["image_in"] if k != "samples"}
