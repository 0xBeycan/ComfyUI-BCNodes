"""VAE Loader ("Wan 2.1") through ComfyUI's executor in this process (comfy_runtime), on tiny Wan 2.1 VAEs (dim 16,
core's WanVAE at its own init) saved in the vae folder: a plain one (decoder head 3 channels) and a packed one (12, as
Wan2.1-VAE-upscale2x), plus a tiny TAESD for another model's file. The latent is seeded noise; test-only output nodes
keep the tensors each decode and encode gives.

The plain file decodes exactly as through core's Load VAE, with no console line. The packed file, through core's VAE
Decode, is core's own decoder output for that file (core's Load VAE hands its 12 channels on as they are) unpacked
pixel by pixel into the 2x image, channel c x 4 + i x 2 + j to pixel (2h + i, 2w + j); VAE Decode (Tiled) gives the
same image in one tile and the 2x size in several; VAE Encode is core's own; one console line names the file. The
TAESD file is refused."""

import os

import pytest

from _prompt import N


@pytest.fixture(scope="module")
def decoded(comfy_runtime, log_lines):
    """-> (the tensors kept by key or None when the prompt failed, the console lines of that run, the execution
    errors of the TAESD prompt)."""
    import comfy.ldm.wan.vae
    import folder_paths
    import nodes
    import torch
    from comfy.taesd.taesd import TAESD
    from safetensors.torch import save_file

    root = folder_paths.get_folder_paths("vae")[0]
    os.makedirs(root, exist_ok=True)
    torch.manual_seed(0)
    for name, conv_out in (("tiny_wan.safetensors", 3), ("tiny_wan_2x.safetensors", 12)):
        # core builds the VAE without initialising its weights: seeded noise, RMS norm scales at 1
        net = comfy.ldm.wan.vae.WanVAE(dim=16, z_dim=16, temperal_downsample=[False, True, True], conv_out_channels=conv_out)
        save_file({key: torch.ones(t.shape) if key.endswith("gamma") else torch.randn(t.shape) * 0.05
                   for key, t in net.state_dict().items()}, os.path.join(root, name))
    save_file({key: t.contiguous() for key, t in TAESD().state_dict().items()}, os.path.join(root, "tiny_taesd.safetensors"))
    kept = {}

    class RandLatent:
        """A test-only node: a seeded noise Wan latent, 1 frame of 12 x 16."""
        RETURN_TYPES = ("LATENT",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ({"samples": torch.randn(1, 16, 1, 12, 16, generator=torch.Generator().manual_seed(1))},)

    def keeper(kind):
        class Keep:
            """A test-only output node: keeps the tensor it gets under `key`."""
            RETURN_TYPES = ()
            FUNCTION = "keep"
            OUTPUT_NODE = True
            CATEGORY = "testing"

            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"value": (kind,), "key": ("STRING", {"default": ""})}}

            def keep(self, value, key):
                kept[key] = (value["samples"] if kind == "LATENT" else value).clone()
                return {}
        return Keep

    tiled = dict(temporal_size=64, temporal_overlap=8)
    prompt = {
        "1": N("BCTest_RandLatent"),
        "2": N("BC_VAELoader", model="Wan 2.1", vae_name="tiny_wan_2x.safetensors"),
        "3": N("VAEDecode", samples=["1", 0], vae=["2", 0]), "4": N("BCTest_KeepImage", value=["3", 0], key="ours"),
        "5": N("VAELoader", vae_name="tiny_wan_2x.safetensors"),
        "6": N("VAEDecode", samples=["1", 0], vae=["5", 0]), "7": N("BCTest_KeepImage", value=["6", 0], key="core"),
        "8": N("VAEDecodeTiled", samples=["1", 0], vae=["2", 0], tile_size=512, overlap=64, **tiled),
        "9": N("BCTest_KeepImage", value=["8", 0], key="tiled_one"),
        "10": N("VAEDecodeTiled", samples=["1", 0], vae=["2", 0], tile_size=64, overlap=32, **tiled),
        "11": N("BCTest_KeepImage", value=["10", 0], key="tiled_many"),
        "12": N("VAEEncode", pixels=["3", 0], vae=["2", 0]), "13": N("BCTest_KeepLatent2", value=["12", 0], key="enc_ours"),
        "14": N("VAEEncode", pixels=["3", 0], vae=["5", 0]), "15": N("BCTest_KeepLatent2", value=["14", 0], key="enc_core"),
        "16": N("BC_VAELoader", model="Wan 2.1", vae_name="tiny_wan.safetensors"),
        "17": N("VAEDecode", samples=["1", 0], vae=["16", 0]), "18": N("BCTest_KeepImage", value=["17", 0], key="plain_ours"),
        "19": N("VAELoader", vae_name="tiny_wan.safetensors"),
        "20": N("VAEDecode", samples=["1", 0], vae=["19", 0]), "21": N("BCTest_KeepImage", value=["20", 0], key="plain_core"),
    }
    refused = {"1": N("BC_VAELoader", model="Wan 2.1", vae_name="tiny_taesd.safetensors"), "2": N("PreviewAny", source=["1", 0])}
    with pytest.MonkeyPatch.context() as mp:
        for key, cls in (("BCTest_RandLatent", RandLatent), ("BCTest_KeepImage", keeper("IMAGE")),
                         ("BCTest_KeepLatent2", keeper("LATENT"))):
            mp.setitem(nodes.NODE_CLASS_MAPPINGS, key, cls)
        with log_lines() as lines:
            executor, valid = comfy_runtime.run(prompt)
        ran = valid[0] and executor.success
        refusal, refused_valid = comfy_runtime.run(refused, extra_data={"client_id": "test"})
    errors = [data.get("exception_message", "") for event, data in refusal.server.events if event == "execution_error"]
    return (kept if ran else None), list(lines), (refused_valid[0] and refusal.success, errors)


@pytest.fixture
def kept(decoded):
    assert decoded[0] is not None, "the prompt failed"
    return decoded[0]


def test_the_prompt_validates_and_runs(decoded):
    assert decoded[0] is not None


def test_every_output_is_finite(kept):
    """The comparisons below mean something."""
    import torch

    assert [k for k, t in kept.items() if not torch.isfinite(t).all()] == []


def test_core_load_vae_hands_the_packed_files_12_channels_on_at_1x(kept):
    assert kept["core"].shape == (1, 96, 128, 12)


def test_the_packed_file_decodes_to_core_decoder_output_unpacked_into_the_2x_image(kept):
    import torch

    core = kept["core"]
    reference = torch.empty(1, 12 * 8 * 2, 16 * 8 * 2, 3, dtype=core.dtype)
    for c in range(3):
        for i in range(2):
            for j in range(2):
                reference[:, i::2, j::2, c] = core[..., c * 4 + i * 2 + j]
    ours = kept["ours"]
    assert ours.shape == (1, 192, 256, 3)
    assert torch.equal(ours, reference)


def test_vae_decode_tiled_in_one_tile_gives_the_same_image(kept):
    import torch

    assert torch.allclose(kept["tiled_one"], kept["ours"], atol=1e-6), (kept["tiled_one"] - kept["ours"]).abs().max()


def test_vae_decode_tiled_in_several_tiles_gives_the_2x_image(kept):
    import torch

    assert kept["tiled_many"].shape == (1, 192, 256, 3)
    assert bool(torch.isfinite(kept["tiled_many"]).all())


def test_vae_encode_is_core_own(kept):
    import torch

    assert torch.equal(kept["enc_ours"], kept["enc_core"]), (kept["enc_ours"] - kept["enc_core"]).abs().max()


def test_the_plain_file_decodes_exactly_as_through_core_load_vae(kept):
    import torch

    assert kept["plain_ours"].shape == (1, 96, 128, 3)
    assert torch.equal(kept["plain_ours"], kept["plain_core"]), (kept["plain_ours"] - kept["plain_core"]).abs().max()


def test_one_console_line_for_the_packed_file_only(decoded):
    ours = [line for line in decoded[1] if line.startswith("[BCNodes] VAE Loader")]
    assert ours == ["[BCNodes] VAE Loader: tiny_wan_2x.safetensors: the decoder packs a 2x image into 12 channels: "
                    "it decodes at 2x"]


def test_another_models_file_is_refused_naming_it(decoded):
    success, errors = decoded[2]
    assert not success
    assert any(e.startswith("tiny_taesd.safetensors is not a Wan 2.1 VAE") for e in errors), errors
