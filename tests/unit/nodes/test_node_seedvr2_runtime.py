"""The SeedVR2 helper nodes against ComfyUI's own SeedVR2 nodes, in this process (comfy_runtime): SeedVR2 Framing
Downscale's outputs validate into SeedVR2 Resize and a preview (running it needs SAM 3); SeedVR2 Chunk Size's INT
drives core's Split SeedVR2 Latent in manual mode, and SeedVR2 Temporal Split, on a card whose memory is set by
replacing comfy.model_management.get_total_memory; SeedVR2 Temporal Split's chunk list feeds core's Apply SeedVR2
Conditioning and a per-chunk latent node (the sampler's place) one chunk at a time, as core's Split's list does, and
SeedVR2 Temporal Merge joins them back."""

import types
import uuid

import pytest

from _prompt import N, node_class


def test_framing_downscale_factor_into_seedvr2_resize_and_face_fraction_into_preview_any_validate(comfy_runtime):
    import execution

    framing = node_class("BC_SeedVR2FramingDownscale").INPUT_TYPES()["required"]
    prompt = {
        "1": N("EmptyImage", width=96, height=64, batch_size=1, color=0),
        "2": N("BC_SeedVR2FramingDownscale", image=["1", 0],
               **{k: v[1]["default"] for k, v in framing.items() if k != "image"}),
        "3": N("BC_SeedVR2Resize", image=["1", 0], upscale_factor=2.0, downscale_factor=["2", 0], max_resolution=0,
               emulate_bf16=False),
        "4": N("PreviewImage", images=["3", 0]),
        "5": N("PreviewAny", source=["2", 1]),
    }
    valid = comfy_runtime.loop.run_until_complete(execution.validate_prompt(str(uuid.uuid4()), prompt, None))
    assert valid[0], valid[1]


def test_chunk_size_gives_41_frames_on_a_31_36_gib_card_into_split_seedvr2_latents_manual_frames(comfy_runtime,
                                                                                                  monkeypatch):
    # Its INT goes into core's Split SeedVR2 Latent, manual mode, through the DynamicCombo sub-input
    # chunking_mode.frames_per_chunk. The card is a 5090's 31.36 GiB: a 1088x1920 clip gets 41 frames per chunk
    # (11 latent frames), so Split clamps a temporal_overlap of 100 to 10 latent frames.
    import comfy.model_management as mm

    monkeypatch.setattr(mm, "get_total_memory", lambda dev=None, torch_total_too=False: int(31.36 * 2 ** 30))
    executor, valid = comfy_runtime.run({
        "1": N("EmptyHunyuanLatentVideo", width=1920, height=1088, length=81, batch_size=1),
        "2": N("BC_SeedVR2ChunkSize", latent=["1", 0], safety_margin=0.64),
        "3": N("SeedVR2TemporalChunk", latent=["1", 0], temporal_overlap=100, chunking_mode="manual",
               **{"chunking_mode.frames_per_chunk": ["2", 0]}),
        "4": N("PreviewAny", source=["2", 0]),
        "5": N("PreviewAny", source=["3", 1]),
    })
    assert valid[0] and executor.success, valid[1]
    outputs = executor.history_result["outputs"]
    assert outputs["4"]["text"] == ["41"] and outputs["5"]["text"] == ["10"]


@pytest.fixture
def kept_conditions(comfy_runtime, monkeypatch):
    """Two test-only nodes for the module's prompt: BCTest_SeedVR2Model (a MODEL stand-in with the attributes core's
    Apply SeedVR2 Conditioning reads: model.diffusion_model.positive / negative_conditioning) and BCTest_KeepCond (an
    output node keeping the shape of each positive conditioning's `condition`). -> the list of kept shapes."""
    import nodes
    import torch

    kept = []

    class SeedVR2Model:
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            inner = types.SimpleNamespace(positive_conditioning=torch.zeros(4, 8), negative_conditioning=torch.ones(4, 8))
            return (types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=inner)),)

    class KeepCond:
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"positive": ("CONDITIONING",)}}

        def keep(self, positive):
            kept.append(tuple(positive[0][1]["condition"].shape))
            return {}

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_SeedVR2Model", SeedVR2Model)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_KeepCond", KeepCond)
    return kept


def test_temporal_split_chunks_feed_core_conditioning_and_merge_back(comfy_runtime, monkeypatch, kept_conditions):
    # 205 frames of 1088x1920 (52 latent frames) on a 31.36 GiB card: Chunk Size gives 41 frames (11 latent frames),
    # so the Split makes chunks at 0, 10, 20, 30, 40 and the last at 41 (52 - 11), all 11 long; core's Split would leave
    # a last chunk of 2 latent frames.
    import comfy.model_management as mm

    monkeypatch.setattr(mm, "get_total_memory", lambda dev=None, torch_total_too=False: int(31.36 * 2 ** 30))
    executor, valid = comfy_runtime.run({
        "1": N("EmptyHunyuanLatentVideo", width=1920, height=1088, length=205, batch_size=1),
        "2": N("BC_SeedVR2ChunkSize", latent=["1", 0], safety_margin=0.64),
        "3": N("BC_SeedVR2TemporalSplit", latent=["1", 0], frames_per_chunk=["2", 0], temporal_overlap=1),
        "4": N("BCTest_SeedVR2Model"),
        "5": N("SeedVR2Conditioning", model=["4", 0], vae_conditioning=["3", 0]),
        "6": N("BCTest_KeepCond", positive=["5", 0]),
        "7": N("LatentMultiply", samples=["3", 0], multiplier=2.0),
        "8": N("BC_SeedVR2TemporalMerge", latents=["7", 0], plan=["3", 1]),
        "9": N("PreviewAny", source=["8", 0]),
    })
    assert valid[0] and executor.success, (valid[1], executor.status_messages)
    # core's conditioning ran once per chunk: the latent plus its mask channel, 11 latent frames each
    assert kept_conditions == [(1, 17, 11, 136, 240)] * 6
    merged = executor.caches.outputs.get_local("8").outputs[0][0]
    assert tuple(merged["samples"].shape) == (1, 16, 52, 136, 240)
