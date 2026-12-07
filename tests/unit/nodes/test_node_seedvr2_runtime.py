"""The SeedVR2 helper nodes against ComfyUI's own SeedVR2 nodes, in this process (comfy_runtime): SeedVR2 Framing
Downscale's outputs validate into SeedVR2 Resize and a preview (running it needs SAM 3); SeedVR2 Chunk Size's INT
drives core's Split SeedVR2 Latent in manual mode, on a card whose memory is set by replacing
comfy.model_management.get_total_memory."""

import uuid

from _prompt import N


def test_framing_downscale_factor_into_seedvr2_resize_and_face_fraction_into_preview_any_validate(comfy_runtime):
    import execution
    import nodes

    framing = nodes.NODE_CLASS_MAPPINGS["BC_SeedVR2FramingDownscale"].INPUT_TYPES()["required"]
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
