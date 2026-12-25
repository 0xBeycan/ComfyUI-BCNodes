"""SeedVR2 Chunk Size, the surface: a LATENT and the safety_margin widget (default the DiT law's 0.25, advanced) in,
the optional min_frames_per_chunk (33, step 4) and quality_lock (on) widgets, one INT out under the name Split
SeedVR2 Latent's sub-input has (frames_per_chunk), the SeedVR2 category, and every input handed to the flow under
its own name (the optional ones at their defaults when a prompt lacks them). That the INT reaches Split SeedVR2
Latent's manual frames_per_chunk through ComfyUI's validation and executor is in
tests/unit/nodes/test_node_seedvr2_runtime.py."""

import torch


def test_surface(bcnodes):
    mod = bcnodes["seedvr2"]
    cls = mod.SeedVR2ChunkSize
    inputs = cls.INPUT_TYPES()
    required = inputs["required"]
    assert set(inputs) == {"required", "optional"}
    assert list(required) == ["latent", "safety_margin"]
    # optional, so a saved workflow or API prompt without them validates and runs with the defaults
    optional = inputs["optional"]
    assert list(optional) == ["min_frames_per_chunk", "quality_lock"]
    assert optional["min_frames_per_chunk"][0] == "INT"
    assert (optional["min_frames_per_chunk"][1]["default"], optional["min_frames_per_chunk"][1]["step"]) == (33, 4)
    assert optional["quality_lock"][0] == "BOOLEAN" and optional["quality_lock"][1]["default"] is True
    assert required["latent"][0] == "LATENT"
    margin = required["safety_margin"]
    assert margin[0] == "FLOAT" and (margin[1]["default"], margin[1]["min"], margin[1]["max"]) == (0.25, 0.0, 4.0)
    assert margin[1]["advanced"] is True
    assert margin[1]["default"] == bcnodes["models.seedvr2.dit"].SAFETY_MARGIN
    assert (cls.RETURN_TYPES, cls.RETURN_NAMES, cls.FUNCTION, cls.CATEGORY) == (("INT",), ("frames_per_chunk",), "size", "BCNodes/seedvr2")
    assert not getattr(cls, "OUTPUT_NODE", False) and not hasattr(cls, "HEAVY_OUTPUTS")
    assert mod.NODE_DISPLAY_NAME_MAPPINGS["BC_SeedVR2ChunkSize"] == "SeedVR2 Chunk Size"


def test_inputs_reach_the_flow_by_name(bcnodes, monkeypatch):
    seen = {}

    def frames_per_chunk(latent, safety_margin, min_frames_per_chunk, quality_lock):
        seen.update(latent=latent, safety_margin=safety_margin, min_frames_per_chunk=min_frames_per_chunk, quality_lock=quality_lock)
        return (41,)

    monkeypatch.setattr(bcnodes["pipelines.seedvr2.chunk_size"], "frames_per_chunk", frames_per_chunk)
    latent = {"samples": torch.zeros(1, 16, 3, 2, 2)}
    node = bcnodes["seedvr2"].SeedVR2ChunkSize()
    assert node.size(latent, 0.5, min_frames_per_chunk=21, quality_lock=False) == (41,)
    assert seen == {"latent": latent, "safety_margin": 0.5, "min_frames_per_chunk": 21, "quality_lock": False}
    node.size(latent, 0.5)  # a prompt without the optional inputs: their defaults
    assert (seen["min_frames_per_chunk"], seen["quality_lock"]) == (33, True)
