"""SeedVR2 Temporal Split / Merge (pipelines/seedvr2/temporal.py) against ComfyUI's own pair, Split SeedVR2 Latent and
Merge SeedVR2 Latents (comfy_extras/nodes_seedvr.py, their real classes called in this process):

  - the split geometry: uniform steps give core's chunks exactly; otherwise every chunk is full length and the last
    ends with the clip; a clip that fits one chunk is one chunk; the overlap is clamped to the chunk - 1; a
    frames_per_chunk that is not 4n+1 or a negative overlap stops with an error;
  - the merge: with uniform steps core's Merge's latent bit for bit (overlap 0, 1, 2, 3); where the end-aligned last
    chunk shares L > overlap frames, the earlier chunk's frames for the first L - overlap and core's crossfade over the
    last `overlap` only; a round trip of unchanged chunks gives the clip back; a chunk count or length other than the
    plan's stops with an error.
"""

import pytest
import torch


@pytest.fixture
def temporal(bcnodes):
    return bcnodes["pipelines.seedvr2.temporal"]


def clip(t, b=1, h=3, w=2, seed=0):
    return {"samples": torch.randn(b, 16, t, h, w, generator=torch.Generator().manual_seed(seed))}


def sampled(chunks):
    """The sampler stand-in: each chunk changed in its own way, so a merge that takes a frame from the wrong chunk shows."""
    return [{"samples": entry["samples"] * (1.5 + i) + i} for i, entry in enumerate(chunks)]


def core_split(latent, frames, overlap):
    from comfy_extras.nodes_seedvr import SeedVR2TemporalChunk

    out = SeedVR2TemporalChunk.execute(latent, overlap, {"chunking_mode": "manual", "frames_per_chunk": frames})
    return out.args[0], out.args[1]


def core_merge(latents, overlap):
    from comfy_extras.nodes_seedvr import SeedVR2TemporalMerge

    return SeedVR2TemporalMerge.execute(latents, [overlap]).args[0]


# -- geometry ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("total, frames, overlap, starts, chunk, kept_overlap", [
    (17, 33, 1, [0, 8], 9, 1),            # uniform: (17 - 9) is one step of 8
    (25, 33, 1, [0, 8, 16], 9, 1),        # uniform, three chunks
    (51, 33, 1, [0, 8, 16, 24, 32, 40, 42], 9, 1),  # 201 pixel frames: core's last chunk would be 3 latent frames (9 px)
    (20, 33, 2, [0, 7, 11], 9, 2),        # end-aligned: the last starts at 20 - 9
    (10, 33, 1, [0, 1], 9, 1),            # one frame past a chunk: the last shares 8 latent frames
    (9, 33, 1, [0], 9, 0),                # exactly one chunk
    (5, 33, 1, [0], 5, 0),                # shorter than a chunk: the clip, one chunk
    (20, 33, 50, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 9, 8),  # overlap clamped to chunk - 1
    (6, 1, 3, [0, 1, 2, 3, 4, 5], 1, 0),  # one-frame chunks: no overlap possible
    (13, 21, 0, [0, 6, 7], 6, 0),         # no overlap, the last end-aligned
])
def test_plan(temporal, total, frames, overlap, starts, chunk, kept_overlap):
    plan = temporal.plan_chunks(total, frames, overlap)
    assert plan == {"starts": starts, "chunk": chunk, "overlap": kept_overlap, "total": total}


def test_every_chunk_is_full_length_and_the_last_ends_with_the_clip(temporal):
    latent = clip(51)
    chunks, plan = temporal.split(latent, 33, 1)
    z = latent["samples"]
    assert [c["samples"].shape[2] for c in chunks] == [9] * 7
    for start, chunk in zip(plan["starts"], chunks):
        assert torch.equal(chunk["samples"], z[:, :, start:start + 9]) and chunk["samples"].is_contiguous()
    assert plan["starts"][-1] + 9 == 51


# uniform: (total - chunk) is a whole number of steps (chunk - overlap), or the clip is one chunk
@pytest.mark.parametrize("total, frames, overlap", [(17, 33, 1), (25, 33, 1), (22, 21, 2), (21, 21, 3), (12, 9, 0),
                                                    (5, 33, 1), (29, 17, 1), (16, 21, 1)])
def test_uniform_steps_are_cores_chunks(temporal, total, frames, overlap):
    latent = clip(total)
    ours, plan = temporal.split(latent, frames, overlap)
    theirs, their_overlap = core_split(latent, frames, overlap)
    assert len(ours) == len(theirs) and plan["overlap"] == their_overlap
    assert all(torch.equal(a["samples"], b["samples"]) for a, b in zip(ours, theirs))


def test_the_chunk_dicts_are_cores_shape(temporal):
    # a chunk is a copy of the latent dict with its slice, as core's Split makes it: the other keys ride along
    latent = {**clip(17), "batch_index": [0]}
    ours, _ = temporal.split(latent, 33, 1)
    theirs, _ = core_split(latent, 33, 1)
    assert [sorted(c) for c in ours] == [sorted(c) for c in theirs] == [["batch_index", "samples"]] * 2


@pytest.mark.parametrize("frames, overlap, match", [(32, 1, "4n\\+1"), (0, 1, "4n\\+1"), (33, -1, "temporal_overlap")])
def test_bad_settings_stop(temporal, frames, overlap, match):
    with pytest.raises(ValueError, match=match):
        temporal.split(clip(17), frames, overlap)


def test_not_a_seedvr2_latent_stops(temporal):
    with pytest.raises(ValueError, match="SeedVR2 latent"):
        temporal.split({"samples": torch.zeros(1, 4, 5, 8, 8)}, 33, 1)


# -- merge ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("total, frames, overlap", [(17, 33, 1), (25, 33, 1), (22, 21, 2), (21, 21, 3), (12, 9, 0),
                                                    (29, 17, 1), (16, 21, 1)])
def test_uniform_merge_is_cores_bit_for_bit(temporal, total, frames, overlap):
    latent = clip(total, b=2)
    chunks, plan = temporal.split(latent, frames, overlap)
    assert plan["starts"] == list(range(0, total, plan["chunk"] - plan["overlap"]))[:len(plan["starts"])]  # uniform
    done = sampled(chunks)
    ours, theirs = temporal.merge(done, plan)[0], core_merge(done, plan["overlap"])
    assert ours["samples"].dtype == theirs["samples"].dtype and torch.equal(ours["samples"], theirs["samples"])


def test_one_chunk_merges_to_itself(temporal):
    latent = clip(5)
    chunks, plan = temporal.split(latent, 33, 1)
    out = temporal.merge(chunks, plan)[0]
    assert out["samples"] is chunks[0]["samples"]


@pytest.mark.parametrize("total, frames, overlap", [(51, 33, 1), (20, 33, 2), (10, 33, 1), (13, 21, 0), (23, 21, 3)])
def test_an_unchanged_round_trip_gives_the_clip(temporal, total, frames, overlap):
    latent = clip(total)
    chunks, plan = temporal.split(latent, frames, overlap)
    out = temporal.merge(chunks, plan)[0]["samples"]
    # every crossfade blends two copies of the same frame: equal within one float32 rounding
    assert out.shape == latent["samples"].shape and torch.allclose(out, latent["samples"], atol=1e-5, rtol=0)


def test_a_long_shared_region_keeps_the_earlier_chunk_and_crossfades_only_the_last_overlap(temporal):
    from comfy_extras.nodes_seedvr import _seedvr2_chunk_crossfade_weights

    total, overlap = 20, 3
    chunks, plan = temporal.split(clip(total), 33, overlap)  # chunk 9: starts 0, 6, 11; the last shares 4 with [6, 15)
    assert plan["starts"] == [0, 6, 11]
    a, b, c = (entry["samples"] for entry in sampled(chunks))
    out = temporal.merge([{"samples": a}, {"samples": b}, {"samples": c}], plan)[0]["samples"]
    w = _seedvr2_chunk_crossfade_weights(overlap, a.device, a.dtype).view(1, 1, overlap, 1, 1)
    expected = torch.empty_like(out)
    expected[:, :, 0:9] = a
    expected[:, :, 6:9] = a[:, :, 6:9] * w + b[:, :, 0:3] * (1.0 - w)  # a regular overlap: core's crossfade
    expected[:, :, 9:15] = b[:, :, 3:9]
    # [11, 15) is shared by b and c, 4 > 3 frames: frame 11 stays b's, [12, 15) is crossfaded, then c alone
    expected[:, :, 12:15] = expected[:, :, 12:15] * w + c[:, :, 1:4] * (1.0 - w)
    expected[:, :, 15:20] = c[:, :, 4:9]
    assert torch.equal(out[:, :, 11], b[:, :, 5]) and torch.equal(out, expected)


def test_overlap_zero_with_an_end_aligned_last_chunk_keeps_the_earlier_frames(temporal):
    chunks, plan = temporal.split(clip(13), 21, 0)  # chunk 6: starts 0, 6, 7
    a, b, c = (entry["samples"] for entry in sampled(chunks))
    out = temporal.merge([{"samples": a}, {"samples": b}, {"samples": c}], plan)[0]["samples"]
    assert torch.equal(out, torch.cat([a, b, c[:, :, 5:]], dim=2))


def test_the_noise_mask_is_dropped_as_core_drops_it(temporal):
    chunks, plan = temporal.split({**clip(17), "noise_mask": torch.ones(1)}, 33, 1)
    assert "noise_mask" not in temporal.merge(chunks, plan)[0]


@pytest.mark.parametrize("change, match", [
    (lambda chunks: chunks[:-1], "got 1 chunks, the plan has 2"),
    (lambda chunks: [chunks[0], {"samples": chunks[1]["samples"][:, :, :5]}], "chunk 1"),
    (lambda chunks: [chunks[0], {"samples": chunks[1]["samples"][:, :, :, :2]}], "chunk 1"),
])
def test_chunks_other_than_the_plans_stop(temporal, change, match):
    chunks, plan = temporal.split(clip(17), 33, 1)
    with pytest.raises(ValueError, match=match):
        temporal.merge(change(chunks), plan)
