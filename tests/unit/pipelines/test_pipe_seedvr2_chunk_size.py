"""SeedVR2 Chunk Size's pick (pipelines/seedvr2/chunk_size.py): the largest 4n+1 chunk with
8.36 GiB + 0.6075 GiB per megapixel per latent frame x (1 + safety_margin) inside the card's total, at most
the clip. The expected picks are worked out by hand from that formula:

  - 720p -> 1080p (the DiT at 1088x1920: latent 136 x 240, 2.08896 Mpx): a latent frame costs
    0.6075 x 2.08896 x 1.64 = 2.0812 GiB, so a 32 GB card (31.36 GiB) holds (31.36 - 8.36) / 2.0812 = 11.05
    -> 11 latent frames = 41 pixel frames, and a 96 GB card (94.97 GiB) 41.6 -> 41 = 161: the longest chunk
    measured to run on each card's 900-frame clip (49 failed on the first, 281 on the second);
  - 1080p -> 4K (2160x3840: latent 270 x 480, 8.2944 Mpx): 8.2637 GiB a latent frame, 2.78 -> 2 = 5 frames on
    the 32 GB card, 10.48 -> 10 = 37 on the 96 GB one.

The law's tests run with min_frames_per_chunk 1 (no minimum). The minimum's table (module doc of chunk_size.py)
runs on the 5090 at 1080p, where safety_margin 0.64 gives 41 frames (`safe`) and 0 gives 69 (`raw`: 23.0 /
(0.6075 x 2.08896) = 18.1 -> 18 latent frames), and at 4K, where `safe` is 5 and `raw` 13 (23.0 / 5.0388 = 4.56
-> 4 latent frames).

The default margin, 0.1, by the same formula (a latent frame costs 1.1 x the line: 1.39594 GiB at 1080p, 2.46344 at
1440p, 5.54274 at 4K): the 5090 holds 23.0 / 1.39594 = 16.5 -> 16 latent frames = 61 at 1080p and 23.0 / 2.46344 =
9.3 -> 9 = 33 at 1440p, both measured to run; 24 GB 10.95 -> 37, 48 GB 28.04 -> 109, 96 GB 62.04 -> 245 at 1080p;
at 4K 2.76 -> 5, 4.15 -> 13, 7.06 -> 25, 15.63 -> 57.
"""

import logging

import pytest
import torch

GIB = 2 ** 30


@pytest.fixture
def card(bcnodes, monkeypatch):
    import comfy.model_management as mm

    def set_total(gib):
        monkeypatch.setattr(mm, "get_total_memory", lambda dev=None, torch_total_too=False: int(gib * GIB))
    return set_total


def pick(bcnodes, frames, h, w, margin=0.64, batch=1, minimum=1, lock=True):
    # only the shape is read: a zero-stride view, no clip-sized buffer
    latent = {"samples": torch.zeros(()).expand(batch, 16, (frames - 1) // 4 + 1, h, w)}
    return bcnodes["pipelines.seedvr2.chunk_size"].frames_per_chunk(latent, margin, minimum, lock)[0]


@pytest.mark.parametrize("total_gib, h, w, expected", [
    (31.36, 136, 240, 41),   # 5090, 1080p: 11 latent frames
    (94.97, 136, 240, 161),  # RTX PRO 6000, 1080p: 41 latent frames
    (23.65, 136, 240, 25),   # 24 GB, 1080p: (23.65 - 8.36) / 2.0812 = 7.35 -> 7
    (47.50, 136, 240, 69),   # 48 GB, 1080p: 18.81 -> 18
    (31.36, 270, 480, 5),    # 5090, 4K
    (94.97, 270, 480, 37),   # RTX PRO 6000, 4K
])
def test_picks_by_card_and_size(bcnodes, card, total_gib, h, w, expected):
    card(total_gib)
    assert pick(bcnodes, 901, h, w) == expected


@pytest.mark.parametrize("total_gib, h, w, expected", [
    (31.36, 136, 240, 61),   # 5090, 720p -> 1.5x: measured to run (81-frame clip)
    (31.36, 180, 320, 33),   # 5090, 720p -> 2x (DiT 1440x2560): measured to run (97-frame clip)
    (23.65, 136, 240, 37),
    (47.50, 136, 240, 109),
    (94.97, 136, 240, 245),
    (23.65, 270, 480, 5),
    (31.36, 270, 480, 13),
    (47.50, 270, 480, 25),
    (94.97, 270, 480, 57),
])
def test_the_default_margin(bcnodes, card, total_gib, h, w, expected):
    card(total_gib)
    margin = bcnodes["models.seedvr2.dit"].SAFETY_MARGIN
    assert margin == 0.1 and pick(bcnodes, 901, h, w, margin=margin) == expected


def test_at_most_the_clip(bcnodes, card):
    card(94.97)
    assert pick(bcnodes, 81, 136, 240) == 81  # 161 fit, the clip has 81
    assert pick(bcnodes, 1, 136, 240) == 1


def test_the_margin_scales_the_part_per_frame(bcnodes, card):
    card(31.36)
    # margin 0: (31.36 - 8.36) / (0.6075 x 2.08896) = 18.1 -> 18 latent frames = 69 frames
    assert pick(bcnodes, 901, 136, 240, margin=0.0) == 69
    # margin 1: 23.0 / 2.5381 = 9.06 -> 9 = 33 frames
    assert pick(bcnodes, 901, 136, 240, margin=1.0) == 33


def test_a_batch_counts_as_more_pixels(bcnodes, card):
    card(31.36)
    # two videos of 1080p: 4.1779 Mpx, 4.1625 GiB a latent frame: 5.5 -> 5 = 17 frames
    assert pick(bcnodes, 901, 136, 240, batch=2) == 17


def test_a_card_too_small_gets_one_frame_and_a_warning_without_the_lock(bcnodes, card, caplog):
    card(8.0)  # below the fixed part
    with caplog.at_level(logging.WARNING):
        assert pick(bcnodes, 901, 136, 240, lock=False) == 1
    assert "lower the resolution" in caplog.text
    with pytest.raises(ValueError, match="at most 0 frames per chunk"):
        pick(bcnodes, 901, 136, 240)


# -- the minimum ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("asked, rounded", [(33, 33), (35, 37), (30, 33), (34, 37), (37, 37), (1, 1), (2, 5), (0, 1)])
def test_the_minimum_is_rounded_up_to_4n_plus_1(bcnodes, asked, rounded):
    assert bcnodes["pipelines.seedvr2.chunk_size"].at_least_4n1(asked) == rounded


def test_a_rounded_minimum_is_used_and_logged(bcnodes, card, caplog):
    card(31.36)
    with caplog.at_level(logging.INFO):
        assert pick(bcnodes, 901, 136, 240, minimum=43) == 69  # 43 -> 45, between safe 41 and raw 69: raw
    assert "min_frames_per_chunk 43 rounded up to 45" in caplog.text


def test_safe_at_or_above_the_minimum_is_todays_pick(bcnodes, card, caplog):
    card(31.36)
    with caplog.at_level(logging.WARNING):
        assert pick(bcnodes, 901, 136, 240, minimum=33) == 41
        assert pick(bcnodes, 901, 136, 240, minimum=41) == 41
    assert caplog.text == ""


@pytest.mark.parametrize("minimum", [45, 49, 69])
def test_between_safe_and_raw_the_longest_without_the_margin_with_a_warning(bcnodes, card, caplog, minimum):
    card(31.36)
    with caplog.at_level(logging.WARNING):
        assert pick(bcnodes, 901, 136, 240, minimum=minimum) == 69
    assert "edge of the card's memory" in caplog.text


def test_above_raw_the_lock_stops_with_what_to_do(bcnodes, card):
    card(31.36)
    with pytest.raises(ValueError) as err:
        pick(bcnodes, 901, 136, 240, minimum=73)  # raw is 69
    text = str(err.value)
    assert "below 73 frames per chunk the output shimmers" in text and "upscale_factor" in text and "max_resolution" in text
    assert "RTX PRO 6000" in text and "shorten the clip to 69 frames" in text and "quality_lock" in text


def test_4k_on_a_32_gb_card_stops_under_the_default_minimum(bcnodes, card):
    card(31.36)
    with pytest.raises(ValueError, match="shorten the clip to 13 frames"):
        pick(bcnodes, 901, 270, 480, minimum=33)


def test_above_raw_without_the_lock_the_safe_pick_with_a_warning(bcnodes, card, caplog):
    card(31.36)
    with caplog.at_level(logging.WARNING):
        assert pick(bcnodes, 901, 270, 480, minimum=33, lock=False) == 5
    assert "shimmer" in caplog.text


@pytest.mark.parametrize("frames, total_gib, h, w", [
    (33, 31.36, 136, 240),  # under safe (41)
    (61, 31.36, 136, 240),  # above safe, under raw (69)
    (13, 31.36, 270, 480),  # 4K: under raw (13), above safe (5), below the minimum
    (9, 31.36, 270, 480),
])
def test_a_clip_that_fits_one_chunk_is_one_chunk_whatever_the_minimum(bcnodes, card, frames, total_gib, h, w):
    card(total_gib)
    assert pick(bcnodes, frames, h, w, minimum=81) == frames


def test_one_chunk_above_the_margin_warns(bcnodes, card, caplog):
    card(31.36)
    with caplog.at_level(logging.WARNING):
        assert pick(bcnodes, 61, 136, 240, minimum=33) == 61
    assert "may run out of memory" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert pick(bcnodes, 33, 136, 240, minimum=33) == 33
    assert caplog.text == ""


def test_not_a_seedvr2_latent(bcnodes, card):
    card(31.36)
    chunk = bcnodes["pipelines.seedvr2.chunk_size"]
    with pytest.raises(ValueError, match="SeedVR2 latent"):
        chunk.frames_per_chunk({"samples": torch.zeros(1, 4, 64, 64)}, 0.64)
    with pytest.raises(ValueError, match="SeedVR2 latent"):
        chunk.frames_per_chunk({"samples": torch.zeros(1, 4, 5, 64, 64)}, 0.64)
    with pytest.raises(ValueError, match="safety_margin"):
        chunk.frames_per_chunk({"samples": torch.zeros(1, 16, 5, 8, 8)}, -0.1)
