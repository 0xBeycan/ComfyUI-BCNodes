"""SeedVR2 Chunk Size's pick (pipelines/seedvr2/chunk_size.py): the largest 4n+1 chunk with
1.3 GiB + 0.2134 GiB per megapixel per latent frame x (1 + safety_margin) inside the card's total, at most
the clip. The expected picks are worked out by hand from that formula, at the default margin 0.25 unless said:

  - 720p -> 2x (the DiT at 1440x2560: latent 180 x 320, 3.6864 Mpx): a latent frame costs 0.2134 x 3.6864 x 1.25
    = 0.98330 GiB, so the 5090 (31.36 GiB) holds (31.36 - 1.3) / 0.98330 = 30.57 -> 30 latent frames = 117 pixel
    frames: 121 ran on the 5090, 161 ran out of memory;
  - 720p -> 3x (2160x3840: latent 270 x 480, 8.2944 Mpx): 2.21253 GiB a latent frame, 13.59 -> 13 = 49 on the
    5090: 49 ran, 65 ran out of memory;
  - 720p -> 1.5x (1088x1920: latent 136 x 240, 2.08896 Mpx): 0.55723 GiB, 53.95 -> 53 = 209 on the 5090 (161
    ran, the longest measured), and on a 24 GB card (23.65) 40.11 -> 157, 48 GB (47.50) 82.91 -> 325, 96 GB
    (94.97) 168.10 -> 669; at 3x 10.10 -> 37, 20.88 -> 77, 42.34 -> 165.

The law's tests run with min_frames_per_chunk 1 (no minimum). The minimum's table (module doc of chunk_size.py)
runs on the 5090 at 3x, where safety_margin 0.25 gives 49 frames (`safe`) and 0 gives 61 (`raw`: 30.06 /
(0.2134 x 8.2944) = 16.98 -> 16 latent frames; 65 ran out of memory), and on two 3x videos at once (16.5888 Mpx),
where `safe` is 21 (30.06 / 4.42507 = 6.79 -> 6) and `raw` 29 (8.49 -> 8): both under the default minimum 33.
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


def pick(bcnodes, frames, h, w, margin=0.25, batch=1, minimum=1, lock=True):
    # only the shape is read: a zero-stride view, no clip-sized buffer
    latent = {"samples": torch.zeros(()).expand(batch, 16, (frames - 1) // 4 + 1, h, w)}
    return bcnodes["pipelines.seedvr2.chunk_size"].frames_per_chunk(latent, margin, minimum, lock)[0]


@pytest.mark.parametrize("total_gib, h, w, expected", [
    (31.36, 180, 320, 117),  # 5090, 2x: 30 latent frames (121 ran, 161 ran out of memory)
    (31.36, 270, 480, 49),   # 5090, 3x: 13 latent frames (49 ran, 65 ran out of memory)
    (31.36, 136, 240, 209),  # 5090, 1.5x: 53 latent frames
    (31.36, 90, 160, 485),   # 5090, the DiT at 720x1280: 30.06 / 0.24578 = 122.3 -> 122
    (23.65, 136, 240, 157),
    (47.50, 136, 240, 325),
    (94.97, 136, 240, 669),
    (23.65, 270, 480, 37),
    (47.50, 270, 480, 77),
    (94.97, 270, 480, 165),
])
def test_picks_by_card_and_size(bcnodes, card, total_gib, h, w, expected):
    card(total_gib)
    assert pick(bcnodes, 2001, h, w) == expected


def test_the_default_margin(bcnodes, card):
    assert bcnodes["models.seedvr2.dit"].SAFETY_MARGIN == 0.25
    card(31.36)
    # the 5090's measured edges: below each out-of-memory chunk, at or below a chunk that ran
    assert pick(bcnodes, 2001, 180, 320, margin=bcnodes["models.seedvr2.dit"].SAFETY_MARGIN) == 117
    assert pick(bcnodes, 2001, 270, 480, margin=bcnodes["models.seedvr2.dit"].SAFETY_MARGIN) == 49


def test_at_most_the_clip(bcnodes, card):
    card(94.97)
    assert pick(bcnodes, 81, 136, 240) == 81  # 669 fit, the clip has 81
    assert pick(bcnodes, 1, 136, 240) == 1


def test_the_margin_scales_the_part_per_frame(bcnodes, card):
    card(31.36)
    # margin 0: (31.36 - 1.3) / (0.2134 x 2.08896) = 67.43 -> 67 latent frames = 265 frames
    assert pick(bcnodes, 2001, 136, 240, margin=0.0) == 265
    # margin 1: 30.06 / 0.89157 = 33.72 -> 33 = 129 frames
    assert pick(bcnodes, 2001, 136, 240, margin=1.0) == 129


def test_a_batch_counts_as_more_pixels(bcnodes, card):
    card(31.36)
    # two videos at 1.5x: 4.17792 Mpx, 1.11446 GiB a latent frame: 26.97 -> 26 = 101 frames
    assert pick(bcnodes, 2001, 136, 240, batch=2) == 101


def test_a_card_too_small_gets_one_frame_and_a_warning_without_the_lock(bcnodes, card, caplog):
    card(1.0)  # below the fixed part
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
        assert pick(bcnodes, 901, 270, 480, minimum=51) == 61  # 51 -> 53, between safe 49 and raw 61: raw
    assert "min_frames_per_chunk 51 rounded up to 53" in caplog.text


def test_safe_at_or_above_the_minimum_is_todays_pick(bcnodes, card, caplog):
    card(31.36)
    with caplog.at_level(logging.WARNING):
        assert pick(bcnodes, 901, 270, 480, minimum=33) == 49
        assert pick(bcnodes, 901, 270, 480, minimum=49) == 49
    assert caplog.text == ""


@pytest.mark.parametrize("minimum", [53, 57, 61])
def test_between_safe_and_raw_the_longest_without_the_margin_with_a_warning(bcnodes, card, caplog, minimum):
    card(31.36)
    with caplog.at_level(logging.WARNING):
        assert pick(bcnodes, 901, 270, 480, minimum=minimum) == 61
    assert "edge of the card's memory" in caplog.text


def test_above_raw_the_lock_stops_with_what_to_do(bcnodes, card):
    card(31.36)
    with pytest.raises(ValueError) as err:
        pick(bcnodes, 901, 270, 480, minimum=65)  # raw is 61
    text = str(err.value)
    assert "below 65 frames per chunk the output shimmers" in text and "upscale_factor" in text and "max_resolution" in text
    assert "RTX PRO 6000" in text and "shorten the clip to 61 frames" in text and "quality_lock" in text


def test_two_4k_videos_on_a_32_gb_card_stop_under_the_default_minimum(bcnodes, card):
    card(31.36)
    with pytest.raises(ValueError, match="shorten the clip to 29 frames"):
        pick(bcnodes, 901, 270, 480, batch=2, minimum=33)


def test_above_raw_without_the_lock_the_safe_pick_with_a_warning(bcnodes, card, caplog):
    card(31.36)
    with caplog.at_level(logging.WARNING):
        assert pick(bcnodes, 901, 270, 480, batch=2, minimum=33, lock=False) == 21
    assert "shimmer" in caplog.text


@pytest.mark.parametrize("frames, batch", [
    (33, 1),  # 3x: under safe (49)
    (57, 1),  # above safe, under raw (61)
    (29, 2),  # two 3x videos: at raw (29), above safe (21), below the minimum
    (9, 2),
])
def test_a_clip_that_fits_one_chunk_is_one_chunk_whatever_the_minimum(bcnodes, card, frames, batch):
    card(31.36)
    assert pick(bcnodes, frames, 270, 480, batch=batch, minimum=81) == frames


def test_one_chunk_above_the_margin_warns(bcnodes, card, caplog):
    card(31.36)
    with caplog.at_level(logging.WARNING):
        assert pick(bcnodes, 57, 270, 480, minimum=33) == 57
    assert "may run out of memory" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert pick(bcnodes, 49, 270, 480, minimum=33) == 49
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
