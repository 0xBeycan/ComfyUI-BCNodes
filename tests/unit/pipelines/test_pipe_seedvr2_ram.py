"""SeedVR2 Preprocess (Compact)'s RAM check (pipelines/seedvr2/compact.py check_ram), before any resize or encode:

  - the estimate is the fixed 13 GiB plus the larger clip-sized peak, from the real tensor sizes (worked out by hand
    below for a tiny clip);
  - above the RAM the process can use (memory_sources.ram_source's limit, replaced here by a stand-in) it stops with
    the estimate, the limit and what to do, before the encode; with ram_check off it only warns and runs;
  - above 85 % of the limit it warns and runs; below, one info line; every line says it is an estimate.

The tiny clip: 5 frames of 20x32, float32, upscale 2, no downscale, no cap. Resize's shortest edge is 40, so the
frame is 40x64: padded to 48x64 for the encode, cropped to even (40x64) for the output; 5 frames are 4n+1 already.
  original  5 x 20 x 32 x 3 x 4 bytes                       = 38,400
  padded    5 x 48 x 64 x 3 x 2 (float16)                    = 92,160
  latent    2 latent frames x 16 x 6 x 8 x 4 (float32)       = 6,144
  output    5 x 40 x 64 x 3 x 2 (float16)                    = 76,800
  inside Preprocess: original + padded + latent              = 136,704
  at the end: original + output + 4 latents                  = 139,776  (the larger)
"""

import logging

import pytest
import torch

from test_pipe_seedvr2_memory import VAE
from test_pipe_seedvr2_memory import stubbed_fixture  # noqa: F401  (registers the fixture `stubbed`)

GIB = 2 ** 30
CLIP_BYTES = 139_776
ESTIMATE = 13 * GIB + CLIP_BYTES


def tiny_clip():
    return torch.rand(5, 20, 32, 3, generator=torch.Generator().manual_seed(0))


@pytest.fixture
def ram(stubbed, monkeypatch):
    """ram(limit) -> the list of encode calls, with the process's usable RAM set to `limit` bytes."""
    calls = []
    flow = stubbed["pipelines.seedvr2.compact"]
    real_encode = flow.encode_flow.encode

    def encode(*args):
        calls.append(args)
        return real_encode(*args)

    def set_limit(usable):
        class Source:
            limit = usable

            def describe(self):
                return "stand-in"

        monkeypatch.setattr(stubbed["libs.memory_sources"], "ram_source", Source)
        monkeypatch.setattr(flow.encode_flow, "encode", encode)
        return calls
    return set_limit


def preprocess(stubbed, ram_check=True):
    return stubbed["pipelines.seedvr2.compact"].preprocess(tiny_clip(), VAE(), 2.0, 1.0, 0, False, 512, 16, ram_check)


def test_the_estimate_from_the_real_sizes(stubbed):
    estimate, per_frame = stubbed["pipelines.seedvr2.compact"].ram_estimate(tiny_clip(), 2.0, 1.0, 0)
    assert estimate == ESTIMATE and per_frame == CLIP_BYTES / 5


@pytest.mark.parametrize("up, clip_bytes", [
    # 901 frames (4n+1, no padding, 226 latent frames) of 1280x720 float32 (11,059,200 each); at 1.5x a 1920x1080
    # float16 output frame (12,441,600) and 4 latents of the 1920x1088 clip (16 x 136 x 240 x 4 = 2,088,960 a latent
    # frame): 901 x 23,500,800 + 4 x 226 x 2,088,960, about 25.6 MB a frame
    (1.5, 901 * 23_500_800 + 4 * 226 * 2_088_960),
    # at 2x 2560x1440 (22,118,400) and 16 x 180 x 320 x 4 = 3,686,400 a latent frame: about 36.9 MB a frame
    (2.0, 901 * 33_177_600 + 4 * 226 * 3_686_400),
])
def test_the_guide_figures_for_720p(stubbed, up, clip_bytes):
    image = torch.zeros(()).expand(901, 720, 1280, 3)  # a zero-stride view: only the shape and dtype are read
    estimate, per_frame = stubbed["pipelines.seedvr2.compact"].ram_estimate(image, up, 1.0, 4096)
    assert estimate == 13 * GIB + clip_bytes and per_frame == clip_bytes / 901


def test_a_float16_clip_counts_its_own_bytes(stubbed):
    estimate, _ = stubbed["pipelines.seedvr2.compact"].ram_estimate(tiny_clip().half(), 2.0, 1.0, 0)
    assert estimate == ESTIMATE - 38_400 // 2


def test_above_the_limit_stops_before_the_encode(stubbed, ram):
    calls = ram(ESTIMATE - 1)
    with pytest.raises(ValueError) as err:
        preprocess(stubbed)
    text = str(err.value)
    assert "RAM estimate 13.0 GiB" in text and "13.0 GiB usable" in text
    assert "split the clip into parts or use a machine with more RAM" in text and "ram_check" in text
    assert calls == []


def test_above_the_limit_with_ram_check_off_warns_and_runs(stubbed, ram, caplog):
    calls = ram(ESTIMATE - 1)
    with caplog.at_level(logging.WARNING):
        latent, _ = preprocess(stubbed, ram_check=False)
    assert "RAM estimate" in caplog.text and "ram_check off" in caplog.text
    assert len(calls) == 1 and latent["samples"].shape[2] == 2


def test_above_85_percent_warns_and_runs(stubbed, ram, caplog):
    calls = ram(int(ESTIMATE / 0.9))
    with caplog.at_level(logging.WARNING):
        preprocess(stubbed)
    assert "RAM estimate" in caplog.text and "above 85% of it" in caplog.text and len(calls) == 1


def test_below_85_percent_logs_the_estimate_only(stubbed, ram, caplog):
    calls = ram(int(ESTIMATE / 0.8))
    with caplog.at_level(logging.INFO):
        preprocess(stubbed)
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings == [] and "RAM estimate" in caplog.text and len(calls) == 1

