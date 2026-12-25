"""SeedVR2 Preprocess (Compact)'s RAM check (pipelines/seedvr2/compact.py check_ram), before any resize or encode:

  - the estimate is the fixed 13.3 GiB, the decode's causal caches when the decode's own planner puts them in host
    RAM, and the larger clip-sized peak from the real tensor sizes (worked out by hand below for a tiny clip);
  - on an RTX 5090 (its 31.36 GiB set by replacing get_total_memory, CUDA and ComfyUI's memory compiler reported on)
    720p -> 1.5x keeps the caches on the GPU and 720p -> 2x puts them in RAM, as the measured runs logged, and both
    estimates lie at or above the measured lines (13.3 GiB + 23.6 MiB per frame, 30.6 GiB + 32.0 MiB per frame), 1.5x
    within 0.5 MiB a frame of its line and 2x within 2.5 (three clip latents at the end, compact.LATENT_COPIES);
  - above the RAM the process can use (memory_sources.ram_source's limit, replaced here by a stand-in) it stops with
    the estimate, the limit and what to do, before the encode; with ram_check off it only warns and runs;
  - above 85 % of the limit it warns and runs; below, one info line; every line says it is an estimate.

The tiny clip: 5 frames of 20x32, float32, upscale 2, no downscale, no cap. Resize's shortest edge is 40, so the
frame is 40x64: padded to 48x64 for the encode, cropped to even (40x64) for the output; 5 frames are 4n+1 already.
  original  5 x 20 x 32 x 3 x 4 bytes                       = 38,400
  padded    5 x 48 x 64 x 3 x 2 (float16)                    = 92,160
  latent    2 latent frames x 16 x 6 x 8 x 4 (float32)       = 6,144
  output    5 x 40 x 64 x 3 x 2 (float16)                    = 76,800
  inside Preprocess: original + padded + latent              = 136,704  (the larger)
  at the end: original + output + 3 latents                  = 133,632
On the CPU the decode's caches are in RAM: one 48x64 tile, 17.3 GiB x 3,072 / (1440 x 2560) (the measured figure).
"""

import logging

import pytest
import torch

from test_pipe_seedvr2_memory import VAE
from test_pipe_seedvr2_memory import stubbed_fixture  # noqa: F401  (registers the fixture `stubbed`)

GIB = 2 ** 30
MIB = 2 ** 20
CLIP_BYTES = 136_704
CACHES = int(17.3 * GIB / (1440 * 2560) * (48 * 64))
ESTIMATE = int(13.3 * GIB) + CACHES + CLIP_BYTES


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


def estimate(stubbed, image, up, tile=512):
    return stubbed["pipelines.seedvr2.compact"].ram_estimate(image, VAE(), up, 1.0, 4096 if image.shape[1] > 100 else 0, tile, 16)


def test_the_estimate_from_the_real_sizes(stubbed):
    got = estimate(stubbed, tiny_clip(), 2.0)
    assert got == (ESTIMATE, CLIP_BYTES / 5, CACHES)


def test_a_float16_clip_counts_its_own_bytes(stubbed):
    assert estimate(stubbed, tiny_clip().half(), 2.0).total == ESTIMATE - 38_400 // 2


@pytest.mark.parametrize("up, clip_bytes", [
    # 901 frames (4n+1, no padding, 226 latent frames) of 1280x720 float32 (11,059,200 each); at 1.5x a 1920x1080
    # float16 output frame (12,441,600) and 3 latents of the 1920x1088 clip (16 x 136 x 240 x 4 = 2,088,960 a latent
    # frame): 901 x 23,500,800 + 3 x 226 x 2,088,960, about 25.1 MB (23.9 MiB) a frame
    (1.5, 901 * 23_500_800 + 3 * 226 * 2_088_960),
    # at 2x 2560x1440 (22,118,400) and 16 x 180 x 320 x 4 = 3,686,400 a latent frame: about 36.0 MB (34.3 MiB) a frame
    (2.0, 901 * 33_177_600 + 3 * 226 * 3_686_400),
])
def test_the_per_frame_part_for_720p(stubbed, up, clip_bytes):
    image = torch.zeros(()).expand(901, 720, 1280, 3)  # a zero-stride view: only the shape and dtype are read
    assert estimate(stubbed, image, up, tile=0).per_frame == clip_bytes / 901


@pytest.fixture
def rtx_5090(stubbed, monkeypatch):
    """The card of the measured runs: 31.36 GiB, CUDA, ComfyUI's memory compiler on (the VAE stand-in is float16)."""
    import comfy.model_management as mm
    import comfy.model_prefetch

    monkeypatch.setattr(mm, "get_total_memory", lambda dev=None, torch_total_too=False: int(31.36 * GIB))
    monkeypatch.setattr(mm, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(comfy.model_prefetch, "malloc_graph_enabled", lambda device: True)
    return stubbed


@pytest.mark.parametrize("frames", [97, 193])
def test_720p_on_a_5090_at_or_above_the_measured_lines(rtx_5090, frames):
    image = torch.zeros(()).expand(frames, 720, 1280, 3)
    at_15, at_2 = estimate(rtx_5090, image, 1.5, tile=0), estimate(rtx_5090, image, 2.0, tile=0)
    # 1.5x: the decode's caches compiled on the GPU, as the run logged; 2x: in host memory, the whole 1440x2560 tile
    assert at_15.host_caches == 0 and at_2.host_caches == int(17.3 * GIB)
    assert at_15.total >= 13.3 * GIB + 23.6 * MIB * frames
    assert at_2.total >= 30.6 * GIB + 32.0 * MIB * frames
    # and not far above: within the per-frame part's excess (about 23.9 against 23.6 MiB, 34.3 against 32.0 MiB a frame)
    assert at_15.total - (13.3 * GIB + 23.6 * MIB * frames) < 0.5 * MIB * frames
    assert at_2.total - (30.6 * GIB + 32.0 * MIB * frames) < 2.5 * MIB * frames


def test_above_the_limit_stops_before_the_encode(stubbed, ram):
    calls = ram(ESTIMATE - 1)
    with pytest.raises(ValueError) as err:
        preprocess(stubbed)
    text = str(err.value)
    assert f"RAM estimate {ESTIMATE / GIB:.1f} GiB" in text and "GiB usable" in text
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

