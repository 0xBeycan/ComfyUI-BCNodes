"""The VRAM the SeedVR2 VAE flows ask make_room_for_vae for, on a stand-in VAE (the flow stops there), a
1088x1920 portrait frame (latent 136 x 240): core's working set for the largest tile, from ComfyUI 0.47.0's figures
(comfy/ldm/seedvr/constants.py), encode 576 MiB + 2,550 bytes per tile pixel, decode 384 MiB + 3,150. Where the
causal caches go and how long the slices are is core's plan, made after the room (test_pipe_seedvr2_core_vae.py):

  - auto (tile_size 0) covers the whole frame on a 32 GB card, and on a 16 GB one;
  - an fp32 VAE's figures carry core's eager factor (x3 x 2 encode, x5 x 2 decode);
  - a typed tile is used as it is, on any card; the frame count does not enter.
"""

import pytest
import torch

GIB = 2 ** 30
FRAME = 1088 * 1920
TILE_1024 = 1024 * 1024


class _Stop(Exception):
    pass


class VideoAutoencoderKLWrapper:
    """Only its type name matters here: the flows check it first."""


class _VAE:
    first_stage_model = VideoAutoencoderKLWrapper()
    device = torch.device("cpu")
    vae_dtype = torch.float16


class _VAE32(_VAE):
    vae_dtype = torch.float32


@pytest.fixture
def asked(bcnodes, monkeypatch):
    seen = []

    def make_room(vae, needed):
        seen.append(needed)
        raise _Stop

    for name in ("pipelines.seedvr2.decode", "pipelines.seedvr2.encode"):
        monkeypatch.setattr(bcnodes[name], "make_room_for_vae", make_room)
    return seen


@pytest.fixture
def card(monkeypatch):
    import comfy.model_management as mm

    def set_total(gib):
        monkeypatch.setattr(mm, "get_total_memory", lambda dev=None, torch_total_too=False: int(gib * GIB))
    return set_total


def _decode(bcnodes, tile, frames=1, vae=_VAE):
    with pytest.raises(_Stop):
        bcnodes["pipelines.seedvr2.decode"].decode({"samples": torch.zeros(1, 16, frames, 240, 136)}, vae(), tile, 256)


def _encode(bcnodes, tile, frames=1, vae=_VAE):
    with pytest.raises(_Stop):
        bcnodes["pipelines.seedvr2.encode"].encode(torch.zeros(frames, 1920, 1088, 3, dtype=torch.float16), vae(), tile, 256)


WHOLE_FRAME = [576 * 2 ** 20 + 2550 * FRAME, 384 * 2 ** 20 + 3150 * FRAME]  # 5.5 and 6.5 GiB


@pytest.mark.parametrize("total_gib", [31.36, 16])
def test_auto_tile_is_the_whole_frame_on_a_32_and_a_16_gb_card(bcnodes, asked, card, total_gib):
    card(total_gib)
    _encode(bcnodes, 0)
    _decode(bcnodes, 0)
    assert asked == WHOLE_FRAME


def test_an_fp32_vae_takes_core_eager_factor(bcnodes, asked, card):
    card(94.97)
    _encode(bcnodes, 0, vae=_VAE32)
    _decode(bcnodes, 0, vae=_VAE32)
    assert asked == [int(576 * 2 ** 20 * 6) + 2550 * 6 * FRAME, int(384 * 2 ** 20 * 10) + 3150 * 10 * FRAME]


@pytest.mark.parametrize("total_gib", [31.36, 8.0])
def test_a_set_tile_is_used_as_it_is(bcnodes, asked, card, total_gib):
    card(total_gib)
    _encode(bcnodes, 1024)
    _decode(bcnodes, 1024)
    assert asked == [576 * 2 ** 20 + 2550 * TILE_1024, 384 * 2 ** 20 + 3150 * TILE_1024]


def test_the_frame_count_does_not_enter(bcnodes, asked):
    _decode(bcnodes, 0, frames=1)
    _decode(bcnodes, 0, frames=21)
    _encode(bcnodes, 0, frames=1)
    _encode(bcnodes, 0, frames=21)
    assert asked[0] == asked[1] and asked[2] == asked[3]
