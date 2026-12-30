"""models/kandinsky_imagesr: the official numbers and tiling, the files, the VAE slot (core's VAE a stand-in, no
weights; the transformer on core's layers is checked in
tests/unit/models/test_model_kandinsky_imagesr_runtime.py).

  - tiling: tile_positions, pad_to_min_tile and boundary_aware_window against values written out from the official
    formulas (kandinskylab/kandinsky-image-sr, src/kandinsky_image_sr/tiling.py); the blend weights as two axis sums
    equal the official weight map (every tile's window added into a map of the padded output, then cropped); plan's
    tiles at each scale, row by row; where neighbouring tiles overlap, every window is the official
    boundary_aware_window (halves held at 1 at the image's edges only); at overlap 0, where the official map has
    zeros between tiles (black seams), a side without overlap is flat, every pixel keeps a positive weight and a
    constant image comes back, exactly where the tiles abut;
  - config: creativity -> timestep per scale as the official CREATIVITY_TIMESTEPS give it, x1 included (the legacy
    x1 table is for an old bundle whose x1 default is 0.025; this release's is 0.05); every one a baked timestep, at
    its row; a timestep that is not baked refused; the transformer config from the file's header, else the official
    one; a header of another model refused naming the file;
  - weights: the defaults offered with no file on disk and downloaded from beycanai/image-models into
    diffusion_models and vae; another file looked up in its folder;
  - loader: core's VAE kept for its path; one that is not 16 channels at 8x refused naming the file.
"""

import json
import math

import pytest
import torch

BAKED = (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207,
         0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38)


@pytest.fixture
def tiling(bcnodes):
    return bcnodes["models.kandinsky_imagesr.tiling"]


@pytest.fixture
def config(bcnodes):
    return bcnodes["models.kandinsky_imagesr.config"]


def hann(n):
    """0.5 - 0.5 cos(2 pi k / n), k = 0 .. n - 1: the official window before its edges are held at 1."""
    return torch.tensor([0.5 - 0.5 * math.cos(2 * math.pi * k / n) for k in range(n)])


def official_map(tiling, height, width, factor, overlap, tile):
    """pipeline.py's weight map: the window of every tile added at its place in a map of the padded output, cropped to
    height x width x factor."""
    lq = tile // factor
    stride = max(1, int(lq * (1.0 - overlap)))
    tops = tiling.tile_positions(max(height, lq), lq, stride)
    lefts = tiling.tile_positions(max(width, lq), lq, stride)
    weights = torch.zeros(max(height, lq) * factor, max(width, lq) * factor)
    for r, top in enumerate(tops):
        for c, left in enumerate(lefts):
            window = tiling.boundary_aware_window(tile, tile, top=r == 0, bottom=r == len(tops) - 1, left=c == 0,
                                                  right=c == len(lefts) - 1, device="cpu")
            weights[top * factor:top * factor + tile, left * factor:left * factor + tile] += window
    return weights[:height * factor, :width * factor]


@pytest.mark.parametrize("length, tile, stride, positions", [
    (1000, 256, 192, [0, 192, 384, 576, 744]),  # range(0, 744, 192), then flush with the end
    (640, 256, 192, [0, 192, 384]),
    (448, 256, 192, [0, 192]),
    (512, 256, 256, [0, 256]),  # overlap 0, an exact fit
    (256, 256, 192, [0]),
    (100, 256, 192, [0]),
])
def test_tile_positions(tiling, length, tile, stride, positions):
    assert tiling.tile_positions(length, tile, stride) == positions


def test_pad_to_min_tile_repeats_the_edges(tiling):
    image = torch.arange(18, dtype=torch.float32).view(1, 3, 2, 3)
    padded, height, width = tiling.pad_to_min_tile(image, 4)
    assert (height, width) == (2, 3) and padded.shape == (1, 3, 4, 4)
    assert torch.equal(padded[:, :, :2, :3], image)
    assert torch.equal(padded[:, :, 2:, :3], image[:, :, 1:2].expand(1, 3, 2, 3))  # the last row repeated
    assert torch.equal(padded[:, :, :, 3], padded[:, :, :, 2])  # the last column repeated
    big = torch.rand(1, 3, 5, 4)
    assert tiling.pad_to_min_tile(big, 4) == (big, 5, 4)


def test_boundary_aware_window(tiling):
    w = hann(8)
    assert torch.allclose(w, torch.tensor([0, 0.1464466, 0.5, 0.8535534, 1, 0.8535534, 0.5, 0.1464466]), atol=1e-6)
    window = lambda **flags: tiling.boundary_aware_window(8, 8, device="cpu", **{
        "top": False, "bottom": False, "left": False, "right": False, **flags})
    assert torch.allclose(window(), w[:, None] * w[None, :], atol=1e-7)
    held = w.clone()
    held[:4] = 1.0
    assert torch.allclose(window(top=True), held[:, None] * w[None, :], atol=1e-7)
    assert torch.allclose(window(left=True), w[:, None] * held[None, :], atol=1e-7)
    held = w.clone()
    held[4:] = 1.0
    assert torch.allclose(window(bottom=True, right=True), held[:, None] * held[None, :], atol=1e-7)
    assert torch.equal(window(top=True, bottom=True, left=True, right=True), torch.ones(8, 8))  # one tile


@pytest.mark.parametrize("height, width, factor, overlap", [
    (40, 56, 1, 0.25), (10, 13, 4, 0.25), (19, 11, 2, 0.5), (3, 5, 4, 0.25), (16, 16, 1, 0.0), (37, 20, 2, 0.1),
    (40, 40, 1, 0.01), (45, 30, 1, 0.95)])
def test_axis_weights_are_the_official_map(tiling, height, width, factor, overlap):
    tiles = tiling.plan(height, width, factor, overlap, 16)
    weights = official_map(tiling, height, width, factor, overlap, 16)
    assert tiles.rows.shape == (height * factor,) and tiles.cols.shape == (width * factor,)
    assert torch.allclose(tiles.rows[:, None] * tiles.cols[None, :], weights, atol=1e-6)


@pytest.mark.parametrize("height, width, factor, overlap", [
    (40, 56, 1, 0.25), (10, 13, 4, 0.25), (19, 11, 2, 0.5), (37, 20, 2, 0.1), (40, 40, 1, 0.01), (45, 30, 1, 0.95)])
def test_where_neighbours_overlap_the_windows_are_the_official_ones(tiling, height, width, factor, overlap):
    tiles = tiling.plan(height, width, factor, overlap, 16)
    rows, cols = len(tiles.tops), len(tiles.lefts)
    for r, c in tiles.cells:
        official = tiling.boundary_aware_window(16, 16, top=r == 0, bottom=r == rows - 1, left=c == 0,
                                                right=c == cols - 1, device="cpu")
        assert torch.equal(tiles.window(r, c), official), (r, c)


def test_plan_places_the_tiles_as_the_official_pipeline(tiling):
    tiles = tiling.plan(10, 13, 4, 0.25, 16)  # LQ tiles of 4 px, int(4 x 0.75) = 3 apart
    assert (tiles.factor, tiles.tile, tiles.lq_tile) == (4, 16, 4)
    assert tiles.tops == [0, 3, 6] and tiles.lefts == [0, 3, 6, 9]
    assert tiles.row_sides == [(True, False), (False, False), (False, True)]  # flat at the image's edges only
    assert tiles.col_sides == [(True, False), (False, False), (False, False), (False, True)]
    assert tiles.cells == [(r, c) for r in range(3) for c in range(4)]
    assert torch.equal(tiles.window(0, 3), tiling.boundary_aware_window(16, 16, top=True, bottom=False, left=False,
                                                                        right=True, device="cpu"))
    small = tiling.plan(3, 5, 4, 0.25, 16)  # padded to one LQ tile
    assert small.tops == [0] and small.lefts == [0, 1]


def blended_constant(tiles, value, height, width):
    """A constant image through the blend: every tile's window x value added into the map of the padded output,
    cropped, divided by the plan's axis-sum weights."""
    factor, tile = tiles.factor, tiles.tile
    total = torch.zeros((max(tiles.tops) + tiles.lq_tile) * factor, (max(tiles.lefts) + tiles.lq_tile) * factor)
    for r, c in tiles.cells:
        top, left = tiles.tops[r] * factor, tiles.lefts[c] * factor
        total[top:top + tile, left:left + tile] += tiles.window(r, c) * value
    return total[:height * factor, :width * factor] / (tiles.rows[:, None] * tiles.cols[None, :])


@pytest.mark.parametrize("height, width, factor, sides", [
    (32, 48, 1, ([(True, True)] * 2, [(True, True)] * 3)),  # the tiles abut everywhere
    (40, 40, 1, ([(True, True), (True, False), (False, True)],) * 2),  # the last tile, flush with the edge, overlaps
    (30, 9, 4, ([(True, True)] * 6 + [(True, False), (False, True)], [(True, True), (True, False), (False, True)])),
    (20, 33, 2, ([(True, True), (True, False), (False, True)], [(True, True)] * 3 + [(True, False), (False, True)])),
])
def test_at_overlap_0_a_side_without_overlap_is_flat(tiling, height, width, factor, sides):
    tiles = tiling.plan(height, width, factor, 0.0, 16)
    assert (tiles.row_sides, tiles.col_sides) == sides
    assert float(official_map(tiling, height, width, factor, 0.0, 16).min()) == 0.0  # the official seams
    assert float(tiles.rows.min()) > 0 and float(tiles.cols.min()) > 0
    for r, c in tiles.cells:
        (top, bottom), (left, right) = sides[0][r], sides[1][c]
        assert torch.equal(tiles.window(r, c), tiling.boundary_aware_window(16, 16, top=top, bottom=bottom, left=left,
                                                                            right=right, device="cpu"))
    constant = blended_constant(tiles, 0.5, height, width)
    if all(side == (True, True) for side in sides[0] + sides[1]):
        assert torch.equal(constant, torch.full_like(constant, 0.5))  # one flat tile on every pixel
    else:  # where the last tile overlaps, up to float32 rounding
        assert torch.allclose(constant, torch.full_like(constant, 0.5), rtol=0, atol=1e-6)


def test_one_tile_is_flat(tiling):
    for tiles in (tiling.plan(16, 12, 1, 0.0, 16), tiling.plan(3, 4, 4, 0.25, 16)):
        assert tiles.cells == [(0, 0)] and torch.equal(tiles.window(0, 0), torch.ones(16, 16))


@pytest.mark.parametrize("factor, creativity, t", [
    (4, 0, 0.17), (4, 4, 0.244), (4, 8, 0.38), (2, 0, 0.07), (2, 4, 0.15), (2, 8, 0.30),
    (1, 0, 0.005), (1, 4, 0.05), (1, 6, 0.086), (1, 8, 0.118)])
def test_creativity_timesteps(config, factor, creativity, t):
    assert config.timestep(factor, creativity) == t


def test_creativity_out_of_range_or_another_scale_is_refused(config):
    for creativity in (-1, 9, 4.0):
        with pytest.raises(ValueError, match="creativity must be an integer from 0 to 8"):
            config.timestep(4, creativity)
    with pytest.raises(ValueError, match="scale x3 has no creativity presets"):
        config.timestep(3, 4)


def test_every_creativity_is_a_baked_timestep(config):
    assert tuple(config.OFFICIAL_CONFIG["baked_timesteps"]) == BAKED
    assert config.timestep_index(BAKED, 0.244) == 19 and config.timestep_index(BAKED, 0.005) == 0
    for factor in (1, 2, 4):
        for creativity in range(9):
            t = config.timestep(factor, creativity)
            assert BAKED[config.timestep_index(BAKED, t)] == t
    with pytest.raises(ValueError, match=r"timestep 0.11 is not baked in this transformer"):
        config.timestep_index(BAKED, 0.11)


def test_transformer_config_from_the_header_else_the_official(config):
    official = config.transformer_config(None, "k.safetensors")
    assert official == config.OFFICIAL_CONFIG and official is not config.OFFICIAL_CONFIG
    assert config.transformer_config({"format": "pt"}, "k.safetensors") == config.OFFICIAL_CONFIG
    tiny = {**config.OFFICIAL_CONFIG, "model_dim": 64, "num_visual_blocks": 2}
    assert config.transformer_config({config.CONFIG_KEY: json.dumps(tiny)}, "k.safetensors") == tiny
    for header, match in (({**tiny, "baked_visual_modulation": False}, "k.safetensors is not the baked Kandinsky"),
                          ({**tiny, "visual_cond": True}, "k.safetensors is not the baked Kandinsky"),
                          ({k: v for k, v in tiny.items() if k != "ff_dim"}, "header lacks ff_dim")):
        with pytest.raises(ValueError, match=match):
            config.transformer_config({config.CONFIG_KEY: json.dumps(header)}, "k.safetensors")
    with pytest.raises(ValueError, match="header is not JSON"):
        config.transformer_config({config.CONFIG_KEY: "{"}, "k.safetensors")


def test_default_files_are_offered_and_downloaded(bcnodes, monkeypatch, comfy_folders):
    import folder_paths as fp

    weights = bcnodes["models.kandinsky_imagesr.weights"]
    download = bcnodes["models.common.download"]
    assert weights.choices("diffusion_models", weights.DEFAULT_MODEL) == [weights.DEFAULT_MODEL]
    monkeypatch.setattr(fp, "get_filename_list", lambda key: ["a.safetensors", weights.DEFAULT_VAE])
    assert weights.choices("diffusion_models", weights.DEFAULT_MODEL) == [weights.DEFAULT_MODEL, "a.safetensors",
                                                                         weights.DEFAULT_VAE]
    assert weights.choices("vae", weights.DEFAULT_VAE) == ["a.safetensors", weights.DEFAULT_VAE]
    fetched = []
    monkeypatch.setattr(download, "model_file", lambda key, name, url: fetched.append((key, name, url)) or "/got")
    assert weights.path("diffusion_models", weights.DEFAULT_MODEL) == "/got"
    assert weights.path("vae", weights.DEFAULT_VAE) == "/got"
    repo = "https://huggingface.co/beycanai/image-models/resolve/main"
    assert fetched == [
        ("diffusion_models", "kandinsky_imagesr_2.0_int8_convrot.safetensors",
         f"{repo}/diffusion_models/kandinsky_imagesr_2.0_int8_convrot.safetensors"),
        ("vae", "kandinsky_imagesr_2.0_vae.safetensors", f"{repo}/vae/kandinsky_imagesr_2.0_vae.safetensors")]
    monkeypatch.setattr(fp, "get_full_path_or_raise", lambda key, name: f"/{key}/{name}")
    assert weights.path("diffusion_models", "kandinsky_bf16.safetensors") == "/diffusion_models/kandinsky_bf16.safetensors"
    assert len(fetched) == 2


def test_only_safetensors_files_are_offered_or_read(bcnodes, monkeypatch):
    import folder_paths as fp

    weights = bcnodes["models.kandinsky_imagesr.weights"]
    monkeypatch.setattr(fp, "get_filename_list", lambda key: ["k.ckpt", "k_bf16.safetensors", "ae.pth", "ae.sft"])
    assert weights.choices("diffusion_models", weights.DEFAULT_MODEL) == [weights.DEFAULT_MODEL, "k_bf16.safetensors",
                                                                         "ae.sft"]
    monkeypatch.setattr(fp, "get_full_path_or_raise", lambda key, name: pytest.fail("a pickle was looked up"))
    with pytest.raises(ValueError, match=r"Kandinsky ImageSR 2\.0: ae\.pth is not a safetensors file"):
        weights.path("vae", "ae.pth")


class _CoreVAE:
    """Core's comfy.sd.VAE as the loader reads it."""
    made = []

    def __init__(self, sd=None, metadata=None, latent_channels=16, downscale_ratio=8, latent_dim=2):
        self.sd, self.latent_channels, self.downscale_ratio, self.latent_dim = sd, latent_channels, downscale_ratio, latent_dim
        self.first_stage_model = torch.nn.Linear(2, 2, bias=False)
        _CoreVAE.made.append(self)

    def throw_exception_if_invalid(self):
        pass


@pytest.fixture
def core_vae(monkeypatch):
    """Core's comfy.sd with the stand-in VAE, comfy.utils.load_torch_file reading no file; returns comfy.sd."""
    import comfy.sd
    import comfy.utils

    monkeypatch.setattr(comfy.sd, "VAE", _CoreVAE)
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda path, safe_load=False, return_metadata=False: ({"path": path}, None))
    _CoreVAE.made = []
    return comfy.sd


def test_vae_kept_for_its_path(bcnodes, core_vae, center_held):
    loader = bcnodes["models.kandinsky_imagesr.loader"]
    vae = loader.vae("/vae/flux.safetensors")
    assert vae.sd == {"path": "/vae/flux.safetensors"} and loader.vae("/vae/flux.safetensors") is vae
    assert len(_CoreVAE.made) == 1
    other = loader.vae("/vae/other.safetensors")
    assert other is not vae and other.sd == {"path": "/vae/other.safetensors"}
    assert center_held() == {(loader.VAE_KIND, "/vae/other.safetensors"): other}  # another file drops the one held


@pytest.mark.parametrize("fields", [dict(latent_channels=4), dict(downscale_ratio=16), dict(latent_dim=3)])
def test_a_vae_of_another_model_is_refused_naming_it(bcnodes, core_vae, monkeypatch, fields, center_held):
    loader = bcnodes["models.kandinsky_imagesr.loader"]
    monkeypatch.setattr(core_vae, "VAE", lambda sd=None, metadata=None: _CoreVAE(sd, metadata, **fields))
    with pytest.raises(ValueError, match=r"sdxl_vae.safetensors is not the FLUX.1 VAE Kandinsky ImageSR 2.0 runs with "
                                         r"\(16 latent channels, 8x\): pick its file"):
        loader.vae("/vae/sdxl_vae.safetensors")
    assert center_held() == {}
