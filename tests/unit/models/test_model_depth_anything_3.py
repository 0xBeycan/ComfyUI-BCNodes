"""Depth Anything 3 over ComfyUI core, with core's loader and net replaced by stand-ins (no weights, no downloads)
and core's preprocessing recorded as it runs:

  - weights: a file in models/geometry_estimation is used as is; without it the
    beycanai/Depth-Anything URL is fetched into that folder, one file per v3 model;
  - loader: core's comfy.sd.load_diffusion_model on that file, one load for two calls, and a
    switch to another model drops the first;
  - predictor: the model is loaded onto the GPU once; per frame core's preprocess_image gets the
    frame (1, H, W, 3) with the short side `resolution` (lower_bound_resize), the net gets it in
    its own dtype, the depth is resized bilinearly (align_corners=False) to the size asked for,
    inverted (near = larger) and clipped to its 2nd..98th percentiles (numpy's np.percentile as
    the reference, as the authors' visualize_depth); the sky clip (core's apply_sky_aware_clip)
    runs only for a model with a sky output, at the model's resolution;
  - the percentile equals np.percentile (linear interpolation) on odd sizes, ties and one value;
  - a ComfyUI without core's Depth Anything 3 stops with an error that says what to do, before
    any download or load.
"""

import os
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

PKG = "models.depth_anything_3"
SMALL_URL = "https://huggingface.co/beycanai/Depth-Anything/resolve/main/depth_anything_3_small.safetensors"


@pytest.fixture
def weights(bcnodes):
    return bcnodes[f"{PKG}.weights"]


@pytest.fixture
def loader(bcnodes):
    return bcnodes[f"{PKG}.loader"]


@pytest.fixture
def inference(bcnodes):
    return bcnodes[f"{PKG}.inference"]


@pytest.fixture
def models_dir(loader, monkeypatch, comfy_folders):
    monkeypatch.setattr(loader._Loaded, "name", None, raising=True)
    monkeypatch.setattr(loader._Loaded, "patcher", None, raising=True)
    return comfy_folders / "models" / "geometry_estimation"


SKY_ROWS = 7  # the bottom rows the stand-in net calls sky: more than core's clip needs (10 pixels each way)


def _sky(h, w, dtype):
    sky = torch.zeros((1, h, w), dtype=dtype)
    sky[:, h - SKY_ROWS:] = 1.0
    return sky


class _Net:
    """Stands in for core's DepthAnything3Net: depth grows from the top row (near) to the bottom
    (far), plus a sky output when `sky` is set (its bottom SKY_ROWS rows); records what it is given."""

    def __init__(self, dtype, sky):
        self.dtype, self.sky, self.seen = dtype, sky, []

    def __call__(self, x):
        self.seen.append((tuple(x.shape), x.dtype))
        _, _, h, w = x.shape
        out = {"depth": torch.linspace(1.0, 4.0, h).view(1, h, 1).expand(1, h, w).to(x.dtype)}
        if self.sky:
            out["sky"] = _sky(h, w, x.dtype)
        return out


class _Patcher:
    """Stands in for core's ModelPatcher: `model` is an nn.Module (core's BaseModel) holding the net."""

    def __init__(self, path, net):
        self.path = path
        self.model = torch.nn.Module()
        self.model.diffusion_model = net


@pytest.fixture
def core(monkeypatch):
    """Core's comfy.sd.load_diffusion_model (no weights file) and model_management.load_model_gpu replaced by
    recording stand-ins, core's preprocess_image and apply_sky_aware_clip recorded and run; returns the record."""
    import comfy.model_management
    import comfy.sd
    from comfy.ldm.depth_anything_3 import preprocess

    rec = types.SimpleNamespace(loads=[], gpu=[], pre=[], sky=[], net=_Net(torch.float32, sky=False))

    def load_diffusion_model(path, model_options=None):
        rec.loads.append((os.path.basename(path), os.path.basename(os.path.dirname(path)), model_options))
        return _Patcher(path, rec.net)

    preprocess_image, apply_sky_aware_clip = preprocess.preprocess_image, preprocess.apply_sky_aware_clip

    def recorded_preprocess_image(image, process_res=504, method="upper_bound_resize"):
        rec.pre.append((tuple(image.shape), process_res, method))
        return preprocess_image(image, process_res=process_res, method=method)

    def recorded_apply_sky_aware_clip(depth, sky):
        rec.sky.append((tuple(depth.shape), tuple(sky.shape)))
        return apply_sky_aware_clip(depth, sky)

    monkeypatch.setattr(comfy.sd, "load_diffusion_model", load_diffusion_model)
    monkeypatch.setattr(preprocess, "preprocess_image", recorded_preprocess_image)
    monkeypatch.setattr(preprocess, "apply_sky_aware_clip", recorded_apply_sky_aware_clip)
    monkeypatch.setattr(comfy.model_management, "load_model_gpu", rec.gpu.append)
    return rec


def test_weights_in_geometry_estimation(models_dir, core, loader, bcnodes, monkeypatch):
    models_dir.mkdir(parents=True)
    (models_dir / "depth_anything_3_base.safetensors").write_bytes(b"")
    monkeypatch.setattr(bcnodes["models.common.download"], "fetch_with_progress",
                        lambda *a: pytest.fail("downloaded a file that is there"), raising=True)
    patcher = loader.load("v3-base")
    assert loader.load("v3-base") is patcher
    assert core.loads == [("depth_anything_3_base.safetensors", "geometry_estimation", None)]


def test_weights_download_and_one_slot(models_dir, core, loader, bcnodes, monkeypatch):
    fetched = []
    monkeypatch.setattr(bcnodes["models.common.download"], "fetch_with_progress",
                        lambda url, path, label: fetched.append((url, path, label)) or path, raising=True)
    small = loader.load("v3-small")
    assert fetched == [(SMALL_URL, str(models_dir / "depth_anything_3_small.safetensors"), "depth_anything_3_small.safetensors")]
    metric = loader.load("v3-metric-large")
    assert metric is not small and loader._Loaded.patcher is metric
    assert [f[2] for f in fetched] == ["depth_anything_3_small.safetensors", "depth_anything_3_metric_large.safetensors"]
    assert loader.load("v3-metric-large") is metric and len(core.loads) == 2


def test_weights_table(weights):
    assert weights.FILES == {
        "v3-small": "depth_anything_3_small.safetensors",
        "v3-base": "depth_anything_3_base.safetensors",
        "v3-mono-large": "depth_anything_3_mono_large.safetensors",
        "v3-metric-large": "depth_anything_3_metric_large.safetensors",
    }


@pytest.mark.parametrize("sky", [False, True])
def test_predict(sky, models_dir, core, inference, monkeypatch, bcnodes):
    monkeypatch.setattr(bcnodes["models.common.download"], "fetch_with_progress", lambda url, path, label: path, raising=True)
    core.net = _Net(torch.float16, sky=sky)
    predict = inference.predictor("v3-mono-large" if sky else "v3-small")
    assert len(core.gpu) == 1
    frame = torch.rand((30, 50, 3), generator=torch.Generator().manual_seed(3))
    a = predict(frame, 28, (19, 31))
    b = predict(frame, 28, (19, 31))
    assert len(core.gpu) == 1, "the model is loaded onto the GPU once per run, not per frame"
    assert core.pre == [((1, 30, 50, 3), 28, "lower_bound_resize")] * 2
    assert core.net.seen == [((1, 3, 28, 42), torch.float16)] * 2
    assert core.sky == ([((28, 42), (28, 42))] * 2 if sky else [])
    depth = torch.linspace(1.0, 4.0, 28).view(28, 1).expand(28, 42).half().float()
    if sky:  # core's clip: the sky rows at the 99th percentile of the other depths
        depth = depth.clone()
        depth[28 - SKY_ROWS:] = torch.quantile(depth[:28 - SKY_ROWS].flatten(), 0.99)
    inverse = F.interpolate(depth[None, None], size=(19, 31), mode="bilinear", align_corners=False)[0, 0].reciprocal()
    lo, hi = (float(np.percentile(inverse.numpy(), q)) for q in (2, 98))
    assert a.shape == (19, 31) and a.dtype == torch.float32
    assert torch.allclose(a, inverse.clamp(lo, hi), rtol=0, atol=1e-6) and torch.equal(a, b)
    assert abs(float(a.max()) - hi) < 1e-6 and abs(float(a.min()) - lo) < 1e-6
    assert bool((a[0] >= a[-1]).all()) and bool((a[0] > a[-1]).any()), "near (top) must come back larger"


@pytest.mark.parametrize("values", [
    torch.rand(1001, generator=torch.Generator().manual_seed(5)) ** 4,
    torch.rand(7, generator=torch.Generator().manual_seed(6)),
    torch.tensor([3.0, 1.0, 1.0, 1.0, 2.0, 9.0]),
    torch.tensor([4.0]),
])
@pytest.mark.parametrize("q", [2.0, 98.0, 50.0])
def test_percentile_is_numpys(values, q, inference):
    got = float(inference._percentile(values, q))
    assert abs(got - float(np.percentile(values.double().numpy(), q))) < 1e-6


def test_comfyui_without_depth_anything_3(inference, monkeypatch):
    from comfy.ldm.depth_anything_3 import preprocess

    # a ComfyUI from before core's Depth Anything 3: the import of its preprocessing fails
    monkeypatch.delattr(preprocess, "preprocess_image")
    monkeypatch.setattr(inference, "load", lambda name: pytest.fail("loaded before the core check"), raising=True)
    with pytest.raises(RuntimeError, match="update ComfyUI, or choose v2-small"):
        inference.predictor("v3-small")
