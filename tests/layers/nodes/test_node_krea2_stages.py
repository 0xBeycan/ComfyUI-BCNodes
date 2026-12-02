"""Krea Dual Resolution Selector, Krea Two-Stage Sampler, Krea Three-Stage Sampler (nodes/krea2_stages.py), node side:
the original's input names, order and defaults (Auryg/Krea-2-Two-Stage-Sampler), the three-stage node's
stage3_handoff_percent right after handoff_percent, the category; the selector's two sizes and seed; the samplers hand
their stages and settings to pipelines/krea2_stages.py (the optional stage 2 conditionings as None when not linked);
the pack's optional vae after them and the image outputs after latent: with a vae, Images with the wanted ones (every
one without a stamp, the stamped ones with it); without, no Images, and an image output the prompt links stops the
node.
"""

import sys
import types

import pytest


@pytest.fixture
def mod(bcnodes, comfy_stubs, monkeypatch):
    module = types.ModuleType("comfy.samplers")
    module.KSampler = types.SimpleNamespace(SAMPLERS=["euler", "dpmpp_sde"], SCHEDULERS=["simple", "beta"])
    monkeypatch.setitem(sys.modules, "comfy.samplers", module)
    monkeypatch.setattr(sys.modules["comfy"], "samplers", module, raising=False)
    return bcnodes["krea2_stages"]


TWO = ["stage1_model", "stage2_model", "positive", "negative", "latent_image", "seed", "handoff_percent", "stage1_steps",
       "stage1_cfg", "stage1_sampler_name", "stage1_scheduler", "stage2_steps", "stage2_cfg", "stage2_sampler_name",
       "stage2_scheduler", "final_width", "final_height", "upscale_method"]


def test_selector(mod):
    req = mod.KreaDualResolutionSelector.INPUT_TYPES()["required"]
    assert list(req) == ["aspect_ratio", "base_megapixels", "final_megapixels", "multiple", "random_seed"]
    assert req["aspect_ratio"][0][:5] == ["Random", "Random Vertical", "Random Horizontal", "Random Constrained", "1:1"]
    assert req["aspect_ratio"][1]["default"] == "1:1" and len(req["aspect_ratio"][0]) == 15
    assert [req[k][1]["default"] for k in ("base_megapixels", "final_megapixels", "multiple", "random_seed")] == [1.0, 2.0, 16, 0]
    cls = mod.KreaDualResolutionSelector
    assert cls.RETURN_NAMES == ("base_width", "base_height", "final_width", "final_height", "seed")
    assert cls().execute("16:9", 1.0, 2.0, 16, 5) == (1360, 768, 1936, 1088, 5)


def test_two_stage_inputs(mod):
    types_ = mod.KreaTwoStageSampler.INPUT_TYPES()
    req = types_["required"]
    assert list(req) == TWO and list(types_["optional"]) == ["stage2_positive_optional", "stage2_negative_optional", "vae"]
    assert types_["optional"]["vae"][0] == "VAE" and types_["hidden"] == {"prompt_graph": "PROMPT", "unique_id": "UNIQUE_ID"}
    defaults = {k: v[1]["default"] for k, v in req.items() if len(v) > 1 and "default" in v[1]}
    assert defaults == {"seed": 0, "handoff_percent": 16.67, "stage1_steps": 52, "stage1_cfg": 4.0, "stage2_steps": 12,
                        "stage2_cfg": 1.0, "final_width": 0, "final_height": 0, "upscale_method": "bislerp"}
    assert req["stage1_sampler_name"][0] == ["euler", "dpmpp_sde"] and req["stage2_scheduler"][0] == ["simple", "beta"]
    assert req["upscale_method"][0] == ["nearest-exact", "bilinear", "area", "bicubic", "bislerp", "sesquilsr_wan21"]
    assert (req["stage1_steps"][1]["min"], req["final_width"][1]["max"], req["final_width"][1]["step"]) == (2, 16384, 8)
    for cls in (mod.KreaTwoStageSampler, mod.KreaThreeStageSampler):
        assert (cls.RETURN_TYPES, cls.CATEGORY) == (("LATENT", "IMAGE", "IMAGE"), "BCNodes/krea2")
        assert cls.RETURN_NAMES == ("latent", "stage1_image", "final_image")
        assert cls.HEAVY_OUTPUTS == ("stage1_image", "final_image")


def test_three_stage_inputs(mod):
    types_ = mod.KreaThreeStageSampler.INPUT_TYPES()
    req = types_["required"]
    assert list(types_["optional"]) == ["stage2_positive_optional", "stage2_negative_optional", "vae"]
    assert list(req) == TWO[:7] + ["stage3_handoff_percent"] + TWO[7:]
    spec = req["stage3_handoff_percent"][1]
    assert [spec[k] for k in ("default", "min", "max", "step")] == [83.33, 0.0, 100.0, 0.01]


def test_the_samplers_hand_on(mod, bcnodes, monkeypatch):
    flow = bcnodes["pipelines.krea2_stages"]
    seen = []
    monkeypatch.setattr(flow, "two_stage", lambda *a: seen.append(("two", a)) or ("lat2", None, None))
    monkeypatch.setattr(flow, "three_stage", lambda *a: seen.append(("three", a)) or ("lat3", None, None))
    args = ("m1", "m2", "pos", "neg", "lat", 3, 20.0)
    rest = (52, 4.0, "euler", "simple", 12, 1.0, "dpmpp_sde", "beta", 0, 1536, "area")
    assert mod.KreaTwoStageSampler().sample(*args, *rest) == ("lat2", None, None)
    assert mod.KreaThreeStageSampler().sample(*args, 80.0, *rest, stage2_positive_optional="p2") == ("lat3", None, None)
    (_, two), (_, three) = seen
    assert two[0] == flow.Stage("m1", 52, 4.0, "euler", "simple") and two[1] == flow.Stage("m2", 12, 1.0, "dpmpp_sde", "beta")
    assert two[2:] == ("pos", "neg", "lat", 3, 20.0, 0, 1536, "area", None, None, None)
    assert three[2:] == ("pos", "neg", "lat", 3, 20.0, 80.0, 0, 1536, "area", "p2", None, None)


def prompt(stamp, linked_slots):
    """A prompt whose node "7" is the sampler: its stamp (None: no stamp) and the output slots node "9" links."""
    inputs = {} if stamp is None else {"bc_linked_heavy": stamp}
    links = {f"in{slot}": ["7", slot] for slot in linked_slots}
    return {"7": {"class_type": "BC_KreaTwoStageSampler", "inputs": inputs}, "9": {"class_type": "X", "inputs": links}}


@pytest.mark.parametrize("stamp, slots, want", [
    (None, (), (True, True)),  # no stamp: every output
    ("final_image", (2,), (False, True)),
    ("", (), (False, False)),
])
def test_the_samplers_hand_on_the_images(mod, bcnodes, monkeypatch, stamp, slots, want):
    flow = bcnodes["pipelines.krea2_stages"]
    seen = []
    monkeypatch.setattr(flow, "two_stage", lambda *a: seen.append(a[-1]) or ("lat", None, None))
    args = ("m1", "m2", "pos", "neg", "lat", 3, 20.0, 52, 4.0, "euler", "simple", 12, 1.0, "euler", "beta", 0, 0, "area")
    mod.KreaTwoStageSampler().sample(*args, vae="vae", prompt_graph=prompt(stamp, slots), unique_id="7")
    (images,) = seen
    assert images == flow.Images("vae", *want)


@pytest.mark.parametrize("stamp, slots, names", [(None, (1,), "stage1_image is"), ("final_image", (2,), "final_image is"),
                                                 (None, (1, 2), "final_image and stage1_image are")])
def test_an_image_linked_without_vae_stops(mod, bcnodes, monkeypatch, stamp, slots, names):
    flow = bcnodes["pipelines.krea2_stages"]
    monkeypatch.setattr(flow, "three_stage", lambda *a: pytest.fail("sampled"))
    args = ("m1", "m2", "pos", "neg", "lat", 3, 20.0, 80.0, 52, 4.0, "euler", "simple", 12, 1.0, "euler", "beta", 0, 0,
            "area")
    with pytest.raises(ValueError, match=f"Krea Three-Stage Sampler: {names} linked but vae is not: connect the VAE"):
        mod.KreaThreeStageSampler().sample(*args, prompt_graph=prompt(stamp, slots), unique_id="7")


def test_no_vae_and_no_image_linked_samples_without_images(mod, bcnodes, monkeypatch):
    flow = bcnodes["pipelines.krea2_stages"]
    seen = []
    monkeypatch.setattr(flow, "two_stage", lambda *a: seen.append(a[-1]) or ("lat", None, None))
    args = ("m1", "m2", "pos", "neg", "lat", 3, 20.0, 52, 4.0, "euler", "simple", 12, 1.0, "euler", "beta", 0, 0, "area")
    assert mod.KreaTwoStageSampler().sample(*args, prompt_graph=prompt(None, ()), unique_id="7") == ("lat", None, None)
    assert seen == [None]
