"""nodes/krea2_identity_edit.py, the Krea 2 Edit nodes' surface, against the original's (tests/_krea2edit_original.py):

  - Krea 2 Edit Model Patch: the original's inputs, in its order, with its types, defaults, ranges and choices, but
    source_latent optional (first of the optional inputs); MODEL out; no model passes through; the inputs reach the
    pipeline's patch;
  - Krea 2 Edit Grounded Encode: the original's inputs, types, defaults and ranges; CONDITIONING out; the inputs reach
    the pipeline's grounded_encode.
"""

import pytest


@pytest.fixture
def mod(bcnodes):
    return bcnodes["nodes.krea2_identity_edit"]


def without_tooltips(inputs):
    return {name: (spec[0], {k: v for k, v in spec[1].items() if k != "tooltip"} if len(spec) > 1 else {})
            for name, spec in inputs.items()}


def test_the_model_patch_has_the_originals_inputs(mod, krea2edit_original):
    want = krea2edit_original.Krea2EditModelPatch.INPUT_TYPES()
    got = mod.Krea2EditModelPatch.INPUT_TYPES()
    assert list(got["required"]) == ["model"]
    assert list(got["optional"]) == ["source_latent", *want["optional"]]
    assert without_tooltips(got["required"]) == without_tooltips({"model": want["required"]["model"]})
    assert without_tooltips(got["optional"]) == without_tooltips({"source_latent": want["required"]["source_latent"],
                                                                  **want["optional"]})
    assert mod.Krea2EditModelPatch.RETURN_TYPES == ("MODEL",) and mod.Krea2EditModelPatch.CATEGORY == "BCNodes/krea2"


def test_the_grounded_encode_has_the_originals_inputs(mod, krea2edit_original):
    want = krea2edit_original.Krea2EditGroundedEncode.INPUT_TYPES()
    got = mod.Krea2EditGroundedEncode.INPUT_TYPES()
    for part in ("required", "optional"):
        assert list(got[part]) == list(want[part])
        assert without_tooltips(got[part]) == without_tooltips(want[part])
    assert mod.Krea2EditGroundedEncode.RETURN_TYPES == ("CONDITIONING",)


def test_no_model_stops(mod):
    """No MODEL (the node before gave none) stops the node naming the input: its output is used, and None there
    would fail the next node."""
    with pytest.raises(ValueError, match=r"^Krea 2 Edit Model Patch: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
        mod.Krea2EditModelPatch().patch(None)


def test_the_inputs_reach_the_pipeline(mod, bcnodes, monkeypatch):
    pipe = bcnodes["pipelines.krea2_identity_edit"]
    seen = {}
    monkeypatch.setattr(pipe, "patch", lambda *args: seen.setdefault("patch", args) and "patched")
    monkeypatch.setattr(pipe, "grounded_encode", lambda *args: seen.setdefault("encode", args) and "cond")
    model, values = object(), [object() for _ in range(5)]
    out = mod.Krea2EditModelPatch().patch(model, source_latent=values[0], source_latent_b=values[1], ref_boost=2.0,
                                          ref_boost_a=0.5, fit_mode="crop (legacy)", ref_boost_mask=values[2],
                                          vae=values[3], source_image=values[4], source_image_b=None,
                                          target_latent=None, ref_position="bag of features",
                                          ref_position_a="beside (right of target)")
    assert out == ("patched",)
    assert seen["patch"] == (model, values[0], values[1], 2.0, 0.5, values[2], values[3], values[4], None,
                             "crop (legacy)", None, "bag of features", "beside (right of target)")
    clip = object()
    assert mod.Krea2EditGroundedEncode().encode(clip, "p", values[4], None, 512, "s") == ("cond",)
    assert seen["encode"] == (clip, "p", values[4], None, 512, "s")
