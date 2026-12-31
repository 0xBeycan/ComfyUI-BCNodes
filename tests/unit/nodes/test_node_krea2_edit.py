"""Text Encode Krea 2 Ostris Edit and Krea 2 Ostris Edit Model Patch (nodes/krea2_edit.py): the original's input names,
types and defaults; the text encode node hands the three image slots to the pipeline in order. The model patch: a
clone whose diffusion model's default reference method is index_timestep_zero (an object patch, as core's own Flux KV
Cache node sets it), with kv_cache one DIFFUSION_MODEL, one APPLY_MODEL and one OUTER_SAMPLE wrapper sharing one
cache, a second patch replacing the first one's wrappers (kv_cache off removes them); the input model unchanged; a
model that is not Krea 2 stops with an error naming it.

The model is core's ModelPatcher (model_patcher) around a model of core's class (comfy.model_base.Krea2, Flux) with no
network: an empty torch module of that class, its own __init__ (which builds the network) not run; the class is what
the type check reads.
"""

import pytest
import torch
from comfy.model_base import Flux, Krea2

KEY = "bcnodes_krea2_ref_kv_cache"
DIFFUSION, APPLY, OUTER = "diffusion_model", "apply_model", "outer_sample"


@pytest.fixture
def patcher(model_patcher):
    """patcher(cls) -> core's ModelPatcher around an empty torch module of core's model class `cls`."""
    def make(cls):
        model = cls.__new__(cls)
        torch.nn.Module.__init__(model)
        return model_patcher(model)

    return make


@pytest.fixture
def mod(bcnodes):
    return bcnodes["krea2_edit"]


def test_inputs(mod):
    enc = mod.TextEncodeKrea2OstrisEdit.INPUT_TYPES()
    assert list(enc["required"]) == ["clip", "prompt"] and list(enc["optional"]) == ["vae", "image1", "image2", "image3"]
    assert enc["required"]["prompt"][0] == "STRING" and enc["required"]["prompt"][1]["multiline"] is True
    assert enc["required"]["prompt"][1]["dynamicPrompts"] is True
    assert [enc["optional"][k][0] for k in ("vae", "image1", "image2", "image3")] == ["VAE", "IMAGE", "IMAGE", "IMAGE"]
    patch = mod.Krea2OstrisEditModelPatch.INPUT_TYPES()
    assert list(patch) == ["required"] and list(patch["required"]) == ["model", "kv_cache"]
    assert patch["required"]["kv_cache"][0] == "BOOLEAN" and patch["required"]["kv_cache"][1]["default"] is False
    for cls, ret in ((mod.TextEncodeKrea2OstrisEdit, ("CONDITIONING",)), (mod.Krea2OstrisEditModelPatch, ("MODEL",))):
        assert (cls.RETURN_TYPES, cls.CATEGORY) == (ret, "BCNodes/krea2")


def test_text_encode_hands_the_slots_in_order(mod, bcnodes, monkeypatch):
    seen = []
    monkeypatch.setattr(bcnodes["pipelines.krea2_edit"], "encode", lambda *a, **kw: seen.append((a, kw)) or "cond")
    assert mod.TextEncodeKrea2OstrisEdit().encode("clip", "p", image2="b") == ("cond",)
    names = tuple(f"Text Encode Krea 2 Ostris Edit: image{n}" for n in (1, 2, 3))  # for the error of two batch sizes
    assert seen == [(("clip", "p", None, (None, "b", None)), {"names": names})]


def test_patch_sets_the_reference_method(mod, patcher):
    model = patcher(Krea2)
    (out,) = mod.Krea2OstrisEditModelPatch().patch(model, False)
    assert out is not model and out.model is model.model
    assert out.object_patches == {"diffusion_model.default_ref_method": "index_timestep_zero"}
    assert out.wrappers.get(DIFFUSION, {}) == {} and out.wrappers.get(OUTER, {}) == {}
    assert model.object_patches == {} and model.wrappers == {}


def test_kv_cache_adds_two_wrappers_on_one_cache(mod, bcnodes, patcher):
    edit = bcnodes["models.krea2.edit"]
    model = patcher(Krea2)
    model.add_wrapper_with_key(DIFFUSION, "other", "kept")
    node = mod.Krea2OstrisEditModelPatch()
    (out,) = node.patch(model, True)
    (refkv,), (reset,) = out.wrappers[DIFFUSION][KEY], out.wrappers[OUTER][KEY]
    assert isinstance(refkv, edit.RefKV) and isinstance(reset, edit.Reset) and refkv.cache is reset.cache
    assert out.wrappers[DIFFUSION]["other"] == ["kept"] and KEY not in model.wrappers[DIFFUSION]

    (again,) = node.patch(out, True)
    assert out.wrappers[APPLY][KEY] == [refkv.apply_model]
    assert len(again.wrappers[APPLY][KEY]) == len(again.wrappers[DIFFUSION][KEY]) == 1 and len(again.wrappers[OUTER][KEY]) == 1
    assert again.wrappers[DIFFUSION][KEY][0].cache is not refkv.cache
    (off,) = node.patch(out, False)
    assert KEY not in off.wrappers[DIFFUSION] and KEY not in off.wrappers[APPLY] and KEY not in off.wrappers[OUTER]
    assert off.wrappers[DIFFUSION]["other"] == ["kept"]


def test_none_and_other_models(mod, patcher):
    node = mod.Krea2OstrisEditModelPatch()
    with pytest.raises(ValueError, match=r"^Krea 2 Ostris Edit Model Patch: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
        node.patch(None, True)
    with pytest.raises(ValueError, match="the model is Flux, not Krea 2"):
        node.patch(patcher(Flux), False)
