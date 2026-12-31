"""Krea 2 Ostris Edit Model Patch (nodes/krea2_edit.py) through ComfyUI's validate_prompt + PromptExecutor, in this
process (the comfy_runtime fixture), on a tiny Krea 2 with a reference latent from core's ReferenceLatent (cfg 1, 4
steps):
  - core's Krea 2 drops reference latents that carry no method: ReferenceLatent alone samples as no reference;
  - kv_cache off: the patch makes them count, bit-identical to core's Edit Model Reference Method index_timestep_zero
    without the patch;
  - kv_cache on: one reference pass per run, the cache empty after it, and the latent equal to core's joint pass with
    the reference tokens attending only to each other (an attn1 mask), the attention a kv_cache LoRA learns; it differs
    from the joint pass without the mask;
  - core's memory compiler (0.49.0+) is off for the kv_cache calls, which carry a patch, and on without kv_cache."""

import os

import pytest

import _tiny_krea2
from _prompt import N

UNET = "tiny_krea2_edit.safetensors"


@pytest.fixture(scope="module")
def runs(bcnodes, comfy_runtime):
    """key -> (the run went through, reference passes counted); the latents kept by key, the models in run order."""
    import folder_paths
    import nodes
    import torch

    folder = folder_paths.get_folder_paths("diffusion_models")[0]
    os.makedirs(folder, exist_ok=True)
    width = _tiny_krea2.write_krea2(os.path.join(folder, UNET))
    kept, models = {}, []

    class Cond:
        """A test-only node: a fixed random Krea 2 text conditioning (8 tokens)."""
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ([[torch.randn(1, 8, width, generator=torch.Generator().manual_seed(1)), {}]],)

    class RefLatent:
        """A test-only node: a fixed random reference latent, 48 x 64 pixels (a 5-D Wan 2.1 latent, as a VAE gives)."""
        RETURN_TYPES = ("LATENT",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ({"samples": torch.randn(1, 16, 1, 6, 8, generator=torch.Generator().manual_seed(2))},)

    class Isolate:
        """A test-only node: an attn1 patch masking the reference tokens (the last ones) from the others, so they attend
        only to each other; keeps the model it gives."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            def mask(q, k, v, pe, attn_mask, extra_options):  # core's model passes all three
                refs = sum(extra_options.get("reference_image_num_tokens", []))
                length = k.shape[2]
                m = torch.zeros(length, length, dtype=q.dtype, device=q.device)
                m[length - refs:, :length - refs] = torch.finfo(q.dtype).min
                return {"attn_mask": m}

            patched = model.clone()
            patched.set_model_attn1_patch(mask)
            return (patched,)

    class Keep:
        """A test-only output node: keeps the latent and the model by key."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"samples": ("LATENT",), "model": ("MODEL",), "key": ("STRING", {"default": ""})}}

        def keep(self, samples, model, key):
            kept[key] = samples["samples"].clone()
            models.append(model)
            return {}

    edit = bcnodes["models.krea2.edit"]
    precompute, passes = edit.precompute, []

    def counted(*args, **kwargs):
        passes.append(1)
        return precompute(*args, **kwargs)

    def prompt(key, model_chain, refs=True, method=False):
        p = {
            "1": N("UNETLoader", unet_name=UNET, weight_dtype="default"),
            "2": N("BCTest_KreaCond"),
            "3": N("BCTest_KreaRefLatent"),
            "4": N("ReferenceLatent", conditioning=["2", 0], latent=["3", 0]),
            "5": N("FluxKontextMultiReferenceLatentMethod", conditioning=["4", 0],
                   reference_latents_method="index_timestep_zero"),
            "6": N("EmptyHunyuanLatentVideo", width=128, height=96, length=1, batch_size=1),
        }
        model = ["1", 0]
        for i, (cls, inputs) in enumerate(model_chain):
            p[f"m{i}"] = N(cls, model=model, **inputs)
            model = [f"m{i}", 0]
        positive = ["5", 0] if method else ["4", 0] if refs else ["2", 0]
        p["7"] = N("KSampler", model=model, seed=0, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple",
                   positive=positive, negative=["2", 0], latent_image=["6", 0], denoise=1.0)
        p["8"] = N("BCTest_KreaKeep", samples=["7", 0], model=model, key=key)
        return p

    patch_off = ("BC_Krea2OstrisEditModelPatch", {"kv_cache": False})
    patch_on = ("BC_Krea2OstrisEditModelPatch", {"kv_cache": True})
    isolate = ("BCTest_KreaIsolate", {})
    outs, graphs = {}, {}
    with pytest.MonkeyPatch.context() as mp:
        for key, cls in {"BCTest_KreaCond": Cond, "BCTest_KreaRefLatent": RefLatent, "BCTest_KreaIsolate": Isolate,
                         "BCTest_KreaKeep": Keep}.items():
            mp.setitem(nodes.NODE_CLASS_MAPPINGS, key, cls)
        mp.setattr(edit, "precompute", counted)
        compiled = _tiny_krea2.record_calls(mp)
        for key, chain, kw in (("none", [], {"refs": False}), ("ignored", [], {}), ("core", [], {"method": True}),
                               ("patch", [patch_off], {}), ("joint_isolated", [isolate, patch_off], {}),
                               ("kv_cache", [patch_on], {})):
            passes.clear()
            compiled.clear()
            executor, valid = comfy_runtime.run(prompt(key, chain, **kw))
            outs[key] = valid[0] and executor.success, len(passes)
            graphs[key] = list(compiled)
    return {"outs": outs, "kept": kept, "models": models, "edit": edit, "graphs": graphs}


def diff(kept, a, b):
    return float((kept[a] - kept[b]).abs().max()) if a in kept and b in kept else float("nan")


def test_every_prompt_runs_on_the_tiny_krea2(runs):
    assert all(ok for ok, _ in runs["outs"].values()) and len(runs["kept"]) == 6, sorted(runs["kept"])


def test_core_compiles_the_calls_without_kv_cache_and_not_those_with_it(runs):
    assert runs["graphs"]["kv_cache"] == [(False, ("attn1_patch",))] * 4
    assert runs["graphs"]["patch"] == runs["graphs"]["none"] == [(True, ())] * 4


def test_kv_cache_without_a_reference_leaves_the_call_to_cores_compiler(runs):
    """A call without a cached reference gets no patch."""
    refkv = runs["edit"].RefKV(runs["edit"].Cache())
    assert not refkv.adds_patches(None, {}) and not refkv.adds_patches([], {}) and refkv.adds_patches(["ref"], {})
    assert not runs["edit"].RefKV(runs["edit"].Cache(), keep=1).adds_patches(["style"], {})


def test_core_drops_a_reference_latent_without_a_method(runs):
    import torch

    kept = runs["kept"]
    assert "none" in kept and "ignored" in kept and torch.equal(kept["none"], kept["ignored"]), diff(kept, "none", "ignored")


def test_kv_cache_off_the_reference_counts_bit_identical_to_cores_method(runs):
    import torch

    kept = runs["kept"]
    assert "patch" in kept and "core" in kept and torch.equal(kept["patch"], kept["core"]) \
        and diff(kept, "patch", "none") > 0, (diff(kept, "patch", "core"), diff(kept, "patch", "none"))


def test_kv_cache_on_equals_the_joint_pass_with_the_references_attending_only_to_each_other(runs):
    kept = runs["kept"]
    scale = float(kept["joint_isolated"].abs().max()) if "joint_isolated" in kept else float("nan")
    assert diff(kept, "kv_cache", "joint_isolated") <= 1e-4 * scale and diff(kept, "kv_cache", "patch") > 1e-3 * scale, \
        (diff(kept, "kv_cache", "joint_isolated"), diff(kept, "kv_cache", "patch"), scale)


def test_kv_cache_on_one_reference_pass_per_run_none_without_and_the_cache_empty_after(runs):
    outs = runs["outs"]
    assert outs["kv_cache"][1] == 1 and outs["patch"][1] == 0 \
        and runs["models"][-1].get_wrappers("outer_sample", runs["edit"].WRAPPER_KEY)[0].cache.kv == {}, \
        (outs["kv_cache"][1], outs["patch"][1])
