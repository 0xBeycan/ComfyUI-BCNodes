"""The Krea 2 control LoRA nodes (nodes/krea2_control.py) through ComfyUI's validate_prompt + PromptExecutor, in this
process (the comfy_runtime fixture), on a tiny Krea 2 with a tiny control LoRA (rank 4 on the eight linears of both
blocks, a trained 2 x 64-wide first) and a tiny Wan 2.1 VAE:
  - Loader (strength 0.7) -> Apply (strength 0.8) -> KSampler: every model call's output equals the documented
    mechanism built by hand on core's model: the block weights merged with 0.7 x B . A, first a 128-wide linear with
    the trained weight (its control half x 0.8) and bias, the noisy latent and the control latent (process_latent_in)
    concatenated on the channels;
  - the loader's model sampled again in the same prompt, after it, without Loader and Apply: bit-identical to a fresh
    model (nothing of the control is left on it);
  - core's memory compiler (0.49.0+) is off for the controlled calls, which carry a patch, and on for the plain ones;
  - Image Encode: each image of a batch encoded on its own, bit-identical to core's VAE Encode of that image (rgb,
    none); grayscale + per-image min-max + invert equal to core's encode of the image prepared by hand; an image of
    another size comes out at the latent's size.
The errors a client sees (the loader without Apply, Apply without the loader): tests/execution/test_krea2.py."""

import os

import pytest

import _tiny_krea2
from _prompt import N

UNET, LORA, VAE = "tiny_krea2_control.safetensors", "tiny_krea2_control_lora.safetensors", "tiny_krea2_vae.safetensors"


@pytest.fixture(scope="module")
def runs(comfy_runtime):
    import folder_paths
    import nodes
    import torch

    paths = {}
    for folder, name in (("diffusion_models", UNET), ("loras", LORA), ("vae", VAE)):
        os.makedirs(folder_paths.get_folder_paths(folder)[0], exist_ok=True)
        paths[folder] = os.path.join(folder_paths.get_folder_paths(folder)[0], name)
    width = _tiny_krea2.write_krea2(paths["diffusion_models"])
    control_sd = _tiny_krea2.write_control_lora(paths["loras"])
    _tiny_krea2.write_wan_vae(paths["vae"], 3)

    kept, calls = {}, []
    images = torch.rand(2, 96, 128, 3, generator=torch.Generator().manual_seed(4))
    other_size = torch.rand(1, 150, 200, 3, generator=torch.Generator().manual_seed(5))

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

    class Images:
        """A test-only node: two fixed random 96 x 128 images (the 12 x 16 latent's size), or one of 150 x 200."""
        RETURN_TYPES = ("IMAGE",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"which": ("STRING", {"default": "pair"})}}

        def make(self, which):
            return ({"pair": images, "first": images[:1], "second": images[1:], "other": other_size}[which],)

    class Record:
        """A test-only node: a DIFFUSION_MODEL wrapper (outermost, put before the loader) recording each call's x,
        timesteps, context and output."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            from comfy.patcher_extension import WrappersMP

            def record(executor, x, timesteps, context, *args, **kwargs):
                out = executor(x, timesteps, context, *args, **kwargs)
                calls.append(tuple(t.detach().cpu() for t in (x, timesteps, context, out)))
                return out

            patched = model.clone()
            patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "bctest_record", record)
            return (patched,)

    class Keep:
        """A test-only output node: keeps the latent by key."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"samples": ("LATENT",), "key": ("STRING", {"default": ""})}}

        def keep(self, samples, key):
            kept[key] = samples["samples"].clone()
            return {}

    def sampler(model, latent, seed=0):
        return N("KSampler", model=model, seed=seed, steps=3, cfg=1.0, sampler_name="euler", scheduler="simple",
                 positive=["2", 0], negative=["2", 0], latent_image=latent, denoise=1.0)

    base = {
        "1": N("UNETLoader", unet_name=UNET, weight_dtype="default"),
        "2": N("BCTest_KreaCond"),
        "3": N("EmptyHunyuanLatentVideo", width=128, height=96, length=1, batch_size=1),
        "4": N("VAELoader", vae_name=VAE),
    }
    control = dict(base, **{
        "5": N("BCTest_KreaImages", which="first"),
        "6": N("BC_Krea2ControlImageEncode", vae=["4", 0], image=["5", 0], latent=["3", 0], channel_mode="grayscale",
               normalize="per_image_minmax", invert=True),
        "7": N("BCTest_KreaRecord", model=["1", 0]),
        "8": N("BC_Krea2ControlLoRALoader", model=["7", 0], lora_name=LORA, strength=0.7),
        "9": N("BC_Krea2ControlApply", model=["8", 0], control_latent=["6", 0], strength=0.8),
        "10": sampler(["9", 0], ["3", 0]),
        "11": N("BCTest_KreaKeep", samples=["10", 0], key="control"),
        "12": N("BCTest_KreaKeep", samples=["6", 0], key="control_latent"),
        "13": N("LatentMultiply", samples=["10", 0], multiplier=0.0),
        "14": sampler(["1", 0], ["13", 0], seed=1),
        "15": N("BCTest_KreaKeep", samples=["14", 0], key="plain_after"),
    })
    plain = dict(base, **{"14": sampler(["1", 0], ["3", 0], seed=1),
                          "15": N("BCTest_KreaKeep", samples=["14", 0], key="plain")})
    encode = dict(base, **{
        "5": N("BCTest_KreaImages", which="pair"),
        "6": N("BC_Krea2ControlImageEncode", vae=["4", 0], image=["5", 0], latent=["3", 0], channel_mode="rgb",
               normalize="none", invert=False),
        "7": N("BCTest_KreaKeep", samples=["6", 0], key="pair_rgb"),
        "8": N("BCTest_KreaImages", which="first"), "9": N("VAEEncode", pixels=["8", 0], vae=["4", 0]),
        "10": N("BCTest_KreaKeep", samples=["9", 0], key="core_first"),
        "11": N("BCTest_KreaImages", which="second"), "12": N("VAEEncode", pixels=["11", 0], vae=["4", 0]),
        "13": N("BCTest_KreaKeep", samples=["12", 0], key="core_second"),
        "14": N("BCTest_KreaImages", which="other"),
        "15": N("BC_Krea2ControlImageEncode", vae=["4", 0], image=["14", 0], latent=["3", 0], channel_mode="grayscale",
                normalize="per_image_minmax", invert=False),
        "16": N("BCTest_KreaKeep", samples=["15", 0], key="other_size"),
    })
    ran = {}
    with pytest.MonkeyPatch.context() as mp:
        for key, cls in {"BCTest_KreaCond": Cond, "BCTest_KreaImages": Images, "BCTest_KreaRecord": Record,
                         "BCTest_KreaKeep": Keep}.items():
            mp.setitem(nodes.NODE_CLASS_MAPPINGS, key, cls)
        compiled = _tiny_krea2.record_calls(mp)
        for label, prompt in (("control", control), ("plain", plain), ("encode", encode)):
            executor, valid = comfy_runtime.run(prompt)
            ran[label] = valid[0] and executor.success
    return {"ran": ran, "kept": kept, "calls": calls, "control_sd": control_sd, "paths": paths, "images": images,
            "compiled": compiled}


def test_loader_apply_ksampler_runs_one_recorded_model_call_per_step(runs):
    import torch

    assert runs["ran"]["control"] and len(runs["calls"]) == 3 \
        and torch.isfinite(runs["kept"].get("control", torch.tensor(float("nan")))).all(), len(runs["calls"])


def test_core_compiles_the_plain_calls_and_not_the_controlled_ones(runs):
    """Three controlled steps, then three on the plain model in the same prompt, three in the next one."""
    assert runs["compiled"] == [(False, ("post_input",))] * 3 + [(True, ())] * 6


def test_every_model_call_equals_the_control_lora_built_by_hand(runs):
    """The block LoRA merged at 0.7 and the 128-wide trained first (control half x 0.8) on [noisy, control], and not
    the same with the control latent zeroed."""
    import comfy.latent_formats
    import torch

    reference = _tiny_krea2.control_reference(runs["paths"]["diffusion_models"], runs["control_sd"], 0.7, 0.8)
    ctrl = comfy.latent_formats.Wan21().process_in(runs["kept"]["control_latent"].float()).reshape(1, 16, 12, 16)
    worst, without, scale = 0.0, 0.0, 0.0
    calls = runs["calls"]
    with torch.no_grad():
        for x, t, context, out in calls:
            noisy = x.float().reshape(1, 16, 12, 16)
            want = reference(torch.cat([noisy, ctrl], 1), t.float(), context.float())
            blind = reference(torch.cat([noisy, torch.zeros_like(ctrl)], 1), t.float(), context.float())
            worst = max(worst, float((out.float().reshape(want.shape) - want).abs().max()))
            without = max(without, float((out.float().reshape(want.shape) - blind).abs().max()))
            scale = max(scale, float(want.abs().max()))
    tolerance = (1e-4 if calls and calls[0][0].dtype == torch.float32 else 2e-2) * scale
    assert calls and worst <= tolerance and without > 5 * tolerance, (worst, without, scale)


def test_the_loaders_model_sampled_again_without_the_control_is_a_fresh_models(runs):
    import torch

    kept = runs["kept"]
    assert runs["ran"]["plain"] and "plain_after" in kept and torch.equal(kept["plain_after"], kept["plain"]), sorted(kept)


def test_image_encode_encodes_each_image_of_a_batch_on_its_own_as_cores_vae_encode(runs):
    import torch

    kept = runs["kept"]
    pair = kept.get("pair_rgb")
    assert runs["ran"]["encode"] and pair is not None and pair.shape[0] == 2 \
        and torch.equal(pair[:1], kept["core_first"]) and torch.equal(pair[1:], kept["core_second"]), \
        None if pair is None else pair.shape


def test_image_encode_grayscale_minmax_invert_is_cores_encode_of_the_image_prepared_by_hand(runs):
    import comfy.utils
    import torch
    from comfy.sd import VAE

    kept = runs["kept"]
    hand = 1.0 - (lambda g: (g - g.min()) / (g.max() - g.min() + 1e-6))(
        (runs["images"][:1] * torch.tensor([0.299, 0.587, 0.114])).sum(-1, keepdim=True).clamp(0, 1)).expand(1, 96, 128, 3)
    by_hand = VAE(sd=comfy.utils.load_torch_file(runs["paths"]["vae"])).encode(hand)
    assert "control_latent" in kept and torch.allclose(kept["control_latent"], by_hand, atol=1e-5), \
        float((kept["control_latent"] - by_hand).abs().max()) if "control_latent" in kept else None


def test_image_encode_gives_an_image_of_another_size_at_the_latents_size(runs):
    kept = runs["kept"]
    assert "other_size" in kept and tuple(kept["other_size"].shape[-2:]) == (12, 16), \
        kept["other_size"].shape if "other_size" in kept else None
