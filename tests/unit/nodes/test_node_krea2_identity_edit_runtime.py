"""Krea 2 Edit Model Patch (nodes/krea2_identity_edit.py) on core's Krea 2 against the original's forward (krea2_edit_forward
of tests/_krea2edit_original.py, lbouaraba/comfyui-krea2edit v2.0.0) on a tiny Krea 2, in this process on the real
ComfyUI, each output within 1e-4 of its scale in float32 (the model loaded in float32), 2e-2 in half precision (the INT8
model and the graph run in the device's dtype): core's token order is [text | target | refs], the original's [text |
refs | target], so the sums run in another order:
  - core's forward with the patch's wrapper equals the original's forward: one latent reference of the target's size; a
    5-D latent reference of another size (the crop path, bilinear); two images on the pixel path (a stand-in VAE), fit
    (stride 1 at the centre offset, half a token on one side) scene aligned + person beside, and crop (legacy) scene bag
    of features + person aligned; ref_boost 3 with a mask on the last reference and ref_boost_a 0.5; a batch of two
    latents with one reference; a batch of two images on the pixel path with two latents (each its own: the original
    pairs a reference's rows with the call's); a 5-D latent; the reference counts (the output without the patch
    differs); a boost mask that covers no token by more than half is an error (the original's boost with it changes
    nothing);
  - a LoRA through core's loader (model only), merged: the original's forward on the merged model; the same model
    partially loaded (every LoRA'd linear cast per call, its LoRA applied per call): the original's forward in that
    state, and the merged result within 1e-3 (core's per-call LoRA sums in another order);
  - INT8 ConvRot block linears (comfy-kitchen, group 16): core QuantizedTensors, the original's forward on the same
    model, two references beside with a boost;
  - through validate_prompt + PromptExecutor (the comfy_runtime fixture): UNETLoader -> Krea 2 Shift (turbo) -> Krea 2
    Control LoRA Loader (0.7) -> Krea 2 Control Apply (0.8) -> Krea 2 Edit Model Patch (beside, ref_boost 2) -> KSampler
    (3 steps): every model call equals the original's forward on the control LoRA built by hand (the block LoRA merged,
    the control half x 0.8 on the target's tokens only);
  - core's memory estimate through prepare_sampling (load_models_gpu recording what it is asked): it grows with one and
    two references and equals core's own for the same references given by ReferenceLatent on the positive and the
    negative; the pixel path's references counted at their fitted size without a VAE encode; the model's own
    memory_required back after it;
  - Krea 2 Edit Grounded Encode through core's Krea 2 tokenizer: the original's token ids, its images within 1e-6 (one
    image resized to grounding_px, two images, a custom system prompt, grounding_px 0, no image); a system prompt with
    braces, where the original fails, tokenized as text.
  - core's memory compiler (0.49.0+) is off for every call of the patched model (references alone, with a boost, the VAE
    encode inside the call) and on for the model without it.
A reference latent in the conditioning beside the patch is an error a client sees: tests/execution/test_krea2.py."""

import json
import os
import types

import pytest

import _tiny_krea2
from _prompt import N

UNET, CONTROL_LORA = "tiny_krea2_identity_edit.safetensors", "tiny_krea2_identity_edit_control.safetensors"


class Vae:
    """A stand-in VAE: each 8 x 8 block's mean, its three channels repeated to 16, 5-D as core's Wan 2.1 VAE; counts its
    encodes."""

    encodes = 0

    def encode(self, pixels):
        import torch.nn.functional as F

        self.encodes += 1
        return F.avg_pool2d(pixels.movedim(-1, 1), 8).repeat(1, 6, 1, 1)[:, :16, None]


@pytest.fixture(scope="module")
def edit(bcnodes, comfy_runtime, krea2edit_original):
    """The tiny Krea 2 in float32 (`base`), the patch, and the inputs, drawn from one generator in a fixed order."""
    import comfy.latent_formats
    import comfy.sd
    import folder_paths
    import torch

    folder = folder_paths.get_folder_paths("diffusion_models")[0]
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, UNET)
    width = _tiny_krea2.write_krea2(path)
    g = torch.Generator().manual_seed(7)
    e = types.SimpleNamespace(path=path, width=width, vae=Vae(), process=comfy.latent_formats.Wan21().process_in,
                              base=comfy.sd.load_diffusion_model(path, model_options={"dtype": torch.float32}),
                              patch=bcnodes["krea2_identity_edit"].NODE_CLASS_MAPPINGS["BC_Krea2EditModelPatch"]().patch)
    e.context, e.t = torch.randn(1, 8, width, generator=g), torch.tensor([0.6])
    e.noisy, e.scene, e.person = (torch.randn(1, 16, 12, 16, generator=g) for _ in range(3))
    e.small = torch.randn(1, 16, 1, 10, 9, generator=g)
    e.images = (torch.rand(1, 80, 150, 3, generator=g), torch.rand(1, 120, 60, 3, generator=g))
    e.sparse = (torch.rand(1, 96, 128, generator=g) > 0.6).float()  # about 0.4 of every token: no token above 1/2
    e.mask = torch.zeros(1, 96, 128)
    e.mask[:, 20:60, 40:100] = 1.0  # a block over whole tokens and parts of others (area-averaged against 1/2)
    e.lora = {}
    for block in range(2):
        for name, (out, inp) in _tiny_krea2.KREA2_TINY_LINEARS.items():
            e.lora[f"diffusion_model.blocks.{block}.{name}.lora_down.weight"] = torch.randn(4, inp, generator=g) * 0.1
            e.lora[f"diffusion_model.blocks.{block}.{name}.lora_up.weight"] = torch.randn(out, 4, generator=g) * 0.1
    e.latents = {"source": torch.randn(1, 16, 1, 12, 16, generator=g),
                 "control": torch.randn(1, 16, 1, 12, 16, generator=g)}
    e.big, e.small_image = torch.rand(1, 1000, 501, 4, generator=g), torch.rand(1, 300, 200, 3, generator=g)
    e.aligned, e.beside, e.bag = krea2edit_original.REF_POSITIONS
    e.crop = dict(fit_mode="crop (legacy)")  # the latent path's
    return e


def options(patcher):
    """The transformer options a sampler hands the model: the patcher's, its wrappers merged in (sampler_helpers)."""
    return {**patcher.model_options["transformer_options"], "wrappers": patcher.wrappers}


def call(krea2edit_original, patcher, x, ts, ctx, src=None, **kw):
    """The patcher's diffusion model at (x, ts, ctx), on its device in its inference dtype as core's _apply_model hands
    them: core's forward with the patcher's wrappers, or with `src` the original's forward with those references and
    settings. -> float32 on the CPU."""
    import comfy.model_management as mm
    import torch

    mm.load_models_gpu([patcher])
    dit, device, dtype = patcher.model.diffusion_model, patcher.load_device, patcher.model.get_dtype_inference()
    x, ts, ctx = x.to(device, dtype), ts.to(device), ctx.to(device, dtype)
    with torch.no_grad():
        if src is None:
            out = dit(x, ts, ctx, transformer_options=options(patcher))
        else:
            out = krea2edit_original.krea2_edit_forward(dit, x, ts, ctx, src, {}, **kw)
    return out.float().cpu()


def tolerance(dtype):
    import torch

    return 1e-4 if dtype == torch.float32 else 2e-2


def close(got, want, patcher, tol=None):
    dtype = patcher.model.get_dtype_inference()
    scale = float(want.abs().max())
    err = float((got - want).abs().max()) if got.shape == want.shape else float("inf")
    return err <= (tolerance(dtype) if tol is None else tol) * scale, f"{err} {scale} {dtype}"


def pixel(krea2edit_original, e, image, mode):
    return e.process(krea2edit_original._fit_encode_image(image, e.vae, 12, 16, {}, ("k",), mode))


def cases(krea2edit_original, e):
    """label -> (the patch's inputs, the call's (x, t, context), the original's references, its settings)."""
    import torch

    two = dict(vae=e.vae, source_image=e.images[0], source_image_b=e.images[1])
    batch = torch.cat([e.images[0], e.images[0].flip(2)])  # two images in one input, mirrored: the pairing shows
    one = (e.noisy, e.t, e.context)
    pair_args = (torch.cat([e.noisy, -e.noisy]), e.t.repeat(2), e.context.repeat(2, 1, 1))
    return {
        "one latent reference of the target's size":
            (dict(e.crop, source_latent={"samples": e.scene}), one, [e.process(e.scene)], dict(pos_mode="stride1")),
        "a 5-D latent reference of another size (crop path)":
            (dict(e.crop, source_latent={"samples": e.small}), one, [e.process(e.small)], dict(pos_mode="stride1")),
        "two images, fit: scene aligned + person beside":
            (dict(two, target_latent={"samples": e.noisy}, ref_position=e.beside), one,
             [pixel(krea2edit_original, e, e.images[0], "fit"), pixel(krea2edit_original, e, e.images[1], "fit")],
             dict(ref_native=True, pos_mode="stride1", ref_position=e.beside)),
        "two images, crop (legacy): scene bag of features + person aligned":
            (dict(two, fit_mode="crop (legacy)", ref_position_a=e.bag), one,
             [pixel(krea2edit_original, e, e.images[0], "crop (legacy)"), pixel(krea2edit_original, e, e.images[1], "crop (legacy)")],
             dict(ref_position_a=e.bag)),
        "ref_boost 3 with a mask on the last reference, ref_boost_a 0.5":
            (dict(e.crop, source_latent={"samples": e.scene}, source_latent_b={"samples": e.person}, ref_boost=3.0,
                  ref_boost_a=0.5, ref_boost_mask=e.mask), one, [e.process(e.scene), e.process(e.person)],
             dict(ref_boost=3.0, ref_boost_a=0.5, ref_boost_mask=e.mask, pos_mode="stride1")),
        "a batch of two latents, one reference":
            (dict(e.crop, source_latent={"samples": e.scene}), pair_args, [e.process(e.scene)], dict(pos_mode="stride1")),
        "a batch of two images on the pixel path, two latents: latent i with image i":
            (dict(vae=e.vae, source_image=batch, target_latent={"samples": e.noisy}), pair_args,
             [pixel(krea2edit_original, e, batch, "fit")], dict(ref_native=True, pos_mode="stride1")),
        "a 5-D latent":
            (dict(e.crop, source_latent={"samples": e.scene}), (e.noisy[:, :, None], e.t, e.context), [e.process(e.scene)],
             dict(pos_mode="stride1")),
    }


CASES = ("one latent reference of the target's size", "a 5-D latent reference of another size (crop path)",
         "two images, fit: scene aligned + person beside",
         "two images, crop (legacy): scene bag of features + person aligned",
         "ref_boost 3 with a mask on the last reference, ref_boost_a 0.5", "a batch of two latents, one reference",
         "a batch of two images on the pixel path, two latents: latent i with image i", "a 5-D latent")


@pytest.mark.parametrize("label", CASES, ids=["latent", "latent_5d_other_size", "images_fit_beside", "images_crop_bag",
                                              "ref_boost_mask", "batch_of_latents", "batch_of_images", "target_5d"])
def test_cores_forward_with_the_patch_equals_the_originals_forward(krea2edit_original, edit, label):
    inputs, args, src, kw = cases(krea2edit_original, edit)[label]
    ok, detail = close(call(krea2edit_original, edit.patch(edit.base, **inputs)[0], *args), call(krea2edit_original, edit.base, *args, src, **kw),
                       edit.base)
    assert ok, detail


@pytest.mark.parametrize("label, patches", [
    ("references", ("post_input",)), ("ref_boost", ("attn1_patch", "post_input")),
    ("ref_boost_a", ("attn1_patch", "post_input")), ("vae_in_the_call", ("post_input",)), ("no_patch", ())])
def test_core_compiles_the_plain_calls_and_not_the_patched_ones(edit, monkeypatch, label, patches):
    """Through the model's apply_model, as a sampler calls it."""
    import comfy.model_management as mm
    import torch

    e = edit
    scene, person = {"samples": e.scene}, {"samples": e.person}
    inputs = {"references": dict(e.crop, source_latent=scene),
              "ref_boost": dict(e.crop, source_latent=scene, ref_boost=2.0),
              "ref_boost_a": dict(e.crop, source_latent=scene, source_latent_b=person, ref_boost_a=0.5),
              "vae_in_the_call": dict(vae=e.vae, source_image=e.images[0]), "no_patch": None}[label]
    patcher = e.base if inputs is None else e.patch(e.base, **inputs)[0]
    mm.load_models_gpu([patcher])
    device, encodes = patcher.load_device, e.vae.encodes
    calls = _tiny_krea2.record_calls(monkeypatch)
    with torch.no_grad():
        patcher.model.apply_model(e.noisy.to(device), e.t.to(device), c_crossattn=e.context.to(device),
                                  transformer_options=options(patcher))
    assert calls == [(label == "no_patch", patches)]
    assert (e.vae.encodes > encodes) == (label == "vae_in_the_call")


def test_the_reference_counts(krea2edit_original, edit):
    """The output without the patch differs."""
    one = call(krea2edit_original, edit.patch(edit.base, **edit.crop, source_latent={"samples": edit.scene})[0], edit.noisy, edit.t,
               edit.context)
    plain = call(krea2edit_original, edit.base, edit.noisy, edit.t, edit.context)
    assert float((one - plain).abs().max()) > 1e-2 * float(plain.abs().max())


def test_a_boost_mask_that_covers_no_token_by_more_than_half_is_an_error_at_the_first_model_call(krea2edit_original, edit):
    """The original's boost with that mask changes nothing."""
    e = edit
    pair = dict(e.crop, source_latent={"samples": e.scene}, source_latent_b={"samples": e.person})
    refs = [e.process(e.scene), e.process(e.person)]
    with pytest.raises(ValueError, match="ref_boost_mask selects no token of the last reference"):
        call(krea2edit_original, e.patch(e.base, **pair, ref_boost=3.0, ref_boost_mask=e.sparse)[0], e.noisy, e.t, e.context)
    boosted = call(krea2edit_original, e.base, e.noisy, e.t, e.context, refs, ref_boost=3.0, ref_boost_mask=e.sparse, pos_mode="stride1")
    ok, detail = close(boosted, call(krea2edit_original, e.base, e.noisy, e.t, e.context, refs, pos_mode="stride1"), e.base)
    assert ok, detail


def test_cores_memory_estimate_counts_the_references_as_reference_latent_does(edit, monkeypatch):
    """It grows with one and two references and equals core's own for the same references by ReferenceLatent; the pixel
    path's are counted at their fitted size without an encode; the model's own memory_required is back after it."""
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.sampler_helpers
    import comfy.utils
    import torch

    e = edit

    def estimate(patcher, refs=()):
        """core's estimate for a run on noisy with a positive and a negative (`refs` as ReferenceLatent gives them):
        prepare_sampling as a sampler calls it, load_models_gpu recording what it is asked. -> (full, minimum)."""
        asked = {}

        def record(models, memory_required=0, minimum_memory_required=None, **kw):
            asked.update(full=memory_required, minimum=minimum_memory_required)

        with monkeypatch.context() as mp:
            mp.setattr(mm, "load_models_gpu", record)
            extra = {"reference_latents": list(refs)} if refs else {}
            conds = {k: comfy.sampler_helpers.convert_cond([[e.context, dict(extra)]]) for k in ("positive", "negative")}
            model_options = comfy.model_patcher.create_model_options_clone(patcher.model_options)
            comfy.sampler_helpers.prepare_model_patcher(patcher, conds, model_options)
            comfy.sampler_helpers.prepare_sampling(patcher, e.noisy.shape, conds, model_options)
        return asked["full"], asked["minimum"]

    no_refs = estimate(e.base)
    one_ref = estimate(e.patch(e.base, **e.crop, source_latent={"samples": e.scene})[0])
    two_refs = estimate(e.patch(e.base, **e.crop, source_latent={"samples": e.scene}, source_latent_b={"samples": e.person})[0])
    encodes = e.vae.encodes
    two = dict(vae=e.vae, source_image=e.images[0], source_image_b=e.images[1])
    fitted = estimate(e.patch(e.base, **two, ref_position=e.beside)[0])  # fit: 64 x 128 px and 96 x 48 px
    assert all(a < b < c for a, b, c in zip(no_refs, one_ref, two_refs)) \
        and one_ref == estimate(e.base, [e.scene]) and two_refs == estimate(e.base, [e.scene, e.person]) \
        and fitted == estimate(e.base, [torch.zeros(1, 16, 8, 16), torch.zeros(1, 16, 12, 6)]) \
        and e.vae.encodes == encodes and "memory_required" not in e.base.model.__dict__, \
        (no_refs, one_ref, two_refs, fitted, e.vae.encodes - encodes)


@pytest.fixture(scope="module")
def with_lora(krea2edit_original, edit):
    """The tiny Krea 2 with a LoRA through core's loader (model only), patched with one latent reference: (the patched
    model, its merged output)."""
    import comfy.sd

    e = edit
    patched = e.patch(comfy.sd.load_lora_for_models(e.base, None, e.lora, 1.0, 0)[0], **e.crop,
                      source_latent={"samples": e.scene})[0]
    return patched, call(krea2edit_original, patched, e.noisy, e.t, e.context)


def test_with_a_lora_merged_the_originals_forward_on_the_merged_model(krea2edit_original, edit, with_lora):
    """Unlike the model without it."""
    e = edit
    patched, merged = with_lora
    one = call(krea2edit_original, e.patch(e.base, **e.crop, source_latent={"samples": e.scene})[0], e.noisy, e.t, e.context)
    ok, detail = close(merged, call(krea2edit_original, patched, e.noisy, e.t, e.context, [e.process(e.scene)], pos_mode="stride1"),
                       e.base)
    assert ok and float((merged - one).abs().max()) > 1e-2 * float(one.abs().max()), detail


def test_with_the_lora_partially_loaded_the_originals_forward_in_the_same_state(krea2edit_original, edit, with_lora):
    """Each LoRA'd linear cast per call, its LoRA applied per call; the LoRA in effect (the merged result within
    1e-3)."""
    import comfy.model_management as mm
    import torch

    e = edit
    patched, merged = with_lora
    mm.unload_all_models()
    patched.patch_model(device_to=patched.load_device, lowvram_model_memory=1)
    try:
        dit, device, dtype = patched.model.diffusion_model, patched.load_device, patched.model.get_dtype_inference()
        cast = [m for m in dit.modules() if getattr(m, "comfy_cast_weights", False) and getattr(m, "weight_function", [])]
        x, ctx = e.noisy.to(device, dtype), e.context.to(device, dtype)
        with torch.no_grad():
            partial = dit(x, e.t.to(device), ctx, transformer_options=options(patched)).float().cpu()
            want = krea2edit_original.krea2_edit_forward(dit, x, e.t.to(device), ctx, [e.process(e.scene)], {}, pos_mode="stride1")
    finally:
        patched.unpatch_model(patched.offload_device)
    ok, detail = close(partial, want.float().cpu(), e.base)
    assert ok and len(cast) == 16 and float((partial - merged).abs().max()) <= 1e-3 * float(merged.abs().max()), \
        (detail, len(cast), float((partial - merged).abs().max()))


def test_on_int8_convrot_block_linears_the_originals_forward_on_the_same_model(krea2edit_original, edit):
    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils
    import torch
    from comfy.quant_ops import QuantizedTensor
    from comfy_kitchen.tensor import TensorWiseINT8Layout
    from safetensors.torch import save_file

    e = edit
    marker = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}).encode()),
                          dtype=torch.uint8)
    sd = comfy.utils.load_torch_file(e.path)
    for block in range(2):
        for name in _tiny_krea2.KREA2_TINY_LINEARS:
            key = f"blocks.{block}.{name}"
            qdata, params = TensorWiseINT8Layout.quantize(sd[f"{key}.weight"], is_weight=True, per_channel=True,
                                                          convrot=True, convrot_groupsize=16)
            sd.update({f"{key}.weight": qdata, f"{key}.weight_scale": params.scale.reshape(-1, 1).float(),
                       f"{key}.comfy_quant": marker.clone()})
    int8_path = os.path.join(os.path.dirname(e.path), "tiny_krea2_identity_edit_int8.safetensors")
    save_file(sd, int8_path)
    quantized = comfy.sd.load_diffusion_model(int8_path)
    mm.load_models_gpu([quantized])
    weights = [quantized.model.diffusion_model.get_submodule(f"blocks.{b}.{n}").weight
               for b in range(2) for n in _tiny_krea2.KREA2_TINY_LINEARS]
    got = call(krea2edit_original, e.patch(quantized, **e.crop, source_latent={"samples": e.scene}, source_latent_b={"samples": e.person},
                             ref_boost=2.0, ref_position=e.beside)[0], e.noisy, e.t, e.context)
    ok, detail = close(got, call(krea2edit_original, quantized, e.noisy, e.t, e.context, [e.process(e.scene), e.process(e.person)],
                                 ref_boost=2.0, ref_position=e.beside, pos_mode="stride1"), quantized,
                       tol=tolerance(torch.bfloat16))  # an int8 matmul quantizes its activations too (a step of 1/127)
    assert ok and all(isinstance(w, QuantizedTensor) and w._params.convrot for w in weights), detail


def test_after_krea2_shift_and_the_control_lora_every_model_call_equals_the_originals_forward(krea2edit_original, edit, comfy_runtime):
    """Through the executor; the original's forward with the control LoRA built by hand (the control half on the
    target only)."""
    import folder_paths
    import nodes
    import torch
    import torch.nn.functional as F

    e = edit
    loras = folder_paths.get_folder_paths("loras")[0]
    os.makedirs(loras, exist_ok=True)
    control_sd = _tiny_krea2.write_control_lora(os.path.join(loras, CONTROL_LORA))
    kept, calls = {}, []

    class Cond:
        """A test-only node: a fixed random Krea 2 text conditioning (8 tokens)."""
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ([[e.context.clone(), {}]],)

    class Latent:
        """A test-only node: the fixed random source or control latent."""
        RETURN_TYPES = ("LATENT",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"which": ("STRING", {"default": "source"})}}

        def make(self, which):
            return ({"samples": e.latents[which].clone()},)

    class Record:
        """A test-only node: a DIFFUSION_MODEL wrapper (outermost, put before the others) recording each call's x,
        timesteps, context and output."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "patch"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)}}

        def patch(self, model):
            from comfy.patcher_extension import WrappersMP

            def record(executor, x, timesteps, ctx, *args, **kwargs):
                out = executor(x, timesteps, ctx, *args, **kwargs)
                calls.append(tuple(v.detach().cpu() for v in (x, timesteps, ctx, out)))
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

    graph = {
        "1": N("UNETLoader", unet_name=UNET, weight_dtype="default"),
        "2": N("BCTest_K2ECond"),
        "3": N("EmptyHunyuanLatentVideo", width=128, height=96, length=1, batch_size=1),
        "4": N("BCTest_K2ELatent", which="source"),
        "5": N("BCTest_K2ELatent", which="control"),
        "6": N("BCTest_K2ERecord", model=["1", 0]),
        "7": N("BC_Krea2Shift", model=["6", 0], mode="turbo", mu=1.15),
        "8": N("BC_Krea2ControlLoRALoader", model=["7", 0], lora_name=CONTROL_LORA, strength=0.7),
        "9": N("BC_Krea2ControlApply", model=["8", 0], control_latent=["5", 0], strength=0.8),
        "10": N("BC_Krea2EditModelPatch", model=["9", 0], source_latent=["4", 0], ref_boost=2.0, ref_position=e.beside,
                fit_mode="crop (legacy)"),
        "11": N("KSampler", model=["10", 0], seed=0, steps=3, cfg=1.0, sampler_name="euler", scheduler="simple",
                positive=["2", 0], negative=["2", 0], latent_image=["3", 0], denoise=1.0),
        "12": N("BCTest_K2EKeep", samples=["11", 0], key="graph"),
    }
    with pytest.MonkeyPatch.context() as mp:
        for key, cls in {"BCTest_K2ECond": Cond, "BCTest_K2ELatent": Latent, "BCTest_K2ERecord": Record,
                         "BCTest_K2EKeep": Keep}.items():
            mp.setitem(nodes.NODE_CLASS_MAPPINGS, key, cls)
        executor, valid = comfy_runtime.run(graph)

    reference = _tiny_krea2.control_reference(e.path, control_sd, 0.7, 0.8)
    wide = reference.first

    class First(torch.nn.Module):
        """first for both widths: the target's [noisy, control] tokens through the 128-wide linear, the references'
        through its image half and bias (the control half reaches the target's tokens only)."""

        def forward(self, tokens):
            if tokens.shape[-1] == 128:
                return wide(tokens)
            return F.linear(tokens, wide.weight[:, :64], wide.bias)

    reference.first = First()
    src = [e.process(e.latents["source"])]
    ctrl = e.process(e.latents["control"]).reshape(1, 16, 12, 16)
    worst, scale = 0.0, 0.0
    with torch.no_grad():
        for x, ts, ctx, out in calls:
            want = krea2edit_original.krea2_edit_forward(reference, torch.cat([x.float().reshape(1, 16, 12, 16), ctrl], 1), ts.float(),
                                           ctx.float(), src, {}, ref_boost=2.0, ref_position=e.beside, pos_mode="stride1")
            worst = max(worst, float((out.float().reshape(want.shape) - want).abs().max()))
            scale = max(scale, float(want.abs().max()))
    assert valid[0] and executor.success and "graph" in kept and len(calls) == 3 \
        and worst <= tolerance(calls[0][0].dtype) * scale, (len(calls), worst, scale)


def test_grounded_encode_gives_the_originals_tokens_through_cores_krea2_tokenizer(bcnodes, krea2edit_original, edit):
    """One image resized, two images, a custom system prompt, grounding_px 0, no image; braces in the system prompt are
    text."""
    import torch
    from comfy.text_encoders.krea2 import Krea2Tokenizer

    e = edit
    tokenizer = Krea2Tokenizer()
    clip = types.SimpleNamespace(tokenize=lambda text, **kw: tokenizer.tokenize_with_weights(text, **kw),
                                 encode_from_tokens_scheduled=lambda tokens: tokens)
    encode = bcnodes["krea2_identity_edit"].NODE_CLASS_MAPPINGS["BC_Krea2EditGroundedEncode"]().encode
    original = krea2edit_original.Krea2EditGroundedEncode().encode

    def flat(tokens):
        return [t[0]["data"] if isinstance(t[0], dict) else t[0] for chunk in tokens["qwen3vl_4b"] for t in chunk]

    def same(a, b):
        """The same ids; the same images within 1e-6 (core's area resize sums by the tensor's memory layout: a frame and
        a batch of one differ in the last bit)."""
        a, b = flat(a), flat(b)
        return len(a) == len(b) and all(torch.allclose(x, y, atol=1e-6, rtol=0) if torch.is_tensor(x) else x == y
                                        for x, y in zip(a, b))

    prompts = [("make it night", e.big, None, 768, ""), ("put her into the scene", e.big, e.small_image, 768, "  Keep the face.  "),
               ("x", e.small_image, None, 0, ""), ("a cat", None, None, 768, "")]
    matched = [same(encode(clip, *p)[0], original(clip, *p)[0]) for p in prompts]
    braces = flat(encode(clip, "x", e.small_image, None, 768, "describe {the face}")[0])
    turn = flat(tokenizer.tokenize_with_weights("<|im_start|>system\ndescribe {the face}<|im_end|>"))
    assert all(matched) and braces[:len(turn)] == turn, (matched, braces[:len(turn)], turn)
