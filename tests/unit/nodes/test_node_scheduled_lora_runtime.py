"""Scheduled Lora Loader and Scheduled Lora Stack on the bypass engine (libs/bypass_lora.py), in this process
(comfy_runtime), on a tiny real Z-Image with diffusers-named LoRAs (to_q / to_k / to_v on slices of the fused
attention.qkv, to_out.0 with a .diff on its Linear, so a scheduled row runs a difference beside its module too).

The engine, a model call at a time (its APPLY_MODEL wrapper publishing the strengths): a scheduled row at the call's
strength gives what the LoRA merged at that strength gives (each slice and the difference); at strength 0 the base
outputs exactly; an uncond factor scales the uncond chunk of the batch only; run outside a model call, an error; a
scheduled row with a patch that cannot run beside its weight (a norm's .diff) is refused, naming the key; a .diff beside
a quantized model's Linear (core's mixed-precision layer, not a torch.nn.Linear) runs.

Through ComfyUI's executor: Scheduled Lora Loader at early 0.7 / mid 0 / late 0 with the boundary between steps 2 and 3
of a 4-step euler run gives, in one KSampler, what two KSamplerAdvanced runs give (steps 0-2 with the LoRA merged at 0.7
by Lora Loader (Key Fix), steps 2-4 without it); the run prints the LoRA's strength at each step. A constant strength is
the merged LoRA exactly (Lora Loader (Key Fix)). The stack with one slot gives the loader's latent exactly; with every
slot None or at 0 it is the model connected."""

import os
import types

import pytest

from _prompt import N

PREFIX = "diffusion_model.layers.0.attention"
LORA = "zimage_sched.safetensors"


@pytest.fixture(scope="module")
def sched(comfy_runtime, bcnodes, tiny_zimage):
    """The tiny Z-Image, its LoRA (q / k / v / out pairs and a .diff on out) saved as zimage_sched in comfy_runtime's
    loras folder, the same with a norm's .diff, an input x and the base outputs on it."""
    import comfy.lora
    import folder_paths
    import torch
    from safetensors.torch import save_file

    loras = folder_paths.get_folder_paths("loras")[0]
    os.makedirs(loras, exist_ok=True)
    patcher = tiny_zimage()
    attention = patcher.model.diffusion_model.layers[0].attention
    dim = attention.out.weight.shape[0]
    generator = torch.Generator().manual_seed(4)
    lora = {}
    for name in ("to_q", "to_k", "to_v", "to_out.0"):
        lora[f"{PREFIX}.{name}.lora_A.weight"] = torch.randn(4, dim, generator=generator) * 0.1
        lora[f"{PREFIX}.{name}.lora_B.weight"] = torch.randn(dim, 4, generator=generator) * 0.1
    lora[f"{PREFIX}.out.diff"] = torch.randn(dim, dim, generator=generator) * 0.01
    save_file(lora, os.path.join(loras, LORA))
    norm = {**lora, "diffusion_model.layers.0.attention_norm1.diff": torch.randn(dim, generator=generator) * 0.1}
    x = torch.randn(2, 5, dim, generator=generator)
    return types.SimpleNamespace(patcher=patcher, attention=attention, qkv=attention.qkv, out=attention.out, dim=dim,
                                 lora=lora, norm=norm, x=x, base_qkv=attention.qkv(x), base_out=attention.out(x),
                                 lib=bcnodes["libs.bypass_lora"], fix_keys=bcnodes["libs.lora_keys"].fix_keys,
                                 key_map=comfy.lora.model_lora_keys_unet(patcher.model, {}))


def patches_of(s, tensors):
    import comfy.lora
    import comfy.lora_convert

    converted = comfy.lora_convert.convert_lora(dict(tensors))
    renamed = s.fix_keys(converted, s.key_map).renamed
    return comfy.lora.load_lora({renamed.get(k, k): v for k, v in converted.items()}, s.key_map)


def at(s, strength):
    """qkv and out on x with the LoRA merged at `strength`: core's calculate_weight in float32 (patch_model merges in
    lora_compute_dtype, half precision on the CPU)."""
    import comfy.lora
    import comfy.utils
    import torch
    import torch.nn.functional as F

    m = s.patcher.clone()
    m.add_patches(patches_of(s, s.lora), strength)
    weights = {key: comfy.lora.calculate_weight(m.patches[key], comfy.utils.get_attr(s.patcher.model, key).detach().clone(),
                                                 key, intermediate_dtype=torch.float32) for key in m.patches}
    return (F.linear(s.x, weights[f"{PREFIX}.qkv.weight"], s.qkv.bias),
            F.linear(s.x, weights[f"{PREFIX}.out.weight"], s.out.bias))


def called(s, model, sigma, chunks=(0,), inputs=None):
    """qkv and out on `inputs` (default x) inside one model call at `sigma` on x (the APPLY_MODEL wrapper publishing the
    strengths)."""
    import comfy.patcher_extension
    import torch

    wrapper = model.get_wrappers(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "bc_bypass_lora")[0]
    inputs = s.x if inputs is None else inputs
    model.inject_model()
    try:
        return wrapper(lambda *a, **k: (s.qkv(inputs), s.out(inputs)), s.x, torch.tensor([sigma] * s.x.shape[0]),
                       transformer_options={"cond_or_uncond": list(chunks)})
    finally:
        model.eject_model()


def scheduled_row(s):
    """0.7 from sigma 0.5 up, 0 below."""
    return s.lib.Row("Test", "sched", 0.0, schedule=lambda sigma, run: 0.7 if sigma >= 0.5 else 0.0)


def halved(s):
    """The LoRA at 0.7 with an uncond factor of 0.5."""
    model = s.patcher.clone()
    s.lib.add_bypass(model, patches_of(s, s.lora), s.lib.Row("Test", "uncond", 0.7, uncond_factor=0.5))
    return model


def test_engine_a_scheduled_row_at_the_call_strength_gives_the_lora_merged_at_it_at_0_the_base(sched):
    """The q / k / v slices and the .diff beside its Linear; at 0 the base outputs exactly."""
    import torch

    scheduled = sched.patcher.clone()
    sched.lib.add_bypass(scheduled, patches_of(sched, sched.lora), scheduled_row(sched))
    q7, o7 = at(sched, 0.7)
    (q_on, o_on), (q_off, o_off) = called(sched, scheduled, 0.8), called(sched, scheduled, 0.2)
    assert torch.allclose(q_on, q7, atol=1e-5), (q_on - q7).abs().max()
    assert torch.allclose(o_on, o7, atol=1e-5), (o_on - o7).abs().max()
    assert torch.equal(q_off, sched.base_qkv) and torch.equal(o_off, sched.base_out)


def test_engine_an_uncond_factor_scales_the_uncond_chunk_only(sched):
    import torch

    (q_mix, _), (q7, _), (q35, _) = called(sched, halved(sched), 0.5, chunks=(0, 1)), at(sched, 0.7), at(sched, 0.35)
    assert torch.allclose(q_mix[0], q7[0], atol=1e-5)
    assert torch.allclose(q_mix[1], q35[1], atol=1e-5)


def test_engine_a_module_input_folding_k_rows_into_each_batch_item_gets_each_item_strength(sched):
    """Krea 2's text fusion; rows that are no multiple of the batch are an error."""
    import torch

    model, x = halved(sched), sched.x
    folded = torch.cat([x[:1].expand(3, -1, -1), x[1:].expand(3, -1, -1)])  # (2, 3, 5, dim) folded batch-major
    (q_fold, _), (q7, _), (q35, _) = called(sched, model, 0.5, chunks=(0, 1), inputs=folded), at(sched, 0.7), at(sched, 0.35)
    assert torch.allclose(q_fold[:3], q7[0].expand(3, -1, -1), atol=1e-5)
    assert torch.allclose(q_fold[3:], q35[1].expand(3, -1, -1), atol=1e-5)
    with pytest.raises(RuntimeError) as odd:
        called(sched, model, 0.5, chunks=(0, 1), inputs=x[:1].expand(3, -1, -1))
    assert str(odd.value) == ("a module output of 3 rows for a strength per chunk of a batch of 2: uncond_factor needs "
                              "module inputs with the batch first (or folded into the first dimension, batch-major).")


def test_engine_a_scheduled_row_run_outside_a_model_call_is_an_error(sched):
    scheduled = sched.patcher.clone()
    sched.lib.add_bypass(scheduled, patches_of(sched, sched.lora), scheduled_row(sched))
    scheduled.inject_model()
    try:
        with pytest.raises(RuntimeError) as outside:
            sched.qkv(sched.x)
    finally:
        scheduled.eject_model()
    assert str(outside.value) == "Test: sched ran outside a sampler's model call, where its strength is not known."


def test_engine_a_norm_diff_cannot_run_beside_its_layer_refused_naming_the_key_and_the_layer(sched):
    norm_class = type(sched.patcher.model.diffusion_model.layers[0].attention_norm1).__name__
    with pytest.raises(ValueError) as refused:
        sched.lib.add_bypass(sched.patcher.clone(), patches_of(sched, sched.norm), scheduled_row(sched))
    assert str(refused.value) == (
        f"Test: sched: the difference on a {norm_class} at diffusion_model.layers.0.attention_norm1.weight cannot run "
        "beside its layer, so its strength cannot change during a run: load the LoRA with a constant strength.")


def test_engine_a_diff_beside_a_quantized_model_linear_runs_as_the_difference_merged(sched):
    """Core's mixed-precision layer is a torch.nn.Module named Linear, not a torch.nn.Linear; the .diff runs as the
    difference merged at the call's strength."""
    import comfy.ops
    import comfy.patcher_extension
    import torch
    import torch.nn.functional as F

    x, dim = sched.x, sched.dim
    mixed = comfy.ops.mixed_precision_ops({}, torch.float32).Linear(dim, dim, bias=False)  # out has no bias
    mixed.load_state_dict({"weight": sched.out.weight.detach().clone()})
    diff = torch.randn(dim, dim, generator=torch.Generator().manual_seed(8)) * 0.01
    # put back by hand: monkeypatch's undo deletes a submodule it replaced (torch keeps it in _modules, not __dict__)
    sched.attention.out = mixed
    try:
        quantized = sched.patcher.clone()
        sched.lib.add_bypass(quantized, {f"{PREFIX}.out.weight": ("diff", (diff,))}, scheduled_row(sched))
        wrapper = quantized.get_wrappers(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "bc_bypass_lora")[0]
        quantized.inject_model()
        try:
            mixed_on = wrapper(lambda *a, **k: mixed(x), x, torch.tensor([0.8] * x.shape[0]),
                               transformer_options={"cond_or_uncond": [0]})
        finally:
            quantized.eject_model()
    finally:
        sched.attention.out = sched.out
    assert torch.allclose(mixed_on, F.linear(x, sched.out.weight + 0.7 * diff), atol=1e-5)


def stack_slots(**changes):
    """Scheduled Lora Stack's four slots: zimage_sched in slot 1 at early 0.7 / mid 0 / late 0, the others None."""
    slots = {}
    for i in range(1, 5):
        slots.update({f"lora_{i}": LORA if i == 1 else "None", f"strength_early_{i}": 0.7, f"strength_mid_{i}": 0.0,
                      f"strength_late_{i}": 0.0, f"uncond_factor_{i}": 1.0})
    return {**slots, **changes}


@pytest.fixture(scope="module")
def runs(comfy_runtime, sched, sampling_test_nodes, stand_in_vae, log_lines):
    """The five prompts through the executor, each latent kept under its tag (scheduled, split, constant, merged,
    stack), the lines logged; the schedule's sigmas and the boundary."""
    import comfy.samplers
    import torch

    sampling = sched.patcher.get_model_object("model_sampling")
    sigmas = comfy.samplers.calculate_sigmas(sampling, "simple", 4).tolist()
    boundary = (sigmas[1] + sigmas[2]) / 2
    caption = torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(1))
    kept = {}
    latent = {"4": N("EmptySD3LatentImage", width=64, height=64, batch_size=1)}

    def sampler(model, tag):
        return {"5": N("KSampler", model=model, seed=3, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple",
                       positive=["2", 0], negative=["2", 0], latent_image=["4", 0], denoise=1.0),
                "k": N("BCTest_DKeep", tag=tag, latent=["5", 0])}

    def loader(early, mid, late, block_weights=""):
        return N("BC_ScheduledLoraLoader", model=["1", 0], lora_name=LORA, strength_early=early, strength_mid=mid,
                 strength_late=late, uncond_factor=1.0, sigma_early_end=boundary, sigma_late_start=0.0, blend=0.0,
                 block_weights=block_weights)

    def advanced(model, latent_in, start, end, noise, leftover):
        return N("KSamplerAdvanced", model=model, add_noise="enable" if noise else "disable", noise_seed=3, steps=4,
                 cfg=1.0, sampler_name="euler", scheduler="simple", positive=["2", 0], negative=["2", 0],
                 latent_image=latent_in, start_at_step=start, end_at_step=end,
                 return_with_leftover_noise="enable" if leftover else "disable")

    merged = N("BC_LoraLoaderKeyFix", model=["1", 0], lora_name=LORA, strength=0.7)
    with pytest.MonkeyPatch.context() as mp:
        base = sampling_test_nodes(mp, sched.patcher, caption, stand_in_vae(frames=False), kept)
        prompts = [{**base, **latent, "s": loader(0.7, 0.0, 0.0), **sampler(["s", 0], "scheduled")},
                   {**base, **latent, "m": merged, "a": advanced(["m", 0], ["4", 0], 0, 2, True, True),
                    "b": advanced(["1", 0], ["a", 0], 2, 10000, False, False),
                    "k": N("BCTest_DKeep", tag="split", latent=["b", 0])},
                   {**base, **latent, "s": loader(0.7, 0.7, 0.7, "other:1"), **sampler(["s", 0], "constant")},
                   {**base, **latent, "m": merged, **sampler(["m", 0], "merged")},
                   {**base, **latent, "s": N("BC_ScheduledLoraStack", model=["1", 0], sigma_early_end=boundary,
                                             sigma_late_start=0.0, blend=0.0, block_weights="", **stack_slots()),
                    **sampler(["s", 0], "stack")}]
        printed = []
        for i, prompt in enumerate(prompts):
            with log_lines() as lines:
                executor, valid = comfy_runtime.run(prompt)
            assert valid[0], valid[1]
            assert executor.success, [m for m in executor.status_messages if m[0] == "execution_error"]
            if i == 0:
                printed = [line for line in lines if "strength at steps" in line]
    return types.SimpleNamespace(kept=kept, printed=printed, sigmas=sigmas, boundary=boundary)


def test_loader_one_run_prints_the_lora_strength_at_each_step_with_its_sigma(runs):
    want = ", ".join(f"{s:.3g}" for s in runs.sigmas[:-1])
    assert runs.printed[:1] == [f"[BCNodes] Scheduled Lora Loader: zimage_sched.safetensors: strength at steps 1-4 "
                                f"(sigma {want}): 0.7, 0.7, 0, 0"], runs.printed


def test_loader_early_07_mid_0_late_0_in_one_ksampler_gives_two_ksampler_advanced_runs(runs):
    """Steps 0-2 with the LoRA merged at 0.7, steps 2-4 without it."""
    import torch

    gap = (runs.kept["scheduled"] - runs.kept["split"]).abs().max()
    assert torch.allclose(runs.kept["scheduled"], runs.kept["split"], atol=1e-4), gap


def test_loader_a_constant_strength_beside_the_weights_gives_the_lora_merged_by_the_key_fix_loader(runs):
    import torch

    gap = (runs.kept["constant"] - runs.kept["merged"]).abs().max()
    assert torch.allclose(runs.kept["constant"], runs.kept["merged"], atol=1e-4), gap


def test_stack_one_slot_gives_the_loader_latent_exactly(runs):
    import torch

    assert torch.equal(runs.kept["stack"], runs.kept["scheduled"])


def test_stack_every_slot_none_or_at_0_gives_the_model_connected(bcnodes, runs, sched):
    stack = bcnodes["scheduled_lora"].ScheduledLoraStack()
    assert stack.load(sched.patcher, runs.boundary, 0.0, 0.0, "", **stack_slots(lora_1="None")) == (sched.patcher,)
    assert stack.load(sched.patcher, runs.boundary, 0.0, 0.0, "", **stack_slots(strength_early_1=0.0)) == (sched.patcher,)
