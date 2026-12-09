"""Lora Loader (Unmerged) and Power Lora Loader (Unmerged), in this process (comfy_runtime), on a tiny real Z-Image
(tiny_zimage: core's ZImage config, Lumina 2 NextDiT) with diffusers-named LoRAs: to_q / to_k / to_v, which core's key
map points at slices of the fused attention.qkv weight, to_out.0 on the plain out Linear, and a .diff on
attention_norm1 (not an adapter).

Core's bypass loader (comfy.sd.load_bypass_lora_for_models) drops the three slice keys. Through the node every adapter
runs beside its weight: injected, qkv and out give what their weights with the LoRA merged give (each slice its own
LoRA), the .diff is a merged patch, no weight changes, and an eject gives the base outputs back exactly, twice over; the
adapters' device copies are dropped on eject. A second loader on the first's output adds its LoRA to the same slice
(both apply), the first loader's model keeps its own LoRA only, and Power Lora Loader (Unmerged)'s two rows give the
chained loaders' outputs, on one clone of the model connected (the clone-per-row chain's adapters, patches and outputs
bit for bit; a record of the output that survives the garbage collector). ComfyUI's model management switches between
them (load_models_gpu detaches the loaded clone and injects the one it loads). An adapter with its own forward
(GLoRA-like: it shifts the input) changes its slice only. A LoRA whose difference does not fit its slice stops
Lora Loader (Unmerged), Power Lora Loader (Unmerged) and Scheduled Lora Loader, naming it (libs/lora_fit.py).

Core's bypass hook puts the adapter weights on comfy.model_management.get_torch_device(), the CPU here (--cpu)."""

import logging
import os
import types

import pytest

PREFIX = "diffusion_model.layers.0.attention"
NORM_DIFF = "diffusion_model.layers.0.attention_norm1.weight"
POWER_ROWS = {"lora_1": {"on": True, "lora": "zimage_qkv.safetensors", "strength": 0.7},
              "lora_2": {"on": True, "lora": "zimage_q.safetensors", "strength": 0.5}}


def pairs(names, dim, generator):
    """A LoRA pair (down, up) per module, x 0.1; to_k with an alpha of 2 (scale 2 / rank 4)."""
    import torch

    lora = {}
    for name in names:
        lora[f"{PREFIX}.{name}.lora_A.weight"] = torch.randn(4, dim, generator=generator) * 0.1
        lora[f"{PREFIX}.{name}.lora_B.weight"] = torch.randn(dim, 4, generator=generator) * 0.1
    if "to_k" in names:
        lora[f"{PREFIX}.to_k.alpha"] = torch.tensor(2.0)
    return lora


@pytest.fixture(scope="module")
def zimage(comfy_runtime, bcnodes, tiny_zimage, log_lines):
    """The tiny Z-Image, the LoRA files in comfy_runtime's loras folder (zimage_qkv: q / k / v / out + the norm's
    .diff; zimage_q: q), an input x and the outputs the merged weights give; Lora Loader (Unmerged)'s model with
    zimage_qkv at 0.7 (`one`, with the lines its load logged) and zimage_q at 0.5 on top (`two`)."""
    import comfy.lora
    import folder_paths
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file

    loras = folder_paths.get_folder_paths("loras")[0]
    os.makedirs(loras, exist_ok=True)
    patcher = tiny_zimage()
    attention = patcher.model.diffusion_model.layers[0].attention
    qkv, out = attention.qkv, attention.out
    dim = out.weight.shape[0]
    generator = torch.Generator().manual_seed(3)
    first = pairs(("to_q", "to_k", "to_v", "to_out.0"), dim, generator)
    first[NORM_DIFF.replace(".weight", ".diff")] = torch.randn(dim, generator=generator) * 0.1
    second = pairs(("to_q",), dim, generator)
    save_file(first, os.path.join(loras, "zimage_qkv.safetensors"))
    save_file(second, os.path.join(loras, "zimage_q.safetensors"))

    def delta(lora, name, strength):
        down, up = lora[f"{PREFIX}.{name}.lora_A.weight"], lora[f"{PREFIX}.{name}.lora_B.weight"]
        alpha = lora.get(f"{PREFIX}.{name}.alpha")
        return strength * (alpha.item() / down.shape[0] if alpha is not None else 1.0) * up @ down

    x = torch.randn(2, 5, dim, generator=generator)
    loader = bcnodes["lora_key_fix"].UnmergedLoraLoader()
    with log_lines() as printed:
        (one,) = loader.load(patcher, "zimage_qkv.safetensors", 0.7)
    (two,) = loader.load(one, "zimage_q.safetensors", 0.5)
    return types.SimpleNamespace(
        patcher=patcher, qkv=qkv, out=out, dim=dim, x=x, first=first, loras=loras, loader=loader,
        power=bcnodes["power_lora_loader"].UnmergedPowerLoraLoader(), one=one, two=two, printed=printed, base_qkv=qkv(x), base_out=out(x),
        one_qkv=F.linear(x, qkv.weight + torch.cat([delta(first, p, 0.7) for p in ("to_q", "to_k", "to_v")])),
        one_out=F.linear(x, out.weight + delta(first, "to_out.0", 0.7), out.bias),
        two_qkv=F.linear(x, qkv.weight + torch.cat([delta(first, "to_q", 0.7) + delta(second, "to_q", 0.5),
                                                    delta(first, "to_k", 0.7), delta(first, "to_v", 0.7)])),
        lib=bcnodes["libs.bypass_lora"], fix_keys=bcnodes["libs.lora_keys"].fix_keys,
        key_map=comfy.lora.model_lora_keys_unet(patcher.model, {}))


def injected(z, model, module):
    """`module`'s output on x with `model` injected, then ejected."""
    model.inject_model()
    try:
        return module(z.x)
    finally:
        model.eject_model()


def base_back(z):
    import torch

    return torch.equal(z.qkv(z.x), z.base_qkv) and torch.equal(z.out(z.x), z.base_out)


def power(z, **rows):
    return z.power.load_loras(**rows)[0]


def chained(z):
    """The structure before: a clone per row, each row's adapters added onto the previous row's clone."""
    import comfy.lora
    import comfy.lora_convert
    import comfy.utils

    last = z.patcher
    for name, strength in (("zimage_qkv", 0.7), ("zimage_q", 0.5)):
        lora = comfy.lora_convert.convert_lora(comfy.utils.load_torch_file(os.path.join(z.loras, f"{name}.safetensors"),
                                                                           safe_load=True))
        renamed = z.fix_keys(lora, z.key_map).renamed
        last = last.clone()
        z.lib.add_bypass(last, comfy.lora.load_lora({renamed.get(k, k): v for k, v in lora.items()}, z.key_map),
                         z.lib.Row("chain", name, strength))
    return last


def test_core_bypass_loader_drops_the_three_q_k_v_slice_keys(caplog, zimage):
    import comfy.sd

    caplog.set_level(logging.INFO)
    comfy.sd.load_bypass_lora_for_models(zimage.patcher, None, dict(zimage.first), 0.7, 0)
    dropped = [line for line in caplog.messages if line.startswith("[BypassLoRA] Adapter key not in model state_dict")]
    assert len(dropped) == 3, caplog.messages


def test_four_adapters_beside_their_weights_three_on_qkv_slices_the_norm_diff_merged_and_named(zimage):
    assert set(zimage.one.patches) == {NORM_DIFF}
    assert zimage.printed[-1] == ("[BCNodes] Lora Loader (Unmerged): zimage_qkv.safetensors: 4 patches beside their layers "
                                  "(3 on a slice of a fused weight), 1 merged (not on a Linear or conv layer): "
                                  "diffusion_model.layers.0.attention_norm1.weight")
    assert not any("not loaded" in line.lower() for line in zimage.printed), zimage.printed


def test_injected_each_slice_and_out_give_the_merged_outputs_ejected_the_base_ones_twice_no_weight_changed(zimage):
    import torch

    weights = zimage.qkv.weight.clone(), zimage.out.weight.clone()
    cycles = [torch.allclose(injected(zimage, zimage.one, zimage.qkv), zimage.one_qkv, atol=1e-5)
              and torch.allclose(injected(zimage, zimage.one, zimage.out), zimage.one_out, atol=1e-5) and base_back(zimage)
              for _ in range(2)]
    assert cycles == [True, True]
    assert torch.equal(zimage.qkv.weight, weights[0]) and torch.equal(zimage.out.weight, weights[1])


def test_each_hook_runs_its_own_adapter_copy_made_on_inject_dropped_on_eject_no_apply_model_wrapper(zimage):
    """The shared adapters never change; a constant row needs no APPLY_MODEL wrapper."""
    import comfy.patcher_extension

    one = zimage.one
    bypass = one.get_injections("bc_bypass_lora")[0]
    stored = [a.adapter.weights for a in bypass.adapters]
    one.inject_model()
    copies = [h.adapter for h in bypass.hooks]
    one.eject_model()
    assert len(copies) == 4 and all(c is not a.adapter for c, a in zip(copies, bypass.adapters))
    assert bypass.hooks == []
    assert all(a.adapter.weights is s for a, s in zip(bypass.adapters, stored))
    assert not one.get_wrappers(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "bc_bypass_lora")


def test_chained_both_loras_on_the_q_slice_the_first_model_keeps_its_own_lora_only(zimage):
    import torch

    assert torch.allclose(injected(zimage, zimage.two, zimage.qkv), zimage.two_qkv, atol=1e-5)
    assert torch.allclose(injected(zimage, zimage.two, zimage.out), zimage.one_out, atol=1e-5)
    assert base_back(zimage)
    assert torch.allclose(injected(zimage, zimage.one, zimage.qkv), zimage.one_qkv, atol=1e-5)
    assert base_back(zimage)


def test_power_two_rows_give_the_chained_loaders_outputs_one_line_for_the_row_that_merges(caplog, zimage):
    """A console line only for the row that merges a patch (its norm's .diff), naming it."""
    import torch

    caplog.set_level(logging.INFO)
    rows = power(zimage, model=zimage.patcher, **POWER_ROWS)
    assert torch.allclose(injected(zimage, rows, zimage.qkv), zimage.two_qkv, atol=1e-5)
    assert torch.allclose(injected(zimage, rows, zimage.out), zimage.one_out, atol=1e-5)
    assert base_back(zimage)
    assert [line for line in caplog.messages if line.startswith("[BCNodes]")] == [
        "[BCNodes] Power Lora Loader (Unmerged): zimage_qkv.safetensors: 4 patches beside their layers (3 on a slice "
        "of a fused weight), 1 merged (not on a Linear or conv layer): diffusion_model.layers.0.attention_norm1.weight"]


def test_power_rows_on_one_clone_give_the_clone_per_row_chain_bit_for_bit(same, zimage):
    """The adapters (module, strength, slice, weights, in row order), the merged patches and the outputs."""
    import torch

    rows, chain = power(zimage, model=zimage.patcher, **POWER_ROWS), chained(zimage)
    outputs = [torch.equal(injected(zimage, rows, m), injected(zimage, chain, m)) for m in (zimage.qkv, zimage.out)]
    # compared once both were injected: core's hook sets fields on an adapter at its first inject
    held, chain_held = rows.get_injections("bc_bypass_lora")[0].adapters, chain.get_injections("bc_bypass_lora")[0].adapters
    assert len(held) == len(chain_held) == 5
    for a, b in zip(held, chain_held):
        assert a.module is b.module and (a.row.strength, a.offset) == (b.row.strength, b.offset) and same(a.adapter, b.adapter)
    assert same(rows.patches, chain.patches)
    assert outputs == [True, True] and base_back(zimage)


def test_power_two_rows_one_clone_below_the_model_connected_keeps_the_record(tracked_after_gc, zimage):
    """ComfyUI's record of the output follows it to the model connected when the garbage collector frees it."""
    tracked, below = tracked_after_gc(lambda: power(zimage, model=zimage.patcher, **POWER_ROWS), zimage.patcher)
    assert below and tracked is zimage.patcher


def test_power_control_a_clone_per_row_loses_the_record(tracked_after_gc, zimage):
    tracked, below = tracked_after_gc(lambda: chained(zimage), zimage.patcher)
    assert not below and tracked is None


def test_load_models_gpu_switches_the_lora_stacks_of_one_model(zimage):
    """two -> base -> one -> unloaded."""
    import comfy.model_management as mm
    import torch

    try:
        mm.load_models_gpu([zimage.two])
        loaded_two = zimage.qkv(zimage.x)
        mm.load_models_gpu([zimage.patcher])
        loaded_base = zimage.qkv(zimage.x)
        mm.load_models_gpu([zimage.one])
        loaded_one = zimage.qkv(zimage.x)
    finally:
        mm.unload_all_models()
    assert torch.allclose(loaded_two, zimage.two_qkv, atol=1e-5)
    assert torch.equal(loaded_base, zimage.base_qkv)
    assert torch.allclose(loaded_one, zimage.one_qkv, atol=1e-5)
    assert base_back(zimage)


def test_an_adapter_with_its_own_forward_on_the_k_slice_changes_that_slice_only(zimage):
    """GLoRA-like: f(x + a) + b."""
    import torch
    import torch.nn.functional as F
    from comfy.weight_adapter import WeightAdapterBase

    class Shift(WeightAdapterBase):
        """An adapter with its own bypass forward that changes the module's input, as GLoRA does: f(x + a) + b."""

        def __init__(self, a, b):
            self.loaded_keys, self.weights, self.a, self.b = set(), [], a, b

        def bypass_forward(self, org_forward, x, *args, **kwargs):
            return org_forward(x + self.a, *args, **kwargs) + self.b

    dim, generator = zimage.dim, torch.Generator().manual_seed(5)
    a, b = torch.randn(dim, generator=generator), torch.randn(dim, generator=generator)
    shifted = zimage.patcher.clone()
    zimage.lib.add_bypass(shifted, {(f"{PREFIX}.qkv.weight", (0, dim, dim)): Shift(a, b)}, zimage.lib.Row("test", "shift"))
    expected = zimage.base_qkv.clone()
    expected[..., dim:2 * dim] = F.linear(zimage.x + a, zimage.qkv.weight[dim:2 * dim]) + b
    assert torch.allclose(injected(zimage, shifted, zimage.qkv), expected, atol=1e-5)
    assert base_back(zimage)


def test_a_constant_row_diff_and_bias_difference_on_a_linear_run_beside_it_as_merged(zimage):
    """No weight patch; as merging them at the strength would give; ejected, the base output."""
    import torch
    import torch.nn.functional as F

    ada = zimage.patcher.model.diffusion_model.layers[0].adaLN_modulation[0]  # a Linear with a bias
    ada_key = "diffusion_model.layers.0.adaLN_modulation.0"
    generator = torch.Generator().manual_seed(6)
    diff = torch.randn(ada.weight.shape, generator=generator) * 0.01
    diff_b = torch.randn(ada.bias.shape, generator=generator) * 0.1
    signal = torch.randn(2, ada.weight.shape[1], generator=generator)
    beside = zimage.patcher.clone()
    applied = zimage.lib.add_bypass(beside, {f"{ada_key}.weight": ("diff", (diff,)), f"{ada_key}.bias": ("diff", (diff_b,))},
                                    zimage.lib.Row("Test", "diffs", 0.7))
    beside.inject_model()
    try:
        ran = ada(signal)
    finally:
        beside.eject_model()
    assert (applied.bypass, applied.merged, applied.missed) == (2, [], [])
    assert beside.patches == {}
    assert torch.allclose(ran, F.linear(signal, ada.weight + 0.7 * diff, ada.bias + 0.7 * diff_b), atol=1e-5)
    assert torch.equal(ada(signal), F.linear(signal, ada.weight, ada.bias))


@pytest.mark.parametrize("loader", ["Lora Loader (Unmerged)", "Power Lora Loader (Unmerged)", "Scheduled Lora Loader"])
def test_a_lora_of_another_models_shapes_stops_every_bypass_loader_naming_the_misfit(bcnodes, zimage, loader):
    """to_k's difference, 512 x 128, has as many values as its 256 x 256 slice of qkv, but beside the layer the sampler
    would stop on its matmul; to_out.0's fits. The node stops before anything is applied."""
    import torch
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(8)
    other = pairs(("to_out.0",), zimage.dim, generator)
    other[f"{PREFIX}.to_k.lora_A.weight"] = torch.randn(4, zimage.dim // 2, generator=generator)
    other[f"{PREFIX}.to_k.lora_B.weight"] = torch.randn(2 * zimage.dim, 4, generator=generator)
    save_file(other, os.path.join(zimage.loras, "zimage_other_model.safetensors"))
    with pytest.raises(ValueError) as refused:
        if loader == "Power Lora Loader (Unmerged)":
            power(zimage, model=zimage.patcher, lora_1={"on": True, "lora": "zimage_other_model.safetensors",
                                                        "strength": 1.0})
        elif loader == "Scheduled Lora Loader":
            bcnodes["scheduled_lora"].ScheduledLoraLoader().load(zimage.patcher, "zimage_other_model.safetensors", 1.0,
                                                                 0.5, 0.0, 1.0, 0.85, 0.35, 0.05, "")
        else:
            zimage.loader.load(zimage.patcher, "zimage_other_model.safetensors", 1.0)
    assert str(refused.value) == (
        f"{loader}: zimage_other_model.safetensors does not fit this model: 1 of its 2 patches have another shape than "
        f"the weight they go on ({PREFIX}.qkv.weight 512x128 on 256x256). It is a LoRA for another model whose layer "
        "names this one shares: pick the LoRA made for this model, or remove it.")


def test_a_dora_file_is_an_error_naming_it_and_the_loaders_that_merge_it(zimage):
    """Bypass mode has no weight to take its magnitude from, so the node stops before applying anything."""
    import torch
    from safetensors.torch import save_file

    dora = pairs(("to_out.0",), zimage.dim, torch.Generator().manual_seed(7))
    dora[f"{PREFIX}.to_out.0.dora_scale"] = torch.ones(zimage.dim, 1)
    save_file(dora, os.path.join(zimage.loras, "zimage_dora.safetensors"))
    with pytest.raises(ValueError) as refused:
        zimage.loader.load(zimage.patcher, "zimage_dora.safetensors", 1.0)
    assert str(refused.value) == (
        "Lora Loader (Unmerged): zimage_dora.safetensors is a DoRA (1 modules carry a magnitude, .dora_scale), which "
        "bypass mode cannot apply: it has no weight to take the magnitude from. Load it with a loader that merges it: "
        "Lora Loader (Key Fix), Power Lora Loader, or Scheduled Lora Loader at a constant strength.")
