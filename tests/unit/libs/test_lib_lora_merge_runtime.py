"""The pack's merge (libs/lora_merge.py) against core's own add_patches, on core's ModelPatcher, LowVramPatch and
ModelPatcherDynamic, in this process.

Precision (Comfy-Org/ComfyUI #17690). A bfloat16 Linear (core's manual_cast op) with two LoRAs whose changes are below
half a bfloat16 step on most weights, merged one after the other on a clone: one merged adapter holds both. A full load
(patch_weight_to_device) gives core's weight bit for bit. Patched as dynamic VRAM and low-VRAM loading patch it
(LowVramPatch on the weight cast to bfloat16) it gives the full load's weight bit for bit, with the LoRA compute dtype
float32 and float16; core's own patches there do not (control). Given the weight at the LoRA compute dtype (core summing
there itself, as a fix of #17690 would), the merge is core's own chain bit for bit: nothing stacks. A real low-VRAM load
(patch_model with no memory) runs the layer as the full load does. On a float8 weight the merge keeps the LoRA's change
on average through core's stochastic requantization (the projection of the change on the LoRA's within 5% of 1 on a
512 x 512 weight, as the full load's), where core's own patches lose a large part; the same call twice gives the same
weight. A merge onto a clone whose key ends with the pack's adapter extends it and leaves the parent's adapter as it was.

Parameters of modules with child layers (#18184): a .diff on a tiny real Wan's blocks.0.modulation (the block holds the
modulation and its layers). The pack does not apply it: after the merge, ModelPatcher.load() (full, low-VRAM, dynamic
loaded twice) leaves the modulation as it is, as with core's own add_patches, and the merge logs one console line naming
the key; nothing else is put on the patcher. When core applies such patches in its load itself (PR #18193's change, put
in for the check by replacing ModelPatcher.load), the merged patch is applied once."""

import logging
import types
import unittest.mock

import pytest

KEY = "lin.weight"
MOD_KEY = "diffusion_model.blocks.0.modulation"


@pytest.fixture(scope="module")
def lib(bcnodes):
    return bcnodes["libs.lora_merge"]


def patcher_for(dtype, size=64):
    """A ModelPatcher on the CPU over one bias-less Linear (core's manual_cast op) of `dtype`, seeded weights x 0.02."""
    import comfy.model_patcher
    import comfy.ops
    import torch

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = comfy.ops.manual_cast.Linear(size, size, bias=False, dtype=dtype)

    net = Net()
    with torch.no_grad():
        net.lin.weight.copy_(torch.randn(size, size, generator=torch.Generator().manual_seed(0)) * 0.02)
    net.requires_grad_(False)
    cpu = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(net, cpu, cpu)


def lora(size, scale, seed):
    """-> (core's LoRA adapter of rank 4, its up @ down)."""
    import torch
    from comfy.weight_adapter.lora import LoRAAdapter

    g = torch.Generator().manual_seed(seed)
    up, down = torch.randn(size, 4, generator=g) * scale, torch.randn(4, size, generator=g) * scale
    return LoRAAdapter(set(), (up, down, None, None, None, None)), up @ down


def both(lib, base, loras):
    """(core's clone, the merge's clone) with `loras` added one after the other at 1."""
    core, ours = base.clone(), base.clone()
    for i, adapter in enumerate(loras):
        core.add_patches({KEY: adapter}, 1.0)
        lib.merge(ours, {KEY: adapter}, 1.0, "Test", f"lora{i}")
    return core, ours


def compute_dtype(monkeypatch, name):
    """The LoRA compute dtype on the CPU set to torch.<name> for the test (core's LORA_COMPUTE_DTYPES entry)."""
    import comfy.model_management
    import torch

    dtype = getattr(torch, name)
    monkeypatch.setitem(comfy.model_management.LORA_COMPUTE_DTYPES, torch.device("cpu"), dtype)
    return dtype


def bfloat16_pair(lib):
    """A bfloat16 Linear with two LoRAs below half a bfloat16 step on most weights -> (base, core's clone, the merge's
    clone, the base weight, the full load's weight)."""
    import torch

    base = patcher_for(torch.bfloat16)
    (a, _), (b, _) = lora(64, 0.0015, 1), lora(64, 0.0015, 2)
    core, ours = both(lib, base, (a, b))
    full = core.patch_weight_to_device(KEY, device_to=torch.device("cpu"), return_weight=True)
    return base, core, ours, base.model.lin.weight.detach(), full


@pytest.mark.parametrize("compute", ["float32", "float16"])
def test_two_loras_on_a_key_in_one_merged_adapter_the_full_load_weight_bit_for_bit(lib, monkeypatch, compute):
    import torch

    compute_dtype(monkeypatch, compute)
    _, _, ours, _, full = bfloat16_pair(lib)
    entries = ours.patches[KEY]
    assert len(entries) == 1 and len(entries[0][1].weights[0]) == 2 and not entries[0][1].weights[1]
    assert torch.equal(ours.patch_weight_to_device(KEY, device_to=torch.device("cpu"), return_weight=True), full)


@pytest.mark.parametrize("compute", ["float32", "float16"])
def test_patched_on_the_bfloat16_cast_the_full_load_weight_bit_for_bit_core_patches_not(lib, monkeypatch, compute):
    """Dynamic VRAM and low VRAM patch the weight cast to bfloat16 (LowVramPatch); core's own patches are the
    control."""
    import comfy.model_patcher
    import torch

    compute_dtype(monkeypatch, compute)
    _, core, ours, weight, full = bfloat16_pair(lib)
    fast = comfy.model_patcher.LowVramPatch(KEY, ours.patches)(weight.clone())
    own = comfy.model_patcher.LowVramPatch(KEY, core.patches)(weight.clone())
    assert fast.dtype == torch.bfloat16
    assert torch.equal(fast, full), (fast.float() - full.float()).abs().max()
    assert not torch.equal(own, full), (own.float() - full.float()).abs().max()


@pytest.mark.parametrize("compute", ["float32", "float16"])
def test_given_the_weight_at_the_lora_compute_dtype_core_chain_bit_for_bit_nothing_stacks(lib, monkeypatch, compute):
    """Core's own fix of #17690 would sum at the compute dtype."""
    import comfy.model_patcher
    import torch

    dtype = compute_dtype(monkeypatch, compute)
    _, core, ours, weight, _ = bfloat16_pair(lib)
    wide = weight.to(dtype)
    assert torch.equal(comfy.model_patcher.LowVramPatch(KEY, ours.patches)(wide.clone()),
                       comfy.model_patcher.LowVramPatch(KEY, core.patches)(wide.clone()))


def test_a_real_low_vram_load_runs_the_layer_as_the_full_load_merged_weight_core_patches_not(lib, monkeypatch):
    import torch

    compute_dtype(monkeypatch, "float32")
    cpu = torch.device("cpu")
    base = patcher_for(torch.bfloat16)
    core, ours = both(lib, base, (lora(64, 0.0015, 1)[0], lora(64, 0.0015, 2)[0]))
    x = torch.randn(3, 64, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    reference = torch.nn.functional.linear(x, ours.patch_weight_to_device(KEY, device_to=cpu, return_weight=True))
    ran = {}
    for name, patcher in (("merge", ours), ("core", core)):
        patcher.patch_model(cpu, lowvram_model_memory=1)
        try:
            ran[name] = (len(base.model.lin.weight_function), base.model.lin(x))
        finally:
            patcher.unpatch_model(cpu)
    assert ran["merge"][0] == ran["core"][0] == 1
    assert torch.equal(ran["merge"][1], reference), (ran["merge"][1].float() - reference.float()).abs().max()
    assert not torch.equal(ran["core"][1], reference), (ran["core"][1].float() - reference.float()).abs().max()


@pytest.fixture
def float8(lib, monkeypatch):
    """A float8 weight of 512 x 512 with one LoRA, through core's stochastic requantization: kept(weight) is the
    projection of the change on the LoRA's, requantized(patcher) the weight patched on its bfloat16 cast and rounded
    back as core does, seeded by the key."""
    import comfy.float
    import comfy.model_patcher
    import comfy.utils
    import torch

    compute_dtype(monkeypatch, "float32")
    base = patcher_for(torch.float8_e4m3fn, 512)
    adapter, delta = lora(512, 0.004, 3)
    core, ours = both(lib, base, (adapter,))
    weight = base.model.lin.weight.detach()
    seed = comfy.utils.string_to_seed("lin")

    def kept(patched):
        change = patched.float() - weight.float()
        return float((change * delta).sum() / (delta * delta).sum())

    def requantized(patcher):
        return comfy.float.stochastic_rounding(
            comfy.model_patcher.LowVramPatch(KEY, patcher.patches)(weight.to(torch.bfloat16)), torch.float8_e4m3fn, seed=seed)

    return types.SimpleNamespace(core=core, ours=ours, kept=kept, requantized=requantized)


def test_on_a_float8_weight_the_change_kept_through_core_requantization_is_the_full_load(float8):
    """Within 5% of 1; core's own patches lose a large part (control)."""
    import torch

    full = float8.kept(float8.core.patch_weight_to_device(KEY, device_to=torch.device("cpu"), return_weight=True))
    mine, theirs = float8.kept(float8.requantized(float8.ours)), float8.kept(float8.requantized(float8.core))
    assert float8.ours.patches[KEY][0][1].weights[1]
    assert abs(full - 1) < 0.05 and abs(mine - 1) < 0.05 and theirs < 0.85, f"full {full:.3f} merge {mine:.3f} core {theirs:.3f}"


def test_the_stochastic_rounding_is_seeded_by_the_key_one_weight_for_every_call(float8):
    import torch

    assert torch.equal(float8.requantized(float8.ours), float8.requantized(float8.ours))


def test_a_merge_onto_a_clone_extends_its_adapter_the_parent_keeps_its_own_the_keys_taken_returned(lib):
    """Strengths and LoRAs in order."""
    import torch

    base = patcher_for(torch.bfloat16)
    (a, _), (b, _) = lora(64, 0.01, 1), lora(64, 0.01, 2)
    first = base.clone()
    lib.merge(first, {KEY: a}, 0.5, "Test", "a")
    second = first.clone()
    taken = lib.merge(second, {KEY: b}, 0.25, "Test", "b")
    subs = [(p[0], p[1]) for p in second.patches[KEY][0][1].weights[0]]
    assert taken == [KEY] and len(second.patches[KEY]) == 1
    assert subs == [(0.5, a), (0.25, b)]
    assert [(p[0], p[1]) for p in first.patches[KEY][0][1].weights[0]] == [(0.5, a)]
    assert second.patches_uuid != first.patches_uuid


@pytest.fixture(scope="module")
def wan():
    """A tiny real Wan (2 blocks of 32, seeded weights) under a `diffusion_model` root, its blocks.0.modulation as it
    is and a .diff for it."""
    import comfy.ops
    import torch
    from comfy.ldm.wan.model import WanModel

    class Base(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = WanModel(model_type="t2v", dim=32, ffn_dim=64, num_heads=1, num_layers=2, text_len=8,
                                            in_dim=4, out_dim=4, freq_dim=32, text_dim=16,
                                            operations=comfy.ops.disable_weight_init)
            self.requires_grad_(False)

    model = Base()
    # disable_weight_init leaves every parameter as torch.empty made it (Wan's modulation is torch.empty itself): fill
    # them from a seeded generator, so no test reads memory left over from earlier tests (a NaN there fails equal())
    g = torch.Generator().manual_seed(0)
    for p in model.parameters():
        p.data.copy_(torch.randn(p.shape, generator=g) * 0.02)
    original = modulation(model).clone()
    return types.SimpleNamespace(model=model, original=original,
                                 diff=torch.randn(original.shape, generator=torch.Generator().manual_seed(6)))


def modulation(model):
    import comfy.utils

    return comfy.utils.get_attr(model, MOD_KEY).detach()


def loaded(lib, wan, caplog, monkeypatch, mode, who):
    """The modulation patched by core's add_patches or the merge at 0.5, then loaded (full, low-VRAM, or dynamic
    loaded twice) -> ((the modulation after the load is the original, it is after the unload, the ON_LOAD callbacks),
    the lines the patching logged)."""
    import comfy.model_patcher
    import comfy_aimdo.host_buffer
    import torch
    from comfy.patcher_extension import CallbacksMP

    cpu = torch.device("cpu")
    patcher = comfy.model_patcher.ModelPatcher(wan.model, cpu, cpu)
    caplog.clear()
    if who == "core":
        patcher.add_patches({MOD_KEY: ("diff", (wan.diff,))}, 0.5)
    else:
        lib.merge(patcher, {MOD_KEY: ("diff", (wan.diff,))}, 0.5, "Test", "distill")
    lines = list(caplog.messages)
    callbacks = patcher.get_all_callbacks(CallbacksMP.ON_LOAD)
    if mode == "dynamic":
        # a ModelPatcherDynamic on the CPU with the patcher's patches and callbacks, its pinned host buffers stood in for
        with monkeypatch.context() as mp:
            mp.setattr(comfy_aimdo.host_buffer, "HostBuffer", unittest.mock.MagicMock())
            dyn = object.__new__(comfy.model_patcher.ModelPatcherDynamic)
            comfy.model_patcher.ModelPatcherDynamic.__init__(dyn, wan.model, cpu, cpu)
            dyn.patches = {k: list(v) for k, v in patcher.patches.items()}
            dyn.callbacks, dyn.patches_uuid = patcher.callbacks, patcher.patches_uuid
            dyn.load(device_to=cpu)
            dyn.load(device_to=cpu)
            after = modulation(wan.model).clone()
        dyn.restore_loaded_backups()
    else:
        patcher.patch_model(cpu, lowvram_model_memory=0 if mode == "full" else 1)
        after = modulation(wan.model).clone()
        patcher.unpatch_model(cpu)
    return (torch.equal(after, wan.original), torch.equal(modulation(wan.model), wan.original), callbacks), lines


MODES = ("full", "lowvram", "dynamic")


def test_a_modulation_patch_is_not_applied_by_load_after_the_merge_as_after_core_add_patches(lib, wan, caplog, monkeypatch):
    """A patch on a parameter of a module with child layers: not applied by ModelPatcher.load() after the merge, full,
    low-VRAM or dynamic (loaded twice), as after core's own add_patches; no ON_LOAD callback."""
    caplog.set_level(logging.INFO)
    for mode in MODES:
        for who in ("core", "merge"):
            assert loaded(lib, wan, caplog, monkeypatch, mode, who)[0] == (True, True, []), (mode, who)


def test_the_merge_logs_one_console_line_naming_the_key_core_add_patches_none(lib, wan, caplog, monkeypatch):
    """The key ComfyUI 0.47.0 leaves out."""
    caplog.set_level(logging.INFO)
    for mode in MODES:
        assert loaded(lib, wan, caplog, monkeypatch, mode, "merge")[1] == [
            "[BCNodes] Test: distill: 1 patches on parameters of modules with child layers "
            "(diffusion_model.blocks.0.modulation): ComfyUI 0.47.0 leaves them out (core PR #18193 would apply them; "
            "lightx2v reports its .diff_m ones have basically no effect on output)"], mode
        assert loaded(lib, wan, caplog, monkeypatch, mode, "core")[1] == [], mode


def test_when_core_load_applies_the_modulation_patch_itself_the_merged_patch_is_applied_once(lib, wan, monkeypatch):
    """Core PR #18193's change to ModelPatcher.load, put in for the check; restored after."""
    import comfy.model_patcher
    import torch

    original_load = comfy.model_patcher.ModelPatcher.load

    def fixed_load(self, *args, **kwargs):
        for name, module in self.model.named_modules():
            own = dict(module.named_parameters(recurse=False))
            if own and any(n not in own for n, _ in module.named_parameters()):
                for param, value in own.items():
                    full_key = f"{name}.{param}" if name else param
                    if full_key in self.patches and full_key not in self.backup:
                        self.patch_weight_to_device(full_key, device_to=value.device)
        return original_load(self, *args, **kwargs)

    cpu = torch.device("cpu")
    patcher = comfy.model_patcher.ModelPatcher(wan.model, cpu, cpu)
    lib.merge(patcher, {MOD_KEY: ("diff", (wan.diff,))}, 0.5, "Test", "distill")
    monkeypatch.setattr(comfy.model_patcher.ModelPatcher, "load", fixed_load)
    patcher.patch_model(cpu, 0)
    once = torch.allclose(modulation(wan.model), wan.original + 0.5 * wan.diff, atol=1e-6)
    patcher.unpatch_model(cpu)
    assert once and torch.equal(modulation(wan.model), wan.original)
