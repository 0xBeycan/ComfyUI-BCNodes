"""Lora Loader (Key Fix) against core's own LoRA loader, in this process (comfy_runtime), on a real Wan 2.1 T2V model (2
blocks, dim 128, random weights) built by core from a synthetic file, with two synthetic LoRA files holding the key
patterns core leaves out: lightx2v's distill `.diff_m` (two blocks and the head, next to a plain LoRA pair core maps)
and DiffSynth's PEFT keys without the `diffusion_model.` prefix (SVI 2.0's `blocks.N.<module>.lora_A.default.weight`).
As they are, core loads none of those keys; renamed, every key; through the node each lands on its weight with the
strength given.

Power Lora Loader applies its rows through the same path: a LoRA with nothing to rename gives exactly the patches its
code before the key fix gave (core's load_lora_for_models on the file as loaded, no metadata attached), and the two
LoRAs above give the key-fix node's patches. Its rows go onto one clone of the model connected: the patches of core's
loader chained row by row, and a record of the output that survives the garbage collector (the chain's does not).

A LoRA whose keys name the model's layers but whose shapes are another model's stops both nodes, naming the patches that
do not fit (libs/lora_fit.py), before anything is applied."""

import copy
import logging
import os
import types

import pytest

from _prompt import N

UNET, DISTILL, PEFT, CLEAN = ("keyfix_tiny_wan.safetensors", "keyfix_distill.safetensors", "keyfix_peft.safetensors",
                              "keyfix_clean.safetensors")
BLOCKS = ("diffusion_model.blocks.0", "diffusion_model.blocks.1")
# the line a merge prints for the distill LoRA's three modulation patches, which core's load leaves out
NON_LEAF = ("[BCNodes] {}: keyfix_distill.safetensors: 3 patches on parameters of modules with child layers "
            "(diffusion_model.blocks.0.modulation, diffusion_model.blocks.1.modulation, diffusion_model.head.modulation): "
            "ComfyUI 0.47.0 leaves them out (core PR #18193 would apply them; lightx2v reports its .diff_m ones have "
            "basically no effect on output)")
ROWS = {"lora_1": {"on": True, "lora": DISTILL, "strength": 0.5}, "lora_2": {"on": True, "lora": PEFT, "strength": 0.5}}


@pytest.fixture(scope="module")
def wan(comfy_runtime, bcnodes):
    """The tiny Wan in comfy_runtime's diffusion_models folder and the LoRAs in its loras folder; the model loaded by
    core, its LoRA key map, and the key-fix node's model with both LoRAs at 0.5."""
    import comfy.lora
    import comfy.ops
    import comfy.sd
    import comfy.utils
    import folder_paths
    import torch
    from comfy.ldm.wan.model import WanModel
    from safetensors.torch import save_file

    unets, loras = folder_paths.get_folder_paths("diffusion_models")[0], folder_paths.get_folder_paths("loras")[0]
    for folder in (unets, loras):
        os.makedirs(folder, exist_ok=True)
    torch.manual_seed(0)
    net = WanModel(model_type="t2v", dim=128, ffn_dim=256, num_heads=1, num_layers=2, operations=comfy.ops.disable_weight_init)
    save_file({k: torch.randn(v.shape) * 0.02 for k, v in net.state_dict().items()}, os.path.join(unets, UNET))
    distill = {f"diffusion_model.blocks.{i}.diff_m": torch.randn(1, 6, 128) for i in range(2)}
    distill["diffusion_model.head.diff_m"] = torch.randn(1, 2, 128)
    distill["diffusion_model.blocks.0.self_attn.q.lora_down.weight"] = torch.randn(4, 128)
    distill["diffusion_model.blocks.0.self_attn.q.lora_up.weight"] = torch.randn(128, 4)
    distill["diffusion_model.blocks.0.self_attn.q.alpha"] = torch.tensor(4.0)
    peft = {}
    for i in range(2):
        peft[f"blocks.{i}.cross_attn.k.lora_A.default.weight"] = torch.randn(4, 128)
        peft[f"blocks.{i}.cross_attn.k.lora_B.default.weight"] = torch.randn(128, 4)
    save_file(distill, os.path.join(loras, DISTILL))
    save_file(peft, os.path.join(loras, PEFT))

    patcher = comfy.sd.load_diffusion_model(os.path.join(unets, UNET))
    node = bcnodes["lora_key_fix"].LoraLoaderKeyFix()
    (patched,) = node.load(patcher, DISTILL, 0.5)
    (patched,) = node.load(patched, PEFT, 0.5)

    # A LoRA core loads whole as it is (Wan Fun's lora_unet__ keys, which core's conversion renames, a PEFT pair, a
    # .diff and a .diff_b), saved with metadata.
    head = comfy.utils.get_attr(patcher.model, "diffusion_model.head.head.weight")
    head_bias = comfy.utils.get_attr(patcher.model, "diffusion_model.head.head.bias")
    clean = {
        "lora_unet__blocks_0_cross_attn_k.lora_down.weight": torch.randn(4, 128),
        "lora_unet__blocks_0_cross_attn_k.lora_up.weight": torch.randn(128, 4),
        "lora_unet__blocks_0_cross_attn_k.alpha": torch.tensor(2.0),
        "diffusion_model.blocks.1.self_attn.q.lora_A.weight": torch.randn(4, 128),
        "diffusion_model.blocks.1.self_attn.q.lora_B.weight": torch.randn(128, 4),
        "diffusion_model.head.head.diff": torch.randn(head.shape),
        "diffusion_model.head.head.diff_b": torch.randn(head_bias.shape),
    }
    save_file(clean, os.path.join(loras, CLEAN), metadata={"ss_network_dim": "4"})
    return types.SimpleNamespace(patcher=patcher, key_map=comfy.lora.model_lora_keys_unet(patcher.model, {}), node=node,
                                 patched=patched, power=bcnodes["power_lora_loader"].PowerLoraLoader(), distill=distill,
                                 peft=peft, clean=clean, loras=loras, fix_keys=bcnodes["libs.lora_keys"].fix_keys)


def base(wan, key):
    import comfy.utils

    return comfy.utils.get_attr(wan.patcher.model, key).float()


def merged(wan, patches, key):
    """The weight core's calculate_weight makes from the base weight and `patches` on `key`."""
    import comfy.lora

    return comfy.lora.calculate_weight(patches[key], base(wan, key).clone(), key)


def unmerged(bcnodes, patches):
    """A patcher's patches with each of the pack's merged adapters (libs/lora_merge's Merged) replaced by the core patch
    tuples it holds, in order: what core's add_patches puts on each key for the same LoRAs."""
    merged_class = bcnodes["libs.lora_merge"]._merged_class()
    return {key: [sub for entry in entries for sub in (entry[1].weights[0] if type(entry[1]) is merged_class else (entry,))]
            for key, entries in patches.items()}


def not_loaded(caplog, wan, lora):
    """The keys core's load_lora reports as not loaded."""
    import comfy.lora

    caplog.clear()
    comfy.lora.load_lora(lora, wan.key_map)
    return sorted(line.split(": ", 1)[1] for line in caplog.messages if line.startswith("lora key not loaded: "))


def power(wan, **rows):
    return wan.power.load_loras(**rows)[0]


def chained(wan):
    """Core's own loader chained row by row (one load_lora_for_models per row on the previous row's clone, the node's
    structure before), each LoRA renamed by the key fix."""
    import comfy.lora_convert
    import comfy.sd
    import comfy.utils

    last = wan.patcher
    for name in (DISTILL, PEFT):
        lora = comfy.lora_convert.convert_lora(comfy.utils.load_torch_file(os.path.join(wan.loras, name), safe_load=True))
        renamed = wan.fix_keys(lora, wan.key_map).renamed
        last = comfy.sd.load_lora_for_models(last, None, {renamed.get(k, k): v for k, v in lora.items()}, 0.5, 0)[0]
    return last


@pytest.mark.parametrize("name", ["distill", "peft"])
def test_core_leaves_out_the_keys_as_they_are_none_once_renamed(caplog, wan, name):
    caplog.set_level(logging.INFO)
    lora = getattr(wan, name)
    dropped = sorted(k for k in lora if k.endswith(".diff_m")) if name == "distill" else sorted(lora)
    assert len(dropped) == {"distill": 3, "peft": 4}[name]
    fix = wan.fix_keys(lora, wan.key_map)
    renamed = {fix.renamed.get(k, k): v for k, v in lora.items()}
    assert not_loaded(caplog, wan, lora) == dropped
    assert not_loaded(caplog, wan, renamed) == []
    assert sorted(fix.renamed) == dropped and fix.unmapped == []


def test_patches_on_every_modulation_the_plain_pairs_weight_and_both_k_weights(wan):
    assert set(wan.patched.patches) == ({f"{b}.modulation" for b in BLOCKS} | {f"{b}.cross_attn.k.weight" for b in BLOCKS}
                                        | {"diffusion_model.head.modulation", "diffusion_model.blocks.0.self_attn.q.weight"})


def test_a_modulation_patch_makes_the_base_plus_half_its_diff_m_in_core_calculate_weight(wan):
    """Blocks and head; ComfyUI 0.47.0's load leaves it out (tests/unit/libs/test_lib_lora_merge_runtime.py)."""
    import torch

    for b in BLOCKS + ("diffusion_model.head",):
        assert torch.allclose(merged(wan, wan.patched.patches, f"{b}.modulation"),
                              base(wan, f"{b}.modulation") + 0.5 * wan.distill[f"{b}.diff_m"], atol=1e-6), b


def test_a_peft_k_weight_is_the_base_plus_half_b_at_a(wan):
    import torch

    for i in range(2):
        key = f"diffusion_model.blocks.{i}.cross_attn.k.weight"
        delta = wan.peft[f"blocks.{i}.cross_attn.k.lora_B.default.weight"] @ wan.peft[f"blocks.{i}.cross_attn.k.lora_A.default.weight"]
        assert torch.allclose(merged(wan, wan.patched.patches, key), base(wan, key) + 0.5 * delta, atol=1e-5), key


def test_power_lora_loader_core_loads_every_key_of_the_clean_lora_nothing_to_rename(caplog, wan):
    import comfy.lora_convert

    caplog.set_level(logging.INFO)
    assert not_loaded(caplog, wan, comfy.lora_convert.convert_lora(dict(wan.clean))) == []
    assert wan.fix_keys(comfy.lora_convert.convert_lora(dict(wan.clean)), wan.key_map).renamed == {}


def test_power_lora_loader_a_lora_with_nothing_to_rename_gives_the_patches_before_the_key_fix(caplog, bcnodes, same, wan):
    """Before the key fix Power Lora Loader handed core the loaded file and no metadata: each key's patches now are
    exactly those, in one merged adapter, no metadata, no line."""
    import comfy.sd
    import comfy.utils

    before, _ = comfy.sd.load_lora_for_models(wan.patcher, None, comfy.utils.load_torch_file(os.path.join(wan.loras, CLEAN),
                                                                                             safe_load=True), 0.5, 0)
    caplog.set_level(logging.INFO)
    caplog.clear()
    after = power(wan, model=wan.patcher, lora_1={"on": True, "lora": CLEAN, "strength": 0.5})
    assert len(before.patches) == 4
    assert same(before.patches, unmerged(bcnodes, after.patches))
    assert "lora_metadata" not in after.attachments and before.attachments.keys() == after.attachments.keys()
    assert not any("Power Lora Loader" in line for line in caplog.messages), caplog.messages


def test_key_fix_the_same_patches_for_the_clean_lora_with_the_file_metadata_attached(bcnodes, same, wan):
    import comfy.sd
    import comfy.utils

    before, _ = comfy.sd.load_lora_for_models(wan.patcher, None, comfy.utils.load_torch_file(os.path.join(wan.loras, CLEAN),
                                                                                             safe_load=True), 0.5, 0)
    (keyfix_clean,) = wan.node.load(wan.patcher, CLEAN, 0.5)
    assert same(before.patches, unmerged(bcnodes, keyfix_clean.patches))
    assert keyfix_clean.get_attachment("lora_metadata") == {"ss_network_dim": "4"}


def test_power_lora_loader_renames_and_patches_the_rows_as_the_key_fix_node(same, wan):
    """The .diff_m and prefix-less PEFT rows renamed and patched: the key-fix node's patches."""
    assert same(power(wan, model=wan.patcher, **ROWS).patches, wan.patched.patches)


def test_power_lora_loader_one_console_line_per_row_with_renames(caplog, wan):
    """One line per row with renames, one for the modulation patches ComfyUI 0.47.0's load leaves out, no key left out
    by core's LoRA loader."""
    caplog.set_level(logging.INFO)
    power(wan, model=wan.patcher, **ROWS)
    assert [line for line in caplog.messages if line.startswith("[BCNodes] Power Lora Loader")] == [
        "[BCNodes] Power Lora Loader: keyfix_distill.safetensors: 6 keys, 3 renamed (3 .diff_m -> .modulation.diff, "
        "0 given the diffusion_model. prefix), 0 match no module of this model", NON_LEAF.format("Power Lora Loader"),
        "[BCNodes] Power Lora Loader: keyfix_peft.safetensors: 4 keys, 4 renamed (0 .diff_m -> .modulation.diff, "
        "4 given the diffusion_model. prefix), 0 match no module of this model"]
    assert not any(line.startswith("lora key not loaded") for line in caplog.messages)


def test_power_lora_loader_rows_on_one_clone_give_core_loader_chained_row_by_row(bcnodes, same, wan):
    """Each key's patches in row order with their strengths, in one merged adapter, and the same merged weights, bit
    for bit."""
    import torch

    rows, chain = power(wan, model=wan.patcher, **ROWS), chained(wan)
    assert same(chain.patches, unmerged(bcnodes, rows.patches))
    for key in chain.patches:
        assert torch.equal(merged(wan, chain.patches, key), merged(wan, rows.patches, key)), key


def test_power_lora_loader_two_rows_one_clone_below_the_model_connected_keeps_the_record(tracked_after_gc, wan):
    """ComfyUI's record of the output follows it to the model connected when the garbage collector frees it."""
    tracked, below = tracked_after_gc(lambda: power(wan, model=wan.patcher, **ROWS), wan.patcher)
    assert below and tracked is wan.patcher


def test_power_lora_loader_control_core_loader_chained_row_by_row_loses_the_record(tracked_after_gc, wan):
    tracked, below = tracked_after_gc(lambda: chained(wan), wan.patcher)
    assert not below and tracked is None


@pytest.mark.parametrize("loader", ["Lora Loader (Key Fix)", "Power Lora Loader"])
def test_a_lora_of_another_models_shapes_stops_the_node_naming_the_misfits(wan, loader):
    """Keys that name the model's self-attention, shapes another model's: q's 256 x 64 difference has as many values as
    the 128 x 128 weight (core's merge would add it reshaped, scrambled, with no line), k's 64 x 64 fewer (core would
    leave it out with an ERROR line), v's fits."""
    import torch
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(9)
    prefix = "diffusion_model.blocks.0.self_attn"
    other = {}
    for name, (rows, cols) in {"q": (256, 64), "k": (64, 64), "v": (128, 128)}.items():
        other[f"{prefix}.{name}.lora_down.weight"] = torch.randn(4, cols, generator=generator)
        other[f"{prefix}.{name}.lora_up.weight"] = torch.randn(rows, 4, generator=generator)
    save_file(other, os.path.join(wan.loras, "keyfix_other_model.safetensors"))
    with pytest.raises(ValueError) as refused:
        if loader == "Power Lora Loader":
            power(wan, model=wan.patcher, lora_1={"on": True, "lora": "keyfix_other_model.safetensors", "strength": 1.0})
        else:
            wan.node.load(wan.patcher, "keyfix_other_model.safetensors", 1.0)
    assert str(refused.value) == (
        f"{loader}: keyfix_other_model.safetensors does not fit this model: 2 of its 3 patches have another shape than "
        f"the weight they go on ({prefix}.q.weight 256x64 on 128x128, {prefix}.k.weight 64x64 on 128x128). It is a LoRA "
        "for another model whose layer names this one shares: pick the LoRA made for this model, or remove it.")


EXECUTOR_PROMPT = {
    "1": N("UNETLoader", unet_name=UNET, weight_dtype="default"),
    "2": N("BC_LoraLoaderKeyFix", model=["1", 0], lora_name=DISTILL, strength=1.0),
    "3": N("BC_LoraLoaderKeyFix", model=["2", 0], lora_name=PEFT, strength=1.0),
    "4": N("PreviewAny", source=["3", 0]),
}


def test_through_the_executor_unet_loader_and_two_loaders_validate_run_and_are_cached(comfy_runtime, wan):
    executor, executed = comfy_runtime.executor(), []
    for _ in range(2):
        executor, valid = comfy_runtime.run(copy.deepcopy(EXECUTOR_PROMPT), executor, {"client_id": "test"})
        assert valid[0], valid[1]
        assert executor.success, [m for m in executor.status_messages if m[0] == "execution_error"]
        executed.append(executor.server.executed())
    assert executed[0], "the first run executed nothing"
    assert executed[1] == []


def test_through_the_executor_one_console_line_per_lora_with_its_renames(caplog, comfy_runtime, wan):
    """Nothing left out by core."""
    caplog.set_level(logging.INFO)
    executor, valid = comfy_runtime.run(copy.deepcopy(EXECUTOR_PROMPT), extra_data={"client_id": "test"})
    assert valid[0], valid[1]
    assert executor.success, [m for m in executor.status_messages if m[0] == "execution_error"]
    assert [line for line in caplog.messages if line.startswith("[BCNodes] Lora Loader (Key Fix)")] == [
        "[BCNodes] Lora Loader (Key Fix): keyfix_distill.safetensors: 6 keys, 3 renamed (3 .diff_m -> .modulation.diff, "
        "0 given the diffusion_model. prefix), 0 match no module of this model", NON_LEAF.format("Lora Loader (Key Fix)"),
        "[BCNodes] Lora Loader (Key Fix): keyfix_peft.safetensors: 4 keys, 4 renamed (0 .diff_m -> .modulation.diff, "
        "4 given the diffusion_model. prefix), 0 match no module of this model"]
    assert not any(line.startswith("lora key not loaded") for line in caplog.messages)
