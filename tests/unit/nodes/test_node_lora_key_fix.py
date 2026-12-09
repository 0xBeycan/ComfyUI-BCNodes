"""Lora Loader (Key Fix) (nodes/lora_key_fix.py) through the node method, with recording stand-ins put in place of
the core functions it calls (comfy.utils.load_torch_file, comfy.lora_convert.convert_lora,
comfy.lora.model_lora_keys_unet, comfy.lora.load_lora, folder_paths' lookups); the model is core's ModelPatcher around a
torch module with one weight, the one core's load_lora stand-in patches (model_patcher), its clones recorded (clones),
so a patch is core's add_patches entry (strength, patch, strength_model, offset, function) by weight and a patch for a
weight the model lacks is refused as core refuses it:

- the surface: a MODEL, a LoRA from models/loras and a strength in, a MODEL out, under BCNodes/loaders;
- the file is read with its metadata and goes through core's format conversion first; the key map is
  built from the model's own BaseModel; then the model half of core's load_lora_for_models on one
  clone of the model: its conversion again, load_lora with the renamed dict (the same tensors) and that
  key map, add_patches at the strength, the file's metadata attached, and core's "NOT LOADED" line for
  a patch no weight took; the clone comes out;
- the console line: keys, renames by kind, keys that match no module (a warning naming the first
  five when there are any);
- strength 0 returns the model untouched and reads no file; no model (None) is an error naming the node.

Every patch goes through libs/lora_merge.merge (a stand-in here: core's add_patches, recording the node and the
LoRA; what merge adds over add_patches is
tests/unit/libs/test_lib_lora_merge_runtime.py).

Power Lora Loader (nodes/power_lora_loader.py) applies each row through the same path
(pipelines/lora.py), every row onto one clone of the model connected:
- a LoRA with nothing to rename reaches core as before the key fix (the file's keys and tensors, in
  its order, no metadata) and prints nothing;
- a row's .diff_m and prefix-less PEFT keys reach core renamed, the rows' patches go onto the one clone
  in row order, and the console line (KeyFix's wording, the row's LoRA name) comes only for a row with
  renames or unmapped keys, a warning for unmapped keys.

Lora Loader (Unmerged) (nodes/lora_key_fix.py) and Power Lora Loader (Unmerged)
(nodes/power_lora_loader.py) take the same surfaces and the same key fix, then pipelines/lora.py's
bypass path, with a stand-in for libs/bypass_lora.add_bypass:
- core's load_lora gets the renamed LoRA and the key map the key fix used; add_bypass gets a clone of
  the model, core's patches and the strength; the clone comes out, with the file's metadata attached
  by the single loader only;
- the console line after the key fix's: patches beside their layers (on slices), patches merged, naming
  the first five merged (printed for a Power row only when one is merged); a warning naming the keys
  applied neither way; a DoRA file an error before anything is applied;
- Lora Loader (Unmerged): strength 0 / no model as the Key Fix node; Power rows all on one clone, in row
  order, each named by the unmerged node.

Both Power loaders: no MODEL connected is an error naming the node, rows on or not (the node runs only when
its output is used); a row's saved name not at its path is found by its file name, one match used with a
line.

The renames themselves are tests/unit/libs/test_lib_lora_keys.py; both nodes against core's real
loader on a real (tiny) Wan model are tests/unit/nodes/test_node_lora_key_fix_runtime.py, and the bypass nodes on a real
(tiny) Z-Image tests/unit/nodes/test_node_unmerged_lora_runtime.py.
"""

import logging
import re
import types

import pytest

KEY_MAP = {"diffusion_model.blocks.0.modulation", "diffusion_model.blocks.0.self_attn.q",
           "lora_unet_blocks_0_self_attn_q", "diffusion_model.head.modulation"}
WEIGHT = "diffusion_model.blocks.0.self_attn.q.weight"  # the model's one weight, the one core.patches patches


@pytest.fixture
def patcher(model_patcher):
    """patcher() -> core's ModelPatcher of a model holding WEIGHT."""
    return lambda: model_patcher(weights=(WEIGHT,))


@pytest.fixture
def module(bcnodes):
    return bcnodes["lora_key_fix"]


@pytest.fixture
def core(bcnodes, monkeypatch):
    """Stand-ins for the core functions, recording their calls, in place of core's on its modules; `core.file` is
    what the LoRA file holds. The pack's merge (libs/lora_merge.merge) is core's add_patches here, recording (node,
    LoRA) in `core.merged`."""
    import comfy.lora
    import comfy.lora_convert
    import comfy.utils
    import folder_paths as fp

    rec = types.SimpleNamespace(file={}, metadata={"format": "pt"}, calls=[], merged=[],
                                patches={WEIGHT: object()})

    def merge(patcher, patches, strength, node, name):
        rec.merged.append((node, name))
        return patcher.add_patches(patches, strength)

    monkeypatch.setattr(bcnodes["libs.lora_merge"], "merge", merge)
    listed = ["a.safetensors", "sub/b.safetensors"]
    monkeypatch.setattr(fp, "get_filename_list", lambda name: listed if name == "loras" else [])
    monkeypatch.setattr(fp, "get_full_path", lambda folder, name: f"/loras/{name}" if folder == "loras" and name in listed else None)

    def get_full_path_or_raise(folder, name):
        rec.calls.append(("path", folder, name))
        return f"/loras/{name}"

    def load_torch_file(path, safe_load=False, return_metadata=False):
        rec.calls.append(("load", path, safe_load, return_metadata))
        return dict(rec.file), rec.metadata

    def convert_lora(sd):
        rec.calls.append(("convert", sorted(sd)))
        return {k.replace("lora_unet__", "lora_unet_"): v for k, v in sd.items()}

    def model_lora_keys_unet(model, key_map):
        rec.calls.append(("key_map", model, dict(key_map)))
        key_map.update({k: k for k in KEY_MAP})
        return key_map

    def load_lora(lora, key_map):
        rec.calls.append(("load_lora", dict(lora), key_map))
        return rec.patches

    monkeypatch.setattr(fp, "get_full_path_or_raise", get_full_path_or_raise)
    monkeypatch.setattr(comfy.utils, "load_torch_file", load_torch_file)
    monkeypatch.setattr(comfy.lora_convert, "convert_lora", convert_lora)
    monkeypatch.setattr(comfy.lora, "model_lora_keys_unet", model_lora_keys_unet)
    monkeypatch.setattr(comfy.lora, "load_lora", load_lora)
    return rec


def test_the_surface(module, core):
    cls = module.LoraLoaderKeyFix
    required = cls.INPUT_TYPES()["required"]
    assert list(required) == ["model", "lora_name", "strength"]
    assert required["model"][0] == "MODEL" and required["lora_name"][0] == ["a.safetensors", "sub/b.safetensors"]
    assert required["strength"][0] == "FLOAT" and required["strength"][1]["default"] == 1.0
    assert (cls.RETURN_TYPES, cls.RETURN_NAMES, cls.FUNCTION, cls.CATEGORY) == (("MODEL",), ("MODEL",), "load", "BCNodes/loaders")
    assert not getattr(cls, "OUTPUT_NODE", False)
    assert module.NODE_CLASS_MAPPINGS == {"BC_LoraLoaderKeyFix": cls, "BC_UnmergedLoraLoader": module.UnmergedLoraLoader}
    assert module.NODE_DISPLAY_NAME_MAPPINGS == {"BC_LoraLoaderKeyFix": "Lora Loader (Key Fix)",
                                                 "BC_UnmergedLoraLoader": "Lora Loader (Unmerged)"}


def test_core_gets_the_renamed_lora(module, core, caplog, patcher, clones):
    tensors = {k: object() for k in ("diffusion_model.blocks.0.diff_m", "blocks.0.self_attn.q.lora_A.default.weight",
                                     "lora_unet__blocks_0_self_attn_q.lora_down.weight")}
    core.file = tensors
    model = patcher()
    with caplog.at_level(logging.INFO):
        (out,) = module.LoraLoaderKeyFix().load(model, "sub/b.safetensors", 0.75)
    (path, load, convert, key_map, convert_again, load_lora) = core.calls
    assert path == ("path", "loras", "sub/b.safetensors")
    assert load == ("load", "/loras/sub/b.safetensors", True, True)
    assert convert == ("convert", sorted(tensors))
    assert key_map == ("key_map", model.model, {})
    # the model half of core's load_lora_for_models on one clone of the model: its conversion, load_lora with the
    # key map, the patches at the strength through the pack's merge, the file's metadata attached
    _, lora, used_map = load_lora
    assert convert_again == ("convert", sorted(lora)) and set(used_map) == KEY_MAP
    assert out.parent is model and clones.of(model) == [out]
    assert out.patches == {WEIGHT: [(0.75, core.patches[WEIGHT], 1.0, None, None)]}
    assert out.attachments == {"lora_metadata": {"format": "pt"}}
    assert core.merged == [("Lora Loader (Key Fix)", "sub/b.safetensors")]
    # renamed in the LoRA's order, the converted Wan Fun key (core's own conversion) kept as converted
    assert list(lora) == ["diffusion_model.blocks.0.modulation.diff", "diffusion_model.blocks.0.self_attn.q.lora_A.default.weight",
                          "lora_unet_blocks_0_self_attn_q.lora_down.weight"]
    assert list(lora.values()) == list(tensors.values())
    assert caplog.messages == ["[BCNodes] Lora Loader (Key Fix): sub/b.safetensors: 3 keys, 2 renamed (1 .diff_m -> "
                               ".modulation.diff, 1 given the diffusion_model. prefix), 0 match no module of this model"]
    assert caplog.records[0].levelno == logging.INFO


def test_unmapped_keys_are_a_warning_naming_the_first_five(module, core, caplog, patcher):
    unmapped = [f"diffusion_model.img_emb.proj.{i}.lora_A.weight" for i in range(6)]
    core.file = {k: object() for k in ["diffusion_model.head.diff_m"] + unmapped}
    with caplog.at_level(logging.INFO):
        module.LoraLoaderKeyFix().load(patcher(), "a.safetensors", 1.0)
    assert caplog.records[0].levelno == logging.WARNING
    assert caplog.messages == ["[BCNodes] Lora Loader (Key Fix): a.safetensors: 7 keys, 1 renamed (1 .diff_m -> .modulation.diff, "
                               "0 given the diffusion_model. prefix), 6 match no module of this model and are not applied: "
                               + ", ".join(unmapped[:5]) + ", ..."]
    # the unmapped keys still go to core's load_lora, which names each one ("lora key not loaded")
    assert core.calls[-1][0] == "load_lora" and set(core.calls[-1][1]) == {"diffusion_model.head.modulation.diff"} | set(unmapped)


def test_a_patch_no_weight_takes_gets_cores_not_loaded_line(module, core, caplog, patcher):
    """load_lora_for_models warns "NOT LOADED <key>" for each patch add_patches did not take; so does the loader. Its
    keys all match and none is renamed: no key fix line."""
    core.file = {"diffusion_model.blocks.0.self_attn.q.lora_A.weight": object()}
    refused = ("diffusion_model.blocks.9.self_attn.q.weight", (0, 0, 4))  # a weight the model does not hold
    core.patches = {WEIGHT: object(), refused: object()}
    with caplog.at_level(logging.INFO):
        module.LoraLoaderKeyFix().load(patcher(), "a.safetensors", 1.0)
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [(logging.WARNING, f"NOT LOADED {refused}")]


@pytest.mark.parametrize("node, name", [("LoraLoaderKeyFix", "Lora Loader (Key Fix)"),
                                        ("UnmergedLoraLoader", "Lora Loader (Unmerged)")])
def test_strength_zero_or_no_model_reads_nothing(module, core, bypass, node, name):
    """Strength 0 returns the model untouched; no MODEL (the node before gave none) is an error at any strength, not a
    None output the next node fails on. Neither reads a file."""
    model = object()
    assert getattr(module, node)().load(model, "a.safetensors", 0.0) == (model,)
    for strength in (1.0, 0.0):
        with pytest.raises(ValueError, match=rf"^{re.escape(name)}: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
            getattr(module, node)().load(None, "a.safetensors", strength)
    assert core.calls == [] and bypass.calls == []


def test_power_lora_loader_clean_lora_reaches_core_as_before(bcnodes, core, caplog, patcher):
    """Today's Power Lora Loader handed core the loaded file as it is, with no metadata; a LoRA
    with nothing to rename still reaches core exactly so, and nothing new is printed."""
    tensors = {k: object() for k in ("diffusion_model.blocks.0.self_attn.q.lora_A.weight", "diffusion_model.blocks.0.self_attn.q.lora_B.weight",
                                     "diffusion_model.blocks.0.modulation.diff", "lora_unet_blocks_0_self_attn_q.alpha")}
    core.file = tensors
    model = patcher()
    with caplog.at_level(logging.INFO):
        (out,) = bcnodes["power_lora_loader"].PowerLoraLoader().load_loras(model=model, lora_1={"on": True, "lora": "a.safetensors", "strength": 0.8})
    load_lora = core.calls[-1]
    assert load_lora[0] == "load_lora" and list(load_lora[1].items()) == list(tensors.items())
    assert out.parent is model and out.patches == {WEIGHT: [(0.8, core.patches[WEIGHT], 1.0, None, None)]}
    assert out.attachments == {}
    assert caplog.messages == []


def test_power_lora_loader_renames_each_row_and_names_it(bcnodes, core, caplog, monkeypatch, patcher, clones):
    """A .diff_m key and a prefix-less PEFT key reach core renamed; every row's patches go onto one clone of
    the model connected, in row order; the console line is KeyFix's with the row's LoRA name, only for rows
    with renames or unmapped keys."""
    files = {
        "/loras/a.safetensors": {"diffusion_model.blocks.0.diff_m": object(), "blocks.0.self_attn.q.lora_A.default.weight": object()},
        "/loras/sub/b.safetensors": {"diffusion_model.blocks.0.self_attn.q.lora_B.weight": object()},
    }
    unmapped = {"diffusion_model.img_emb.proj.0.lora_A.weight": object()}

    def load_torch_file(path, safe_load=False, return_metadata=False):
        core.calls.append(("load", path, safe_load, return_metadata))
        return dict(files[path]), core.metadata

    import comfy.utils

    monkeypatch.setattr(comfy.utils, "load_torch_file", load_torch_file)
    model = patcher()
    rows = {"lora_1": {"on": True, "lora": "a.safetensors", "strength": 0.5},
            "lora_2": {"on": False, "lora": "sub/b.safetensors", "strength": 1.0},
            "lora_4": {"on": True, "lora": "sub/b.safetensors", "strength": 1.0}}
    with caplog.at_level(logging.INFO):
        (out,) = bcnodes["power_lora_loader"].PowerLoraLoader().load_loras(model=model, **rows)
    first, second = [c for c in core.calls if c[0] == "load_lora"]
    assert list(first[1]) == ["diffusion_model.blocks.0.modulation.diff", "diffusion_model.blocks.0.self_attn.q.lora_A.default.weight"]
    assert list(first[1].values()) == list(files["/loras/a.safetensors"].values())
    assert second[1] == files["/loras/sub/b.safetensors"]
    assert out.parent is model and clones.of(model) == [out] and clones.of(out) == []
    patch = core.patches[WEIGHT]
    assert out.patches == {WEIGHT: [(0.5, patch, 1.0, None, None), (1.0, patch, 1.0, None, None)]} and out.attachments == {}
    assert core.merged == [("Power Lora Loader", "a.safetensors"), ("Power Lora Loader", "sub/b.safetensors")]
    assert caplog.messages == ["[BCNodes] Power Lora Loader: a.safetensors: 2 keys, 2 renamed (1 .diff_m -> .modulation.diff, "
                               "1 given the diffusion_model. prefix), 0 match no module of this model"]
    assert caplog.records[0].levelno == logging.INFO

    files["/loras/sub/b.safetensors"].update(unmapped)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        bcnodes["power_lora_loader"].PowerLoraLoader().load_loras(model=model, lora_1=rows["lora_4"])
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert caplog.messages == ["[BCNodes] Power Lora Loader: sub/b.safetensors: 2 keys, 0 renamed (0 .diff_m -> .modulation.diff, "
                               "0 given the diffusion_model. prefix), 1 match no module of this model and are not applied: "
                               "diffusion_model.img_emb.proj.0.lora_A.weight"]


@pytest.fixture
def bypass(bcnodes, monkeypatch):
    """A stand-in for libs/bypass_lora.add_bypass recording (patcher, patches, the row's strength); `bypass.applied`
    is what it returns."""
    lib = bcnodes["libs.bypass_lora"]
    rec = types.SimpleNamespace(calls=[], applied=lib.Applied(3, 2, [], []))

    def add_bypass(patcher, patches, row, weights=None):
        # a loader's row: constant, named by the node and the LoRA; no block weights
        assert not row.scheduled and row.node in ("Lora Loader (Unmerged)", "Power Lora Loader (Unmerged)") and weights == {}
        rec.calls.append((patcher, patches, row.strength))
        return rec.applied

    monkeypatch.setattr(lib, "add_bypass", add_bypass)
    return rec


def test_unmerged_surfaces(module, bcnodes, core):
    cls, power = module.UnmergedLoraLoader, bcnodes["power_lora_loader"]
    assert cls.INPUT_TYPES() == module.LoraLoaderKeyFix.INPUT_TYPES()
    assert (cls.RETURN_TYPES, cls.RETURN_NAMES, cls.FUNCTION, cls.CATEGORY) == (("MODEL",), ("MODEL",), "load", "BCNodes/loaders")
    upl = power.UnmergedPowerLoraLoader
    assert list(upl.INPUT_TYPES()["optional"]) == ["model"] and upl.INPUT_TYPES()["required"] == {}
    assert (upl.RETURN_TYPES, upl.RETURN_NAMES, upl.FUNCTION, upl.CATEGORY) == (("MODEL",), ("MODEL",), "load_loras", "BCNodes/loaders")
    assert not getattr(cls, "OUTPUT_NODE", False) and not getattr(upl, "OUTPUT_NODE", False)
    assert power.NODE_CLASS_MAPPINGS == {"BC_PowerLoraLoader": power.PowerLoraLoader, "BC_UnmergedPowerLoraLoader": upl}
    assert power.NODE_DISPLAY_NAME_MAPPINGS == {"BC_PowerLoraLoader": "Power Lora Loader",
                                                "BC_UnmergedPowerLoraLoader": "Power Lora Loader (Unmerged)"}


def test_unmerged_lora_loader_runs_the_lora_beside_the_weights(module, bcnodes, core, bypass, caplog, patcher):
    tensors = {k: object() for k in ("diffusion_model.blocks.0.diff_m", "diffusion_model.blocks.0.self_attn.q.lora_A.weight")}
    core.file = tensors
    bypass.applied = bcnodes["libs.bypass_lora"].Applied(3, 2, ["diffusion_model.blocks.0.modulation"], [])
    model = patcher()
    with caplog.at_level(logging.INFO):
        (out,) = module.UnmergedLoraLoader().load(model, "sub/b.safetensors", 0.75)
    assert out.parent is model and out.attachments == {"lora_metadata": {"format": "pt"}}
    (path, load, convert, key_map, load_lora) = core.calls
    assert (path, load, convert[0], key_map) == (("path", "loras", "sub/b.safetensors"), ("load", "/loras/sub/b.safetensors", True, True),
                                                 "convert", ("key_map", model.model, {}))
    assert load_lora[1] == {"diffusion_model.blocks.0.modulation.diff": tensors["diffusion_model.blocks.0.diff_m"],
                            "diffusion_model.blocks.0.self_attn.q.lora_A.weight": tensors["diffusion_model.blocks.0.self_attn.q.lora_A.weight"]}
    assert set(load_lora[2]) == KEY_MAP
    assert bypass.calls == [(out, core.patches, 0.75)]
    assert caplog.messages == ["[BCNodes] Lora Loader (Unmerged): sub/b.safetensors: 2 keys, 1 renamed (1 .diff_m -> .modulation.diff, "
                               "0 given the diffusion_model. prefix), 0 match no module of this model",
                               "[BCNodes] Lora Loader (Unmerged): sub/b.safetensors: 3 patches beside their layers "
                               "(2 on a slice of a fused weight), 1 merged (not on a Linear or conv layer): "
                               "diffusion_model.blocks.0.modulation"]
    assert [r.levelno for r in caplog.records] == [logging.INFO, logging.INFO]


def test_unmerged_keys_applied_neither_way_are_a_warning(module, bcnodes, core, bypass, caplog, patcher):
    core.file = {"diffusion_model.blocks.0.self_attn.q.lora_A.weight": object()}
    bypass.applied = bcnodes["libs.bypass_lora"].Applied(1, 0, [], [("diffusion_model.x.weight", (0, 0, 4)), "diffusion_model.y.weight"])
    with caplog.at_level(logging.INFO):
        module.UnmergedLoraLoader().load(patcher(), "a.safetensors", 1.0)
    assert caplog.messages == ["[BCNodes] Lora Loader (Unmerged): a.safetensors: 1 patches beside their layers (0 on a slice of a "
                               "fused weight), 0 merged; 2 not applied: ('diffusion_model.x.weight', (0, 0, 4)), "
                               "diffusion_model.y.weight"]
    assert [r.levelno for r in caplog.records] == [logging.WARNING]  # no key fix line: every key matched as it is


@pytest.mark.parametrize("node", ["UnmergedLoraLoader", "UnmergedPowerLoraLoader"])
def test_a_dora_file_in_bypass_is_an_error(module, bcnodes, core, bypass, node, patcher):
    """Bypass mode has no weight to take a DoRA magnitude from: a file with .dora_scale keys stops the node before
    anything is applied, pointing at the loaders that merge it."""
    core.file = {k: object() for k in ("diffusion_model.blocks.0.self_attn.q.lora_A.weight",
                                       "diffusion_model.blocks.0.self_attn.q.dora_scale")}
    model = patcher()
    if node == "UnmergedLoraLoader":
        run, name = lambda: module.UnmergedLoraLoader().load(model, "a.safetensors", 1.0), "Lora Loader (Unmerged)"
    else:
        loader = bcnodes["power_lora_loader"].UnmergedPowerLoraLoader
        run, name = lambda: loader().load_loras(model=model, lora_1={"on": True, "lora": "a.safetensors", "strength": 1.0}), loader.LOG_NAME
    with pytest.raises(ValueError, match=rf"^{re.escape(name)}: a\.safetensors is a DoRA \(1 modules carry a magnitude, "
                                         r"\.dora_scale\), which bypass mode cannot apply: .* Lora Loader \(Key Fix\), Power "
                                         r"Lora Loader, or Scheduled Lora Loader at a constant strength\.$"):
        run()
    assert bypass.calls == [] and not any(c[0] == "load_lora" for c in core.calls)


def test_unmerged_power_rows_on_one_clone_in_bypass(bcnodes, core, bypass, caplog, capsys, patcher, clones):
    core.file = {"diffusion_model.blocks.0.self_attn.q.lora_A.weight": object()}
    model = patcher()
    rows = {"lora_1": {"on": True, "lora": "a.safetensors", "strength": 0.5},
            "lora_2": {"on": True, "lora": "None", "strength": 1.0},
            "lora_3": {"on": True, "lora": "sub/b.safetensors", "strength": 1.0}}
    with caplog.at_level(logging.INFO):
        (out,) = bcnodes["power_lora_loader"].UnmergedPowerLoraLoader().load_loras(model=model, **rows)
    (first, _, s1), (second, _, s2) = bypass.calls
    assert first is second is out and out.parent is model and clones.of(model) == [out] and (s1, s2) == (0.5, 1.0)
    assert out.attachments == {}
    assert capsys.readouterr().out == "" and caplog.messages == []

    # a row that merges a patch (a norm's difference, say) prints its line, naming it
    bypass.applied = bcnodes["libs.bypass_lora"].Applied(1, 0, ["diffusion_model.norm.weight"], [])
    with caplog.at_level(logging.INFO):
        bcnodes["power_lora_loader"].UnmergedPowerLoraLoader().load_loras(model=model, lora_1=rows["lora_1"])
    assert caplog.messages == ["[BCNodes] Power Lora Loader (Unmerged): a.safetensors: 1 patches beside their layers (0 on a "
                               "slice of a fused weight), 1 merged (not on a Linear or conv layer): diffusion_model.norm.weight"]


@pytest.mark.parametrize("node", ["PowerLoraLoader", "UnmergedPowerLoraLoader"])
def test_power_row_with_a_missing_file_stops(bcnodes, core, bypass, node, patcher):
    """A row that is on, at a strength other than 0, whose LoRA file is not in the loras folder: an error naming it,
    before any row is applied. Off, strength 0 and "None" rows are skipped without a lookup."""
    loader = getattr(bcnodes["power_lora_loader"], node)
    name = loader.LOG_NAME
    with pytest.raises(ValueError, match=rf"^{re.escape(name)}: LoRA not found in the loras folder: missing\.safetensors\. "):
        loader().load_loras(model=patcher(), lora_1={"on": True, "lora": "missing.safetensors", "strength": 1.0})
    model = patcher()
    assert loader().load_loras(model=model, lora_1={"on": False, "lora": "missing.safetensors", "strength": 1.0},
                               lora_2={"on": True, "lora": "missing.safetensors", "strength": 0.0},
                               lora_3={"on": True, "lora": "None", "strength": 1.0}) == (model,)
    assert core.calls == [] and bypass.calls == []


@pytest.mark.parametrize("node", ["LoraLoaderKeyFix", "UnmergedLoraLoader", "PowerLoraLoader", "UnmergedPowerLoraLoader"])
def test_a_lora_the_model_takes_no_key_of_stops(module, bcnodes, core, bypass, node, patcher):
    """Every LoRA loader of the pack: a LoRA none of whose keys matches a layer of the model (core's load_lora gives no
    patch) is an error naming the node and the LoRA; nothing is added."""
    core.file = {"diffusion_model.img_emb.proj.0.lora_A.weight": object()}
    core.patches = {}
    model = patcher()
    if node.endswith("PowerLoraLoader"):
        loader = getattr(bcnodes["power_lora_loader"], node)
        run, name = lambda: loader().load_loras(model=model, lora_1={"on": True, "lora": "a.safetensors", "strength": 1.0}), loader.LOG_NAME
    else:
        run = lambda: getattr(module, node)().load(model, "a.safetensors", 1.0)
        name = "Lora Loader (Key Fix)" if node == "LoraLoaderKeyFix" else "Lora Loader (Unmerged)"
    with pytest.raises(ValueError, match=rf"^{re.escape(name)}: a\.safetensors changes nothing in this model: none of "
                                         r"its 1 keys matches a layer of it\."):
        run()
    assert bypass.calls == [] and model.patches == {}


@pytest.mark.parametrize("node", ["PowerLoraLoader", "UnmergedPowerLoraLoader"])
def test_power_rows_on_with_no_model_stop(bcnodes, core, bypass, node):
    """The model input is optional on the node: with no MODEL connected it stops with an error naming the node, with a
    row on or none (the node runs only when its output is used), not a None output the next node fails on."""
    loader = getattr(bcnodes["power_lora_loader"], node)
    for rows in ({"lora_1": {"on": True, "lora": "a.safetensors", "strength": 1.0}},
                 {"lora_1": {"on": False, "lora": "a.safetensors", "strength": 1.0}}, {}):
        with pytest.raises(ValueError, match=rf"^{re.escape(loader.LOG_NAME)}: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
            loader().load_loras(**rows)
    assert core.calls == [] and bypass.calls == []


def test_power_row_saved_name_found_elsewhere(bcnodes, core, monkeypatch, caplog):
    """A row's saved name not at its path: one listed file it names (no extension, or below a subfolder) is used with
    an info line naming it; several are an error listing them, since which one the row meant is not known."""
    import folder_paths as fp

    power = bcnodes["power_lora_loader"]
    with caplog.at_level(logging.INFO):
        assert power._lora_path("b.safetensors", "Power Lora Loader") == "/loras/sub/b.safetensors"
    assert caplog.messages == ["[BCNodes] Power Lora Loader: LoRA b.safetensors is not in the loras folder at that path; "
                               "using sub/b.safetensors"]
    listed = ["x/style.safetensors", "y/style.safetensors"]
    monkeypatch.setattr(fp, "get_filename_list", lambda name: listed if name == "loras" else [])
    monkeypatch.setattr(fp, "get_full_path", lambda folder, name: f"/loras/{name}" if name in listed else None)
    with pytest.raises(ValueError, match=r"^Power Lora Loader: LoRA style\.safetensors is not in the loras folder at that "
                                         r"path, and 2 files match it: x/style\.safetensors, y/style\.safetensors\. "):
        power._lora_path("style.safetensors", "Power Lora Loader")
