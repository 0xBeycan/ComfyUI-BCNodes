"""Lora Loader (Key Fix) (nodes/lora_key_fix.py) through the node method, with stand-ins for the core
functions it calls (comfy.utils.load_torch_file, comfy.lora_convert.convert_lora,
comfy.lora.model_lora_keys_unet, comfy.sd.load_lora_for_models, folder_paths):

- the surface: a MODEL, a LoRA from models/loras and a strength in, a MODEL out, under BCNodes/loaders;
- the file is read with its metadata and goes through core's format conversion first; the key map is
  built from the model's own BaseModel; core gets the renamed dict, the same tensors, no CLIP, the
  strength for the model, 0 for the CLIP and the file's metadata, and its patched model comes out;
- the console line: keys, renames by kind, keys that match no module (a warning naming the first
  five when there are any);
- strength 0 returns the model untouched and reads no file; no model (None) comes out as None.

Power Lora Loader (nodes/power_lora_loader.py) applies each row through the same path
(pipelines/lora.py):
- a LoRA with nothing to rename reaches core as before the key fix (the file's keys and tensors, in
  its order, no metadata) and prints nothing;
- a row's .diff_m and prefix-less PEFT keys reach core renamed, rows chain, and the console line
  (KeyFix's wording, the row's LoRA name) comes only for a row with renames or unmapped keys, a
  warning for unmapped keys.

Quantized Lora Loader (nodes/lora_key_fix.py) and Quantized Power Lora Loader
(nodes/power_lora_loader.py) take the same surfaces and the same key fix, then pipelines/lora.py's
bypass path, with a stand-in for libs/bypass_lora.add_bypass:
- core's load_lora gets the renamed LoRA and the key map the key fix used; add_bypass gets a clone of
  the model, core's patches and the strength; the clone comes out, with the file's metadata attached
  by the single loader only;
- the console line after the key fix's: adapters beside their weights (on slices), patches merged; a
  warning naming the keys applied neither way, and one for a DoRA file;
- strength 0 / no model as the Key Fix node; Power rows chain, each named by the quantized node.

The renames themselves are tests/layers/libs/test_lib_lora_keys.py; both nodes against core's real
loader on a real (tiny) Wan model, and the bypass nodes on a real (tiny) Z-Image, are
tests/test_runtime.py.
"""

import logging
import sys
import types

import pytest

KEY_MAP = {"diffusion_model.blocks.0.modulation", "diffusion_model.blocks.0.self_attn.q",
           "lora_unet_blocks_0_self_attn_q", "diffusion_model.head.modulation"}


@pytest.fixture
def module(bcnodes):
    return bcnodes["lora_key_fix"]


@pytest.fixture
def core(monkeypatch, comfy_stubs):
    """Stand-ins for the core functions, recording their calls; `core.file` is what the LoRA file holds."""
    rec = types.SimpleNamespace(file={}, metadata={"format": "pt"}, calls=[], patched=types.SimpleNamespace(model=object()),
                                patches={"diffusion_model.blocks.0.self_attn.q.weight": object()})
    fp = sys.modules["folder_paths"]
    comfy = sys.modules["comfy"]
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

    def load_lora_for_models(model, clip, lora, strength_model, strength_clip, lora_metadata=None):
        rec.calls.append(("apply", model, clip, lora, strength_model, strength_clip, lora_metadata))
        return rec.patched, None

    monkeypatch.setattr(fp, "get_full_path_or_raise", get_full_path_or_raise, raising=False)
    monkeypatch.setattr(sys.modules["comfy.utils"], "load_torch_file", load_torch_file, raising=False)
    for name, fns in (("lora_convert", {"convert_lora": convert_lora}), ("lora", {"model_lora_keys_unet": model_lora_keys_unet, "load_lora": load_lora}),
                      ("sd", {"load_lora_for_models": load_lora_for_models})):
        mod = types.ModuleType(f"comfy.{name}")
        for fn_name, fn in fns.items():
            setattr(mod, fn_name, fn)
        monkeypatch.setitem(sys.modules, f"comfy.{name}", mod)
        monkeypatch.setattr(comfy, name, mod, raising=False)
    return rec


def test_the_surface(module, core):
    cls = module.LoraLoaderKeyFix
    required = cls.INPUT_TYPES()["required"]
    assert list(required) == ["model", "lora_name", "strength"]
    assert required["model"][0] == "MODEL" and required["lora_name"][0] == ["a.safetensors", "sub/b.safetensors"]
    assert required["strength"][0] == "FLOAT" and required["strength"][1]["default"] == 1.0
    assert (cls.RETURN_TYPES, cls.RETURN_NAMES, cls.FUNCTION, cls.CATEGORY) == (("MODEL",), ("MODEL",), "load", "BCNodes/loaders")
    assert not getattr(cls, "OUTPUT_NODE", False)
    assert module.NODE_CLASS_MAPPINGS == {"BC_LoraLoaderKeyFix": cls, "BC_QuantizedLoraLoader": module.QuantizedLoraLoader}
    assert module.NODE_DISPLAY_NAME_MAPPINGS == {"BC_LoraLoaderKeyFix": "Lora Loader (Key Fix)",
                                                 "BC_QuantizedLoraLoader": "Quantized Lora Loader"}


def test_core_gets_the_renamed_lora(module, core, caplog):
    tensors = {k: object() for k in ("diffusion_model.blocks.0.diff_m", "blocks.0.self_attn.q.lora_A.default.weight",
                                     "lora_unet__blocks_0_self_attn_q.lora_down.weight")}
    core.file = tensors
    model = types.SimpleNamespace(model=object())
    with caplog.at_level(logging.INFO):
        out = module.LoraLoaderKeyFix().load(model, "sub/b.safetensors", 0.75)
    assert out == (core.patched,)
    (path, load, convert, key_map, apply) = core.calls
    assert path == ("path", "loras", "sub/b.safetensors")
    assert load == ("load", "/loras/sub/b.safetensors", True, True)
    assert convert == ("convert", sorted(tensors))
    assert key_map == ("key_map", model.model, {})
    _, applied_to, clip, lora, strength, strength_clip, metadata = apply
    assert (applied_to, clip, strength, strength_clip, metadata) == (model, None, 0.75, 0, {"format": "pt"})
    # renamed in the LoRA's order, the converted Wan Fun key (core's own conversion) kept as converted
    assert list(lora) == ["diffusion_model.blocks.0.modulation.diff", "diffusion_model.blocks.0.self_attn.q.lora_A.default.weight",
                          "lora_unet_blocks_0_self_attn_q.lora_down.weight"]
    assert list(lora.values()) == list(tensors.values())
    assert caplog.messages == ["[BCNodes] Lora Loader (Key Fix): sub/b.safetensors: 3 keys, 2 renamed (1 .diff_m -> "
                               ".modulation.diff, 1 given the diffusion_model. prefix), 0 match no module of this model"]
    assert caplog.records[0].levelno == logging.INFO


def test_unmapped_keys_are_a_warning_naming_the_first_five(module, core, caplog):
    unmapped = [f"diffusion_model.img_emb.proj.{i}.lora_A.weight" for i in range(6)]
    core.file = {k: object() for k in ["diffusion_model.head.diff_m"] + unmapped}
    with caplog.at_level(logging.INFO):
        module.LoraLoaderKeyFix().load(types.SimpleNamespace(model=object()), "a.safetensors", 1.0)
    assert caplog.records[0].levelno == logging.WARNING
    assert caplog.messages == ["[BCNodes] Lora Loader (Key Fix): a.safetensors: 7 keys, 1 renamed (1 .diff_m -> .modulation.diff, "
                               "0 given the diffusion_model. prefix), 6 match no module of this model and are not applied: "
                               + ", ".join(unmapped[:5]) + ", ..."]
    # the unmapped keys still go to core, which names each one ("lora key not loaded")
    assert set(core.calls[-1][3]) == {"diffusion_model.head.modulation.diff"} | set(unmapped)


def test_strength_zero_or_no_model_reads_nothing(module, core):
    model = object()
    assert module.LoraLoaderKeyFix().load(model, "a.safetensors", 0.0) == (model,)
    assert module.LoraLoaderKeyFix().load(None, "a.safetensors", 1.0) == (None,)
    assert core.calls == []


def test_power_lora_loader_clean_lora_reaches_core_as_before(bcnodes, core, caplog):
    """Today's Power Lora Loader handed core the loaded file as it is, with no metadata; a LoRA
    with nothing to rename still reaches core exactly so, and nothing new is printed."""
    tensors = {k: object() for k in ("diffusion_model.blocks.0.self_attn.q.lora_A.weight", "diffusion_model.blocks.0.self_attn.q.lora_B.weight",
                                     "diffusion_model.blocks.0.modulation.diff", "lora_unet_blocks_0_self_attn_q.alpha")}
    core.file = tensors
    model = types.SimpleNamespace(model=object())
    with caplog.at_level(logging.INFO):
        out = bcnodes["power_lora_loader"].PowerLoraLoader().load_loras(model=model, lora_1={"on": True, "lora": "a.safetensors", "strength": 0.8})
    assert out == (core.patched,)
    apply = core.calls[-1]
    assert apply[0] == "apply"
    _, applied_to, clip, lora, strength, strength_clip, metadata = apply
    assert (applied_to, clip, strength, strength_clip, metadata) == (model, None, 0.8, 0, None)
    assert list(lora.items()) == list(tensors.items())
    assert caplog.messages == []


def test_power_lora_loader_renames_each_row_and_names_it(bcnodes, core, caplog, monkeypatch):
    """A .diff_m key and a prefix-less PEFT key reach core renamed; the rows chain; the console line
    is KeyFix's with the row's LoRA name, only for rows with renames or unmapped keys."""
    files = {
        "/loras/a.safetensors": {"diffusion_model.blocks.0.diff_m": object(), "blocks.0.self_attn.q.lora_A.default.weight": object()},
        "/loras/sub/b.safetensors": {"diffusion_model.blocks.0.self_attn.q.lora_B.weight": object()},
    }
    unmapped = {"diffusion_model.img_emb.proj.0.lora_A.weight": object()}

    def load_torch_file(path, safe_load=False, return_metadata=False):
        core.calls.append(("load", path, safe_load, return_metadata))
        return dict(files[path]), core.metadata

    monkeypatch.setattr(sys.modules["comfy.utils"], "load_torch_file", load_torch_file)
    model = types.SimpleNamespace(model=object())
    rows = {"lora_1": {"on": True, "lora": "a.safetensors", "strength": 0.5},
            "lora_2": {"on": False, "lora": "sub/b.safetensors", "strength": 1.0},
            "lora_4": {"on": True, "lora": "sub/b.safetensors", "strength": 1.0}}
    with caplog.at_level(logging.INFO):
        out = bcnodes["power_lora_loader"].PowerLoraLoader().load_loras(model=model, **rows)
    assert out == (core.patched,)
    first, second = [c for c in core.calls if c[0] == "apply"]
    assert list(first[3]) == ["diffusion_model.blocks.0.modulation.diff", "diffusion_model.blocks.0.self_attn.q.lora_A.default.weight"]
    assert list(first[3].values()) == list(files["/loras/a.safetensors"].values())
    assert (first[1], first[4], first[6]) == (model, 0.5, None)
    assert (second[1], second[3], second[4]) == (core.patched, files["/loras/sub/b.safetensors"], 1.0)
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


class Patcher:
    """A ModelPatcher stand-in: its BaseModel (a clone shares it), clone() recording its source, attachments."""

    def __init__(self, source=None):
        self.model = source.model if source else object()
        self.source = source
        self.attachments = {}

    def clone(self):
        return Patcher(self)

    def set_attachments(self, key, value):
        self.attachments[key] = value


@pytest.fixture
def bypass(bcnodes, monkeypatch):
    """A stand-in for libs/bypass_lora.add_bypass recording (patcher, patches, strength); `bypass.applied`
    is what it returns."""
    lib = bcnodes["libs.bypass_lora"]
    rec = types.SimpleNamespace(calls=[], applied=lib.Applied(3, 2, 1, []))

    def add_bypass(patcher, patches, strength):
        rec.calls.append((patcher, patches, strength))
        return rec.applied

    monkeypatch.setattr(lib, "add_bypass", add_bypass)
    return rec


def test_quantized_surfaces(module, bcnodes, core):
    cls, power = module.QuantizedLoraLoader, bcnodes["power_lora_loader"]
    assert cls.INPUT_TYPES() == module.LoraLoaderKeyFix.INPUT_TYPES()
    assert (cls.RETURN_TYPES, cls.RETURN_NAMES, cls.FUNCTION, cls.CATEGORY) == (("MODEL",), ("MODEL",), "load", "BCNodes/loaders")
    qp = power.QuantizedPowerLoraLoader
    assert list(qp.INPUT_TYPES()["optional"]) == ["model"] and qp.INPUT_TYPES()["required"] == {}
    assert (qp.RETURN_TYPES, qp.RETURN_NAMES, qp.FUNCTION, qp.CATEGORY) == (("MODEL",), ("MODEL",), "load_loras", "BCNodes/loaders")
    assert not getattr(cls, "OUTPUT_NODE", False) and not getattr(qp, "OUTPUT_NODE", False)
    assert power.NODE_CLASS_MAPPINGS == {"BC_PowerLoraLoader": power.PowerLoraLoader, "BC_QuantizedPowerLoraLoader": qp}
    assert power.NODE_DISPLAY_NAME_MAPPINGS == {"BC_PowerLoraLoader": "Power Lora Loader",
                                                "BC_QuantizedPowerLoraLoader": "Quantized Power Lora Loader"}


def test_quantized_lora_loader_runs_the_lora_beside_the_weights(module, core, bypass, caplog):
    tensors = {k: object() for k in ("diffusion_model.blocks.0.diff_m", "diffusion_model.blocks.0.self_attn.q.lora_A.weight")}
    core.file = tensors
    model = Patcher()
    with caplog.at_level(logging.INFO):
        (out,) = module.QuantizedLoraLoader().load(model, "sub/b.safetensors", 0.75)
    assert out.source is model and out.attachments == {"lora_metadata": {"format": "pt"}}
    (path, load, convert, key_map, load_lora) = core.calls
    assert (path, load, convert[0], key_map) == (("path", "loras", "sub/b.safetensors"), ("load", "/loras/sub/b.safetensors", True, True),
                                                 "convert", ("key_map", model.model, {}))
    assert load_lora[1] == {"diffusion_model.blocks.0.modulation.diff": tensors["diffusion_model.blocks.0.diff_m"],
                            "diffusion_model.blocks.0.self_attn.q.lora_A.weight": tensors["diffusion_model.blocks.0.self_attn.q.lora_A.weight"]}
    assert set(load_lora[2]) == KEY_MAP
    assert bypass.calls == [(out, core.patches, 0.75)]
    assert caplog.messages == ["[BCNodes] Quantized Lora Loader: sub/b.safetensors: 2 keys, 1 renamed (1 .diff_m -> .modulation.diff, "
                               "0 given the diffusion_model. prefix), 0 match no module of this model",
                               "[BCNodes] Quantized Lora Loader: sub/b.safetensors: 3 adapters beside their weights "
                               "(2 on a slice of a fused weight), 1 patches merged"]
    assert [r.levelno for r in caplog.records] == [logging.INFO, logging.INFO]


def test_quantized_keys_applied_neither_way_and_dora_are_warnings(module, bcnodes, core, bypass, caplog):
    core.file = {k: object() for k in ("diffusion_model.blocks.0.self_attn.q.lora_A.weight", "diffusion_model.blocks.0.self_attn.q.dora_scale")}
    bypass.applied = bcnodes["libs.bypass_lora"].Applied(1, 0, 0, [("diffusion_model.x.weight", (0, 0, 4)), "diffusion_model.y.weight"])
    with caplog.at_level(logging.INFO):
        module.QuantizedLoraLoader().load(Patcher(), "a.safetensors", 1.0)
    assert caplog.messages[1:] == ["[BCNodes] Quantized Lora Loader: a.safetensors: 1 adapters beside their weights (0 on a slice of a "
                                   "fused weight), 0 patches merged, 2 not applied: ('diffusion_model.x.weight', (0, 0, 4)), "
                                   "diffusion_model.y.weight",
                                   "[BCNodes] Quantized Lora Loader: a.safetensors: 1 modules carry a DoRA magnitude (.dora_scale), "
                                   "which bypass mode leaves out: they get the plain LoRA"]
    assert [r.levelno for r in caplog.records] == [logging.INFO, logging.WARNING, logging.WARNING]


def test_quantized_strength_zero_or_no_model_reads_nothing(module, core, bypass):
    model = object()
    assert module.QuantizedLoraLoader().load(model, "a.safetensors", 0.0) == (model,)
    assert module.QuantizedLoraLoader().load(None, "a.safetensors", 1.0) == (None,)
    assert core.calls == [] and bypass.calls == []


def test_quantized_power_rows_chain_in_bypass(bcnodes, core, bypass, caplog, capsys):
    core.file = {"diffusion_model.blocks.0.self_attn.q.lora_A.weight": object()}
    model = Patcher()
    rows = {"lora_1": {"on": True, "lora": "a.safetensors", "strength": 0.5},
            "lora_2": {"on": True, "lora": "missing.safetensors", "strength": 1.0},
            "lora_3": {"on": True, "lora": "sub/b.safetensors", "strength": 1.0}}
    with caplog.at_level(logging.INFO):
        (out,) = bcnodes["power_lora_loader"].QuantizedPowerLoraLoader().load_loras(model=model, **rows)
    (first, _, s1), (second, _, s2) = bypass.calls
    assert (first.source, second.source, out, s1, s2) == (model, first, second, 0.5, 1.0)
    assert first.attachments == {} and second.attachments == {}
    assert "[BCNodes] Quantized Power Lora Loader: LoRA not found, skipping: missing.safetensors" in capsys.readouterr().out
    assert caplog.messages == []
