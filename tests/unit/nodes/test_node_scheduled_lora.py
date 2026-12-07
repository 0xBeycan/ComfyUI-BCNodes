"""Scheduled Lora Loader and Scheduled Lora Stack (nodes/scheduled_lora.py) through the node methods, with stand-ins for
pipelines/lora.py's add_lora and add_bypass_lora and for folder_paths' lookups:

- the surfaces: a MODEL in and out under BCNodes/loaders; the loader's LoRA, three strengths, uncond factor, the two
  boundaries, the ramp and the block weights; the stack's four slots (None by default) sharing the boundaries, the
  ramp and the block weights;
- invalid boundaries or a blend out of range, or no MODEL, stop before any file is looked up;
- all three strengths 0: the model connected, no file looked up; equal strengths, no block weights and uncond factor 1:
  the LoRA merged (add_lora at that strength, no metadata) on one clone; otherwise add_bypass_lora with the three-phase
  schedule (the curve at the node's boundaries and ramp), the uncond factor and the block weights; equal strengths
  with an uncond factor or block weights: a constant row beside the weights (no schedule);
- the stack: slots None or at 0 skipped, the others onto one clone in slot order; none used: the model connected.

The model is core's ModelPatcher around an empty torch module (model_patcher), its clones recorded (clones). The curve
and the block parsing are tests/unit/libs/test_lib_lora_schedule.py; the engine and both nodes on a real (tiny)
Z-Image through ComfyUI's executor are
tests/unit/nodes/test_node_scheduled_lora_runtime.py.
"""

import types

import pytest


@pytest.fixture
def module(bcnodes):
    return bcnodes["scheduled_lora"]


@pytest.fixture
def lora(bcnodes, monkeypatch):
    """Stand-ins for add_lora / add_bypass_lora and folder_paths' lookups, recording their calls."""
    import folder_paths as fp

    rec = types.SimpleNamespace(calls=[])
    pipe = bcnodes["pipelines.lora"]
    monkeypatch.setattr(fp, "get_filename_list", lambda name: ["a.safetensors", "b.safetensors"] if name == "loras" else [])

    def get_full_path_or_raise(folder, name):
        rec.calls.append(("path", folder, name))
        return f"/loras/{name}"

    def add_lora(model, path, strength, node, lora_name, *, log_clean, with_metadata):
        rec.calls.append(("merge", model, path, strength, node, lora_name, log_clean, with_metadata))

    def add_bypass_lora(model, path, strength, node, lora_name, *, log_clean, with_metadata, schedule=None,
                        uncond_factor=1.0, block_weights=""):
        rec.calls.append(("bypass", model, path, strength, node, lora_name, with_metadata, schedule, uncond_factor,
                          block_weights))

    monkeypatch.setattr(fp, "get_full_path_or_raise", get_full_path_or_raise)
    monkeypatch.setattr(pipe, "add_lora", add_lora)
    monkeypatch.setattr(pipe, "add_bypass_lora", add_bypass_lora)
    return rec


PHASES = dict(sigma_early_end=0.8, sigma_late_start=0.4, blend=0.0, block_weights="")


def load(module, model, early, mid, late, uncond_factor=1.0, **phases):
    return module.ScheduledLoraLoader().load(model, "a.safetensors", early, mid, late, uncond_factor,
                                             **{**PHASES, **phases})


def test_the_surfaces(module, lora):
    loader, stack = module.ScheduledLoraLoader, module.ScheduledLoraStack
    required = loader.INPUT_TYPES()["required"]
    assert list(required) == ["model", "lora_name", "strength_early", "strength_mid", "strength_late", "uncond_factor",
                              "sigma_early_end", "sigma_late_start", "blend", "block_weights"]
    assert required["lora_name"][0] == ["a.safetensors", "b.safetensors"]
    assert [required[k][1]["default"] for k in list(required)[2:]] == [1.0, 1.0, 1.0, 1.0, 0.85, 0.35, 0.05, ""]
    slots = stack.INPUT_TYPES()["required"]
    assert list(slots)[:6] == ["model", "lora_1", "strength_early_1", "strength_mid_1", "strength_late_1", "uncond_factor_1"]
    assert list(slots)[-4:] == ["sigma_early_end", "sigma_late_start", "blend", "block_weights"] and len(slots) == 25
    assert slots["lora_4"][0] == ["None", "a.safetensors", "b.safetensors"] and slots["lora_4"][1]["default"] == "None"
    for cls in (loader, stack):
        assert (cls.RETURN_TYPES, cls.CATEGORY, cls.FUNCTION) == (("MODEL",), "BCNodes/loaders", "load")
    assert module.NODE_DISPLAY_NAME_MAPPINGS == {"BC_ScheduledLoraLoader": "Scheduled Lora Loader",
                                                 "BC_ScheduledLoraStack": "Scheduled Lora Stack"}


@pytest.mark.parametrize("phases", [dict(sigma_early_end=0.3), dict(sigma_late_start=0.8), dict(blend=0.3)])
def test_invalid_boundaries_stop_before_any_file(module, lora, phases, model_patcher):
    with pytest.raises(ValueError, match=r"^Scheduled Lora Loader: "):
        load(module, model_patcher(), 1.0, 0.5, 0.0, **phases)
    with pytest.raises(ValueError, match=r"^Scheduled Lora Stack: "):
        module.ScheduledLoraStack().load(model_patcher(), **{**PHASES, **phases}, lora_1="a.safetensors",
                                         strength_early_1=1.0, strength_mid_1=0.0, strength_late_1=0.0,
                                         uncond_factor_1=1.0)
    assert lora.calls == []


def test_no_model_stops(module, lora):
    """No MODEL on the input (the node before gave none) is an error naming the node, at any strength, before any file
    is looked up: the output is used, and None there fails the next node."""
    with pytest.raises(ValueError, match=r"^Scheduled Lora Loader: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
        load(module, None, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match=r"^Scheduled Lora Stack: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
        module.ScheduledLoraStack().load(None, **PHASES, **{f"lora_{i}": "None" for i in range(1, 5)})
    assert lora.calls == []


def test_all_zero_is_the_model_connected(module, lora, model_patcher, clones):
    model = model_patcher()
    assert load(module, model, 0.0, 0.0, 0.0, uncond_factor=0.5, block_weights="0:2") == (model,)
    assert lora.calls == [] and clones.of(model) == []


def test_a_constant_strength_is_merged(module, lora, model_patcher, clones):
    model = model_patcher()
    (out,) = load(module, model, 0.6, 0.6, 0.6)
    assert out.parent is model and clones.of(model) == [out]
    assert lora.calls == [("path", "loras", "a.safetensors"),
                          ("merge", out, "/loras/a.safetensors", 0.6, "Scheduled Lora Loader", "a.safetensors", True, False)]


def test_a_schedule_runs_beside_the_weights(module, bcnodes, lora, model_patcher):
    model = model_patcher()
    (out,) = load(module, model, 1.0, 0.5, 0.0, uncond_factor=0.75, block_weights="0-3:0.5", blend=0.1)
    assert lora.calls[0] == ("path", "loras", "a.safetensors")
    _, patched, file, strength, node, name, with_metadata, schedule, uncond, blocks = lora.calls[1]
    assert (patched, file, strength, node, name, with_metadata, uncond, blocks) == \
        (out, "/loras/a.safetensors", 1.0, "Scheduled Lora Loader", "a.safetensors", False, 0.75, "0-3:0.5")
    curve = bcnodes["libs.lora_schedule"].three_phase_curve
    for sigma in (1.0, 0.82, 0.8, 0.6, 0.41, 0.4, 0.0):
        assert schedule(sigma, [1.0, 0.0]) == curve(sigma, 1.0, 0.5, 0.0, 0.8, 0.4, 0.1)


@pytest.mark.parametrize("extra", [dict(uncond_factor=0.5), dict(block_weights="other:0")])
def test_equal_strengths_with_a_factor_or_block_weights_are_a_constant_row(module, lora, extra, model_patcher):
    (out,) = load(module, model_patcher(), 0.6, 0.6, 0.6, **extra)
    call = lora.calls[1]
    assert call[0] == "bypass" and call[1] is out and call[3] == 0.6 and call[7] is None


def test_the_stack_skips_empty_slots_and_uses_one_clone(module, lora, model_patcher, clones):
    model = model_patcher()
    slots = {}
    for i, (name, strengths) in enumerate((("None", (1, 1, 1)), ("a.safetensors", (0.5, 0.5, 0.5)),
                                           ("b.safetensors", (0, 0, 0)), ("b.safetensors", (1.0, 0.0, 0.0))), 1):
        slots.update({f"lora_{i}": name, f"strength_early_{i}": strengths[0], f"strength_mid_{i}": strengths[1],
                      f"strength_late_{i}": strengths[2], f"uncond_factor_{i}": 1.0})
    (out,) = module.ScheduledLoraStack().load(model, **PHASES, **slots)
    assert out.parent is model and clones.of(model) == [out]
    used = [(c[0], c[1], c[5]) for c in lora.calls if c[0] != "path"]
    assert used == [("merge", out, "a.safetensors"), ("bypass", out, "b.safetensors")]
    assert [c[2] for c in lora.calls if c[0] == "path"] == ["a.safetensors", "b.safetensors"]
    empty = {**slots, "lora_2": "None", "lora_4": "None"}
    assert module.ScheduledLoraStack().load(model, **PHASES, **empty) == (model,) and clones.of(model) == [out]
