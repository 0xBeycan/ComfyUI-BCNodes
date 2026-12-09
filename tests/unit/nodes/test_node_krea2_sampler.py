"""Krea 2 Sampler (nodes/krea2_sampler.py) with every layer it calls recorded (the shift, the LoRA file lookup and
loads, Depth Anything, Pose Detection, the depth control, the prompt encode, the sampler, the decode, VAE DeGrid):

  - the surface: inputs in order (sockets, widgets, the prompt boxes last), defaults, outputs, heavy outputs;
  - every combination of control (none, depth, pose), style (off, on) and cfg (1, 4.5): two clones of the input, both
    with Krea 2 Shift auto; the style LoRA read once and put on both; the pose LoRA with the kv_cache (the pose map of
    the photo fitted to the latent's pixel size, a reference at its own size; the kv_cache for it alone, a style image
    before it left to core's own pass) and the depth control (the depth map at that size) on the sampled clone only;
    exactly one encode of the positive for sampling, its references the style image then the pose map (none: a plain
    encode, no VAE); below cfg 2 the negative is the positive zeroed out (the
    negative prompt not encoded, one console line when it is not empty), at 2 or more a plain encode of the negative
    prompt; a disabled feature does no work, its image ignored;
  - one sampler run on the sampled clone, the features in step windows: a control runs steps [0, steps x control_end),
    the style [steps x style_start, steps x style_end); a feature in every step is merged (the run of the node before
    the windows), one in part of the steps runs beside the weights in its window (the style LoRA a scheduled bypass row,
    the pose LoRA through add_bypass_lora, the kv_cache and the depth control given the window); the prompt encoded once
    for each set of references the steps use, in step order, each tagged and CondSwitch picking the call's own by its
    step; a style window with no step stops;
  - the outputs for a detailer: the model output carries the shift and the style LoRA only; positive is the sampling
    conditioning of the steps with the style image only, else an encode of its own; negative its negative;
  - errors before any work: an enabled feature without its image, a batch of more than one image;
  - one console line with preset, steps, cfg, the shift side and mu, the features and LoRA files, the references.
The unused outputs (image, positive, negative): tests/unit/nodes/test_node_unused_outputs.py.

The model is core's ModelPatcher around an empty torch module (model_patcher); what the recorded layers put on a clone
(the shift, the LoRA patches, the depth control) is recorded by clone in `state`; the wrappers are the clone's own, run
by core's WrapperExecutor. The VAE is a stand-in (a model).
"""

import collections
import types

import pytest
import torch
from comfy.patcher_extension import WrapperExecutor

LATENT = {"samples": torch.zeros(1, 16, 12, 10)}  # 96 x 80 px at the VAE's 8
POSITIVE, NEGATIVE = "a lighthouse at dusk", "blurry"


class VAE:
    """A VAE (a model) as the node reads it: 8 px per latent cell."""

    def spacial_compression_encode(self):
        return 8


# The fixture `sampler` under another function name: test_node_unused_outputs.py imports sampler_fixture to register
# it and takes `sampler` as an argument, which then shadows no imported name.
@pytest.fixture(name="sampler")
def sampler_fixture(bcnodes, monkeypatch, model_patcher):
    """The node module with its layers recorded in `calls` (each call's arguments, in order, by name) and what they put
    on each clone in `state` (by clone: its patches, its shift, its control); `new_model()` makes the model input."""
    calls = {name: [] for name in ("put_on", "kv_cache", "lora_path", "lora_patches", "put_patches", "add_lora",
                                   "add_bypass", "add_bypass_lora", "estimate", "apply_depth", "pose_models",
                                   "pose_detection", "encode", "ksampler", "decode", "undecoded", "degrid")}
    state = collections.defaultdict(lambda: types.SimpleNamespace(patches=[], shift=None, control=None))
    files = bcnodes["models.krea2.weights"].FILES

    def put_on(patcher, mode, manual):
        calls["put_on"].append((patcher, mode, manual))
        state[patcher].shift = (mode, manual)

    def encode(clip, prompt, vae, images, keep_size=()):
        calls["encode"].append((clip, prompt, vae, images, keep_size))
        return [[torch.full((1, 3, 4), float(len(calls["encode"]))), {"prompt": prompt, "images": images}]]

    def put_patches(model, patches, strength, node, name):
        calls["put_patches"].append((model, patches, strength, node, name))
        state[model].patches.append((patches, strength))

    def add_lora(model, path, strength, node, name, **kw):
        calls["add_lora"].append((model, path, strength, node, name, kw))
        state[model].patches.append((name, strength))

    def apply_depth(patcher, path, name, strength, vae, depth_map, latent, node, window=None):
        calls["apply_depth"].append((patcher, path, name, strength, vae, depth_map, latent, node, window))
        state[patcher].control = ("depth", strength)

    def add_bypass(patcher, patches, row, weights=None):
        calls["add_bypass"].append((patcher, patches, row, weights))

    def add_bypass_lora(model, path, strength, node, name, **kw):
        calls["add_bypass_lora"].append((model, path, strength, node, name, kw))

    def pose_detection(images, detector, vitpose):
        calls["pose_detection"].append((images, detector, vitpose))
        return torch.full((*images.shape[:3], 3), 0.5), {}, [], ""

    def ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, **kw):
        out = {"samples": latent["samples"] + 1}
        calls["ksampler"].append((model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, kw, out))
        return out

    def decode(vae, latent):
        calls["decode"].append(latent)
        return torch.full((1, 96, 80, 3), 0.25)

    def undecoded(vae, latent):
        calls["undecoded"].append(latent)
        return torch.empty((0, 96, 80, 3))

    def degrid(image, mode, limit, skip_when_clean, want_removed):
        calls["degrid"].append((image, mode, limit, skip_when_clean, want_removed))
        return image * 2, None, []

    shift, lora, sampling = bcnodes["models.krea2.shift"], bcnodes["pipelines.lora"], bcnodes["libs.sampling"]
    for module, name, value in (
        (shift, "put_on", put_on),
        (bcnodes["models.krea2.edit"], "put_on",
         lambda patcher, kv_cache, keep=0, window=None: calls["kv_cache"].append((patcher, kv_cache, keep, window))),
        (bcnodes["libs.bypass_lora"], "add_bypass", add_bypass), (lora, "add_bypass_lora", add_bypass_lora),
        (bcnodes["models.krea2.weights"], "lora_path",
         lambda mode, node: calls["lora_path"].append((mode, node)) or f"/loras/{files[mode]}"),
        (lora, "lora_patches", lambda model, path, node, name, **kw: calls["lora_patches"].append(
            (model, path, node, name, kw)) or ({"style": "patches"}, {})),
        (lora, "put_patches", put_patches), (lora, "add_lora", add_lora),
        (bcnodes["pipelines.depth_anything"], "estimate",
         lambda rgb, model, resolution, size: calls["estimate"].append((rgb, model, resolution, size))
         or torch.full((1, *size, 3), 0.75)),
        (bcnodes["pipelines.krea2_control"], "apply_depth", apply_depth),
        (bcnodes["models.pose.loader"], "load_pose_models",
         lambda detector=True: calls["pose_models"].append(detector) or ("yolo", "vitpose")),
        (bcnodes["pipelines.pose"], "pose_detection", pose_detection),
        (bcnodes["pipelines.krea2_edit"], "encode", encode),
        (sampling, "ksampler", ksampler), (sampling, "decode", decode), (sampling, "undecoded", undecoded),
        (bcnodes["libs.degrid"], "degrid", degrid),
        (bcnodes["libs.degrid"], "report_text", lambda reports, mode: f"VAE DeGrid ({mode}): report"),
    ):
        monkeypatch.setattr(module, name, value)
    module = bcnodes["krea2_sampler"]
    module.calls = calls
    monkeypatch.setattr(module, "Window", bcnodes["libs.step_window"].Window, raising=False)
    monkeypatch.setattr(module, "state", state, raising=False)
    monkeypatch.setattr(module, "new_model", model_patcher, raising=False)
    return module


def run(sampler, control="none", style=False, cfg=1.0, control_image=None, style_image=None, degrid=True,
        negative=NEGATIVE, control_end=0.5, style_start=0.0, style_end=1.0, **hidden):
    model = sampler.new_model()
    out = sampler.Krea2Sampler().sample(model, "clip", VAE(), LATENT, 7, "turbo", 8, cfg, "euler", "simple", control,
                                        0.8, control_end, style, 0.6, style_start, style_end, degrid, POSITIVE,
                                        negative, control_image=control_image, style_image=style_image, **hidden)
    return model, out


RUN = [1.0 - i / 8 for i in range(9)]  # an 8-step run's schedule: a call at RUN[i] is step i


def switch(sampled):
    """The CondSwitch on the sampled clone (one at most), or None."""
    found = sampled.get_wrappers("calc_cond_batch", "bcnodes_krea2_refs")
    assert len(found) <= 1, found
    return found[0] if found else None


def picked(sampled, cond, step):
    """The conds CondSwitch keeps of `cond` (a conditioning list) for a call at `step`, run by core's WrapperExecutor
    as calc_cond_batch runs its wrappers."""
    seen = []
    WrapperExecutor.new_executor(lambda model, conds, *rest: seen.append(conds), [switch(sampled)]).execute(
        None, [[m for _, m in cond], None], None, torch.tensor([RUN[step]]),
        {"transformer_options": {"sample_sigmas": torch.tensor(RUN)}})
    return seen[0][0]


def images():
    return torch.rand(1, 50, 40, 3), torch.rand(1, 30, 30, 3)


def test_the_surface(sampler):
    spec = sampler.Krea2Sampler.INPUT_TYPES()
    req, opt = spec["required"], spec["optional"]
    assert list(req) == ["model", "clip", "vae", "latent", "seed", "preset", "steps", "cfg", "sampler_name",
                         "scheduler", "control", "control_strength", "control_end", "style", "style_strength",
                         "style_start", "style_end", "degrid", "positive", "negative"]
    assert [req[name][0] for name in ("model", "clip", "vae", "latent")] == ["MODEL", "CLIP", "VAE", "LATENT"]
    assert list(opt) == ["control_image", "style_image"] and {v[0] for v in opt.values()} == {"IMAGE"}
    assert req["seed"][1]["control_after_generate"] is True
    assert req["preset"][0] == ["turbo", "raw"] and req["preset"][1]["default"] == "turbo"
    assert (req["steps"][1]["default"], req["cfg"][1]["default"]) == (8, 1.0)
    assert (req["sampler_name"][1]["default"], req["scheduler"][1]["default"]) == ("euler", "simple")
    assert req["control"][0] == ["none", "depth", "pose"] and req["control"][1]["default"] == "none"
    assert (req["control_strength"][1]["default"], req["style_strength"][1]["default"]) == (1.0, 1.0)
    end = req["control_end"]
    assert end[0] == "FLOAT" and (end[1]["default"], end[1]["min"], end[1]["max"]) == (0.5, 0.05, 1.0)
    assert (req["style"][1]["default"], req["degrid"][1]["default"]) == (False, True)
    assert req["positive"][1]["multiline"] and req["negative"][1]["multiline"]
    for name, default in (("style_start", 0.0), ("style_end", 1.0)):
        spec_ = req[name]
        assert spec_[0] == "FLOAT" and (spec_[1]["default"], spec_[1]["min"], spec_[1]["max"]) == (default, 0.0, 1.0)
    cls = sampler.Krea2Sampler
    assert cls.RETURN_TYPES == ("IMAGE", "LATENT", "MODEL", "CONDITIONING", "CONDITIONING")
    assert cls.RETURN_NAMES == ("image", "latent", "model", "positive", "negative")
    assert cls.HEAVY_OUTPUTS == ("image", "positive", "negative") and cls.CATEGORY == "BCNodes/krea2"
    assert sampler.NODE_DISPLAY_NAME_MAPPINGS["BC_Krea2Sampler"] == "Krea 2 Sampler"


@pytest.mark.parametrize("cfg", [1.0, 4.5])
@pytest.mark.parametrize("style", [False, True])
@pytest.mark.parametrize("control", ["none", "depth", "pose"])
def test_every_combination(sampler, control, style, cfg):
    control_image, style_image = images()
    model, (image, latent, out_model, out_positive, out_negative) = run(
        sampler, control, style, cfg, control_image=control_image, style_image=style_image)
    calls = sampler.calls
    # one run on a clone of the input; the model output a second clone; both shifted (auto)
    ((sampled, *_, positive, negative, _, kw, _),) = calls["ksampler"]
    assert sampled.parent is model and out_model.parent is model and sampled is not out_model and kw == {}
    assert [(p, m, mu) for p, m, mu in calls["put_on"]] == [(sampled, "auto", 1.15), (out_model, "auto", 1.15)]
    # the LoRAs: the style in every step merged on both clones, read once
    expected_paths = [m for m, on in (("style", style), ("pose", control == "pose"), ("depth", control == "depth")) if on]
    assert calls["lora_path"] == [(m, "Krea 2 Sampler") for m in expected_paths]
    if style:
        assert [c[3] for c in calls["lora_patches"]] == ["krea_2/krea2_style_reference.safetensors"]
        style_lora = ("Krea 2 Sampler", "krea_2/krea2_style_reference.safetensors")
        assert [(c[0], c[2], c[3:]) for c in calls["put_patches"]] == [(out_model, 0.6, style_lora), (sampled, 0.6, style_lora)]
    else:
        assert calls["lora_patches"] == calls["put_patches"] == []
    state = sampler.state
    assert state[out_model].patches == ([({"style": "patches"}, 0.6)] if style else []) and state[out_model].control is None
    assert calls["add_bypass"] == calls["add_lora"] == []
    # a control in steps 1-4 of 8 (control_end 0.5): beside the weights in its window
    window = sampler.Window(0, 4, 8) if control != "none" else None
    if control == "pose":
        (pose_call,) = calls["pose_detection"]
        # the photo fitted to the latent's pixel size (cover, centre crop) before the detection
        assert pose_call[0].shape == (1, 96, 80, 3) and pose_call[1:] == ("yolo", "vitpose")
        # the kv_cache for the pose map (the last reference) only, in the control's steps
        assert calls["pose_models"] == [True] and calls["kv_cache"] == [(sampled, True, -1, window)]
        ((patched, _, strength, node, name, kw),) = calls["add_bypass_lora"]
        assert (patched, strength, node, name) == (sampled, 0.8, "Krea 2 Sampler", "krea_2/krea2_pose_controlnet.safetensors")
        assert [kw["schedule"](RUN[step], RUN) for step in range(8)] == [0.8] * 4 + [0.0] * 4
    else:
        assert calls["pose_detection"] == calls["pose_models"] == calls["add_bypass_lora"] == calls["kv_cache"] == []
    if control == "depth":
        ((rgb, name, resolution, size),) = calls["estimate"]
        assert rgb is control_image and (name, resolution, size) == ("v2-small", 518, (96, 80))
        ((patcher, path, lora_name, strength, _, depth_map, depth_latent, node, depth_window),) = calls["apply_depth"]
        assert patcher is sampled and strength == 0.8 and depth_map.shape == (1, 96, 80, 3) and depth_latent is LATENT
        assert (path, lora_name, node) == ("/loras/krea_2/krea2_depth_controlnet.safetensors",
                                           "krea_2/krea2_depth_controlnet.safetensors", "Krea 2 Sampler")
        assert depth_window == window and state[sampled].control == ("depth", 0.8)
    else:
        assert calls["estimate"] == calls["apply_depth"] == [] and state[sampled].control is None
    # the positive encoded once per set of references the steps use: with pose, steps 1-4 (style, pose map) and 5-8
    # (style only); a VAE only with a reference
    positive_encodes = [c for c in calls["encode"] if c[1] == POSITIVE]
    assert len(positive_encodes) == 1 + (control == "pose")
    refs = positive_encodes[0][3]
    assert len(refs) == (control == "pose") + style
    if control == "pose":
        assert refs[-1].shape == (1, 96, 80, 3) and float(refs[-1][0, 0, 0, 0]) == 0.5
    if style:
        assert refs[0] is style_image
    # the style image at 1 megapixel, the pose map a reference at its own size
    assert positive_encodes[0][4] == ((False,) if style else ()) + ((True,) if control == "pose" else ())
    for encode_call in positive_encodes:
        assert (encode_call[2] is None) == (not encode_call[3])
    if control == "pose":
        after = positive_encodes[1]
        assert after[3] == ((style_image,) if style else ()) and after[4] == ((False,) if style else ())
        # both tagged in one conditioning; CondSwitch picks the pose map's in steps 1-4, the other in 5-8
        assert [m["images"] for _, m in positive] == [refs, after[3]]
        assert [m["bcnodes_krea2_refs"] for _, m in positive] == [(style, True), (style, False)]
        assert [m["images"] for step in (0, 3) for m in picked(sampled, positive, step)] == [refs, refs]
        assert [m["images"] for step in (4, 7) for m in picked(sampled, positive, step)] == [after[3], after[3]]
        assert out_positive[0][1]["images"] is after[3] and "bcnodes_krea2_refs" not in out_positive[0][1]
    else:
        assert switch(sampled) is None and positive[0][1]["images"] is refs and out_positive is positive
    if cfg < 2:
        assert all(not c.any() for c, _ in negative) and [m["images"] for _, m in negative] == [m["images"] for _, m in positive]
        assert [c for c in calls["encode"] if c[1] == NEGATIVE] == []
        assert not out_negative[0][0].any() and out_negative[0][1]["images"] is out_positive[0][1]["images"]
    else:
        assert [c[1:] for c in calls["encode"] if c[1] == NEGATIVE] == [(NEGATIVE, None, (), ())]
        assert negative[0][1]["prompt"] == NEGATIVE and out_negative is negative
    assert torch.equal(image, torch.full((1, 96, 80, 3), 0.5))
    assert torch.equal(latent["samples"], torch.full((1, 16, 12, 10), 1.0))


def test_disabled_features_ignore_their_images(sampler):
    control_image, style_image = images()
    run(sampler, "none", False, control_image=control_image, style_image=style_image)
    calls = sampler.calls
    assert calls["lora_path"] == calls["estimate"] == calls["pose_detection"] == calls["lora_patches"] == []
    assert calls["encode"] == [("clip", POSITIVE, None, (), ())]


def test_the_sampler_gets_the_widgets(sampler):
    model, _ = run(sampler, cfg=1.0)
    ((_, seed, steps, cfg, sampler_name, scheduler, _, _, latent, _, _),) = sampler.calls["ksampler"]
    assert (seed, steps, cfg, sampler_name, scheduler, latent) == (7, 8, 1.0, "euler", "simple", LATENT)


@pytest.mark.parametrize("control_end, control_steps", [(0.05, 1), (0.0625, 1), (0.375, 3), (0.5, 4), (0.9, 7),
                                                        (0.95, 8), (1.0, 8)])
@pytest.mark.parametrize("control", ["depth", "pose"])
def test_control_end_is_the_controls_window(sampler, control, control_end, control_steps):
    control_image, _ = images()
    run(sampler, control, control_image=control_image, control_end=control_end)
    calls = sampler.calls
    ((sampled, *_, positive, _, _, kw, _),) = calls["ksampler"]
    window = None if control_steps == 8 else sampler.Window(0, control_steps, 8)
    if control == "depth":
        assert calls["apply_depth"][0][8] == window and switch(sampled) is None
    elif window is None:  # the control to the end: merged, the pose map in the one conditioning
        assert [c[2] for c in calls["add_lora"]] == [0.8] and calls["add_bypass_lora"] == []
        assert calls["kv_cache"][0][3] is None and switch(sampled) is None
        assert len(positive[0][1]["images"]) == 1
    else:
        ((*_, kw),) = calls["add_bypass_lora"]
        on = [kw["schedule"](RUN[step], RUN) for step in range(8)]
        assert on == [0.8] * control_steps + [0.0] * (8 - control_steps) and calls["add_lora"] == []
        assert calls["kv_cache"][0][3] == window
        assert [len(m["images"]) for step in range(8) for m in picked(sampled, positive, step)] == \
            [1] * control_steps + [0] * (8 - control_steps)


def test_control_end_is_not_used_without_a_control(sampler):
    run(sampler, "none", control_end=0.25)
    ((sampled, *_, kw, _),) = sampler.calls["ksampler"]
    assert kw == {} and switch(sampled) is None


def test_a_style_window(sampler, caplog):
    _, style_image = images()
    with caplog.at_level("INFO"):
        model, (_, _, out_model, out_positive, _) = run(sampler, "none", True, style_image=style_image,
                                                        style_start=0.25, style_end=0.75)
    calls = sampler.calls
    ((sampled, *_, positive, _, _, _, _),) = calls["ksampler"]
    # merged on the model output; on the sampled clone a scheduled bypass row, on in steps 3-6 of 8
    assert [(c[0], c[2]) for c in calls["put_patches"]] == [(out_model, 0.6)]
    ((patched, patches, row, weights),) = calls["add_bypass"]
    assert patched is sampled and patches == {"style": "patches"} and weights is None
    assert (row.node, row.name, row.strength) == ("Krea 2 Sampler", "krea_2/krea2_style_reference.safetensors", 0.6)
    assert [row.schedule(RUN[step], RUN) for step in range(8)] == [0.0, 0.0, 0.6, 0.6, 0.6, 0.6, 0.0, 0.0]
    # two encodes in step order: the plain prompt, then with the style image; the call's own picked by its step
    assert [c[3] for c in calls["encode"] if c[1] == POSITIVE] == [(), (style_image,)]
    assert [len(m["images"]) for step in range(8) for m in picked(sampled, positive, step)] == [0, 0, 1, 1, 1, 1, 0, 0]
    assert out_positive[0][1]["images"] == (style_image,)
    (line,) = [r.getMessage() for r in caplog.records if "preset" in r.getMessage()]
    assert "; style for steps 3-6 of 8; references: none | Picture 1 style image;" in line


def test_pose_and_style_windows_give_three_conditionings(sampler):
    control_image, style_image = images()
    run(sampler, "pose", True, control_image=control_image, style_image=style_image, control_end=0.5, style_start=0.25)
    calls = sampler.calls
    ((sampled, *_, positive, _, _, _, _),) = calls["ksampler"]
    tags = [m["bcnodes_krea2_refs"] for _, m in positive]
    assert tags == [(False, True), (True, True), (True, False)]
    assert [m["bcnodes_krea2_refs"] for step in range(8) for m in picked(sampled, positive, step)] == \
        [tags[0]] * 2 + [tags[1]] * 2 + [tags[2]] * 4
    assert [len(c[3]) for c in calls["encode"] if c[1] == POSITIVE] == [1, 2, 1]


def test_a_style_window_with_no_step_stops_before_any_work(sampler):
    _, style_image = images()
    with pytest.raises(ValueError, match="Krea 2 Sampler: style_start 0.5 and style_end 0.55 leave no step of 8 to the "
                                         "style"):
        run(sampler, "none", True, style_image=style_image, style_start=0.5, style_end=0.55)
    assert all(not seen for seen in sampler.calls.values())


def test_degrid_on_and_off(sampler):
    _, out = run(sampler, degrid=True)
    assert [c[1:] for c in sampler.calls["degrid"]] == [("auto", 0.02, True, False)]
    assert torch.equal(out[0], torch.full((1, 96, 80, 3), 0.5))
    sampler.calls["degrid"].clear()
    _, out = run(sampler, degrid=False)
    assert sampler.calls["degrid"] == [] and torch.equal(out[0], torch.full((1, 96, 80, 3), 0.25))


@pytest.mark.parametrize("negative, logged", [(NEGATIVE, True), ("  ", False)])
def test_below_cfg_2_a_negative_prompt_is_named_once(sampler, caplog, negative, logged):
    with caplog.at_level("INFO"):
        run(sampler, cfg=1.9, negative=negative)
    lines = [r.getMessage() for r in caplog.records if "negative prompt is not used" in r.getMessage()]
    assert len(lines) == logged
    if logged:
        assert lines[0] == ("[BCNodes] Krea 2 Sampler: cfg 1.9 is below 2: the negative is the positive zeroed out, "
                            "the negative prompt is not used")


def test_at_cfg_2_the_negative_prompt_is_encoded(sampler):
    run(sampler, cfg=2.0)
    assert [c[1] for c in sampler.calls["encode"]] == [POSITIVE, NEGATIVE]


def test_the_console_line(sampler, caplog):
    control_image, style_image = images()
    with caplog.at_level("INFO"):
        run(sampler, "pose", True, 4.5, control_image=control_image, style_image=style_image)
    (line,) = [r.getMessage() for r in caplog.records if "preset" in r.getMessage()]
    assert line.startswith("[BCNodes] Krea 2 Sampler: preset turbo, steps 8, cfg 4.5; shift auto -> raw, mu ")
    assert ("; style at 0.6 (LoRA /loras/krea_2/krea2_style_reference.safetensors), pose at 0.8 (LoRA "
            "/loras/krea_2/krea2_pose_controlnet.safetensors, kv_cache); control for steps 1-4 of 8; references: "
            "Picture 1 style image, Picture 2 pose map | Picture 1 style image; degrid on") in line
    caplog.clear()
    with caplog.at_level("INFO"):
        run(sampler, cfg=1.0)
    (line,) = [r.getMessage() for r in caplog.records if "preset" in r.getMessage()]
    assert "shift auto -> turbo, mu 1.1500; no control, no style; references: none; degrid on" in line


@pytest.mark.parametrize("control, style, missing, message", [
    ("depth", False, "control_image", "control depth needs control_image: connect a photo to take the depth from"),
    ("pose", False, "control_image", "control pose needs control_image: connect a photo of the person"),
    ("none", True, "style_image", "style needs style_image: connect the style reference image, or turn style off"),
])
def test_an_enabled_feature_without_its_image_stops_before_any_work(sampler, control, style, missing, message):
    control_image, style_image = images()
    given = {"control_image": control_image, "style_image": style_image}
    given[missing] = None
    with pytest.raises(ValueError, match=f"Krea 2 Sampler: {message}"):
        run(sampler, control, style, **given)
    assert all(not seen for seen in sampler.calls.values())


@pytest.mark.parametrize("control, style, name", [("depth", False, "control_image"), ("pose", False, "control_image"),
                                                  ("none", True, "style_image")])
def test_a_batch_of_images_stops(sampler, control, style, name):
    given = {"control_image": torch.rand(1, 8, 8, 3), "style_image": torch.rand(1, 8, 8, 3)}
    given[name] = torch.rand(2, 8, 8, 3)
    with pytest.raises(ValueError, match=f"Krea 2 Sampler: {name} holds 2 images; one image expected"):
        run(sampler, control, style, **given)
    assert all(not seen for seen in sampler.calls.values())
