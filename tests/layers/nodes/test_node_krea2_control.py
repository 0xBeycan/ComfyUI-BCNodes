"""The Krea 2 control nodes (nodes/krea2_control.py): inputs and defaults (the depth control's: grayscale,
per_image_minmax, not inverted). The loader: the block LoRA at `strength` (none at 0), the trained first's image
half and bias as core "set" patches at 1, the Project wrapper on a clone, the input model unchanged; a model that
already has a control LoRA stops. The apply: the control latent normalised by the model's process_latent_in as a 5-D
latent (a 4-D one as one frame), stored as frames with the strength in the clone's transformer_options; a model
without the loader's wrapper stops.

Krea 2 Control: depth runs the three nodes' work on one clone of the input (the depth file through the loader's
read, the image encode at the depth defaults, the control at 1) with a plain prompt encode; pose adds the pose file
as a model LoRA on one clone and encodes the prompt with the pose map as Picture 1 and the VAE; none returns the
input model and a plain encode, control_image ignored. pose also puts the Ostris edit kv_cache on that clone and
fits the pose map to the latent's pixel size (cover, centre crop), its reference latent kept at that size. depth or pose without control_image stops before any work, and
no mode touches another mode's file, LoRA or encode (spies that fail when called).

The patcher is a stand-in with ModelPatcher's clone semantics for wrappers, patches and model_options; comfy.utils,
folder_paths, comfy.patcher_extension, models/krea2/control.read and libs/lora_merge.merge (core's add_patches,
recording the names) are stubs. The loader with no MODEL stops.
"""

import sys
import types

import pytest
import torch

KEY = "bcnodes_krea2_control"
DIFFUSION = "diffusion_model"


class Patcher:
    def __init__(self, model=None):
        self.model = model or types.SimpleNamespace(process_latent_in=lambda x: x * 2 + 1)
        self.parent = None
        self.patches = []
        self.wrappers = {}
        self.model_options = {"transformer_options": {}}

    def clone(self):
        n = Patcher(self.model)
        n.parent = self
        n.patches = list(self.patches)
        n.wrappers = {k: {k1: list(w) for k1, w in v.items()} for k, v in self.wrappers.items()}
        n.model_options = {"transformer_options": dict(self.model_options["transformer_options"])}
        return n

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        self.patches.append((patches, strength_patch))

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)

    def get_wrappers(self, wrapper_type, key):
        return self.wrappers.get(wrapper_type, {}).get(key, [])


@pytest.fixture
def mod(bcnodes, monkeypatch):
    extension = types.ModuleType("comfy.patcher_extension")
    extension.WrappersMP = types.SimpleNamespace(DIFFUSION_MODEL=DIFFUSION)
    monkeypatch.setitem(sys.modules, "comfy.patcher_extension", extension)
    monkeypatch.setattr(sys.modules["comfy.utils"], "load_torch_file", lambda path, safe_load=False: {"path": path},
                        raising=False)
    monkeypatch.setattr(sys.modules["folder_paths"], "get_full_path_or_raise",
                        lambda folder, name: f"/{folder}/{name}", raising=False)
    control = bcnodes["models.krea2.control"]
    read = []

    def fake_read(sd, model, name, node):
        read.append((sd, model, name, node))
        return control.ControlLoRA({"block": "patch"}, "w_img", "bias", torch.ones(2, 2))

    monkeypatch.setattr(control, "read", fake_read)
    merged = []

    def merge(patcher, patches, strength, node, name):
        # libs/lora_merge.merge as the stand-in patcher sees it: core's add_patches (its precision and parameter work
        # is tests/test_runtime.py's lora_merge)
        merged.append((node, name))
        patcher.add_patches(patches, strength)
        return list(patches)

    monkeypatch.setattr(bcnodes["libs.lora_merge"], "merge", merge)
    module = bcnodes["krea2_control"]
    module.read_calls, module.merged = read, merged
    return module


def test_inputs(mod, monkeypatch):
    monkeypatch.setattr(sys.modules["folder_paths"], "get_filename_list", lambda folder: ["a.safetensors"], raising=False)
    loader = mod.Krea2ControlLoRALoader.INPUT_TYPES()["required"]
    assert list(loader) == ["model", "lora_name", "strength"] and loader["lora_name"][0] == ["a.safetensors"]
    assert loader["strength"][1]["default"] == 1.0
    enc = mod.Krea2ControlImageEncode.INPUT_TYPES()["required"]
    assert list(enc) == ["vae", "image", "latent", "channel_mode", "normalize", "invert"]
    assert [enc[k][1]["default"] for k in ("channel_mode", "normalize", "invert")] == ["grayscale", "per_image_minmax", False]
    assert enc["channel_mode"][0] == ["grayscale", "rgb"] and enc["normalize"][0] == ["per_image_minmax", "none"]
    apply = mod.Krea2ControlApply.INPUT_TYPES()["required"]
    assert list(apply) == ["model", "control_latent", "strength"] and apply["strength"][1]["default"] == 1.0
    for cls, ret in ((mod.Krea2ControlLoRALoader, ("MODEL",)), (mod.Krea2ControlImageEncode, ("LATENT",)),
                     (mod.Krea2ControlApply, ("MODEL",))):
        assert (cls.RETURN_TYPES, cls.CATEGORY) == (ret, "BCNodes/krea2")


@pytest.mark.parametrize("strength, blocks", [(0.7, [({"block": "patch"}, 0.7)]), (0.0, [])])
def test_loader(mod, strength, blocks):
    model = Patcher()
    (out,) = mod.Krea2ControlLoRALoader().load(model, "ctrl.safetensors", strength)
    assert mod.read_calls == [({"path": "/loras/ctrl.safetensors"}, model.model, "ctrl.safetensors",
                                "Krea 2 Control LoRA Loader")]
    assert out.patches == blocks + [({"diffusion_model.first.weight": ("set", ("w_img",)),
                                      "diffusion_model.first.bias": ("set", ("bias",))}, 1.0)]
    # every patch through the pack's merge (libs/lora_merge), named by the loader and the LoRA
    assert mod.merged == [("Krea 2 Control LoRA Loader", "ctrl.safetensors")] * (len(blocks) + 1)
    (project,) = out.wrappers[DIFFUSION][KEY]
    assert project.name == "ctrl.safetensors" and torch.equal(project.control_weight, torch.ones(2, 2))
    assert model.patches == [] and model.wrappers == {}


def test_loader_refuses_a_second_control_lora(mod):
    (out,) = mod.Krea2ControlLoRALoader().load(Patcher(), "first.safetensors", 1.0)
    with pytest.raises(ValueError, match="already has the control LoRA first.safetensors; one control LoRA per model"):
        mod.Krea2ControlLoRALoader().load(out, "second.safetensors", 1.0)


@pytest.mark.parametrize("samples, frames", [(torch.ones(2, 16, 1, 3, 4), 2), (torch.ones(3, 16, 3, 4), 3)])
def test_apply(mod, samples, frames):
    (loaded,) = mod.Krea2ControlLoRALoader().load(Patcher(), "ctrl.safetensors", 1.0)
    seen = []
    loaded.model.process_latent_in = lambda x: seen.append(x.shape) or x * 2 + 1
    (out,) = mod.Krea2ControlApply().apply(loaded, {"samples": samples.half()}, 0.8)
    control = out.model_options["transformer_options"][KEY]
    assert seen == [(frames, 16, 1, 3, 4)] and control.strength == 0.8
    assert control.latent.shape == (frames, 16, 3, 4) and control.latent.dtype == torch.float32 and (control.latent == 3).all()
    assert KEY not in loaded.model_options["transformer_options"]


def test_apply_needs_the_loader_and_a_model(mod):
    with pytest.raises(ValueError, match="the model has no Krea 2 control LoRA"):
        mod.Krea2ControlApply().apply(Patcher(), {"samples": torch.ones(1, 16, 3, 4)}, 1.0)
    with pytest.raises(ValueError, match=r"^Krea 2 Control Apply: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
        mod.Krea2ControlApply().apply(None, {"samples": torch.ones(1, 16, 3, 4)}, 1.0)


def test_loader_needs_a_model(mod):
    """As every LoRA loader of the pack: no MODEL on its input is an error, not a None output the next node fails on."""
    with pytest.raises(ValueError, match=r"^Krea 2 Control LoRA Loader: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
        mod.Krea2ControlLoRALoader().load(None, "c", 1.0)
    assert mod.read_calls == []


PROMPT = "a dancer"
DEPTH_NAME = "krea_2/krea2_depth_controlnet.safetensors"


@pytest.fixture
def auto(mod, bcnodes, monkeypatch):
    """Krea 2 Control with its file lookup, the prompt encode, the control image encode and the model LoRA recorded:
    calls[name] lists each call's arguments."""
    calls = {"lora_path": [], "prompt": [], "control": [], "add_lora": [], "kv_cache": []}
    weights, edit = bcnodes["models.krea2.weights"], bcnodes["pipelines.krea2_edit"]
    monkeypatch.setattr(weights, "lora_path", lambda m: calls["lora_path"].append(m) or f"/loras/krea_2/krea2_{m}.st")
    monkeypatch.setattr(edit, "encode", lambda *a, **kw: calls["prompt"].append(a + ((kw,) if kw else ()))
                        or "conditioning")
    monkeypatch.setattr(bcnodes["models.krea2.edit"], "put_on",
                        lambda patcher, kv_cache, keep=0: calls["kv_cache"].append((patcher, kv_cache, keep)))
    monkeypatch.setattr(bcnodes["pipelines.krea2_control"], "encode",
                        lambda *a: calls["control"].append(a) or {"samples": torch.ones(1, 16, 3, 4)})
    monkeypatch.setattr(bcnodes["pipelines.lora"], "add_lora",
                        lambda *a, **kw: calls["add_lora"].append((a, kw)))
    mod.calls = calls
    return mod


def test_auto_inputs(auto):
    spec = auto.Krea2Control.INPUT_TYPES()
    req, opt = spec["required"], spec["optional"]
    assert list(req) == ["model", "clip", "vae", "latent", "prompt", "control_type", "strength"]
    assert list(opt) == ["control_image"] and opt["control_image"][0] == "IMAGE"
    assert req["control_type"][0] == ["depth", "pose", "none"] and req["control_type"][1]["default"] == "depth"
    assert req["strength"][1]["default"] == 1.0 and req["prompt"][1]["multiline"]
    for name, mode_words in (("vae", ("depth", "pose", "none")), ("latent", ("depth", "pose", "none")),
                             ("strength", ("depth", "pose", "none")), ("control_image", ("depth", "pose", "none")),
                             ("model", ("depth", "pose", "none"))):
        tooltip = {**req, **opt}[name][1]["tooltip"]
        assert all(word in tooltip for word in mode_words), name
    cls = auto.Krea2Control
    assert (cls.RETURN_TYPES, cls.RETURN_NAMES, cls.CATEGORY) == (("MODEL", "CONDITIONING"), ("model", "positive"),
                                                                 "BCNodes/krea2")
    assert auto.NODE_DISPLAY_NAME_MAPPINGS["BC_Krea2Control"] == "Krea 2 Control"


def test_auto_depth(auto):
    model, image, latent = Patcher(), torch.rand(1, 8, 8, 3), {"samples": torch.zeros(1, 16, 3, 4)}
    out, positive = auto.Krea2Control().apply(model, "clip", "vae", latent, PROMPT, "depth", 0.7, control_image=image)
    calls = auto.calls
    assert calls["lora_path"] == ["depth"] and calls["add_lora"] == []
    assert auto.read_calls == [({"path": "/loras/krea_2/krea2_depth.st"}, model.model, DEPTH_NAME, "Krea 2 Control")]
    assert calls["control"] == [("vae", image, latent, "grayscale", "per_image_minmax", False)]
    assert positive == "conditioning" and calls["prompt"] == [("clip", PROMPT, None, ())]
    assert out.parent is model
    assert out.patches == [({"block": "patch"}, 0.7), ({"diffusion_model.first.weight": ("set", ("w_img",)),
                                                         "diffusion_model.first.bias": ("set", ("bias",))}, 1.0)]
    (project,) = out.wrappers[DIFFUSION][KEY]
    assert project.name == DEPTH_NAME
    control = out.model_options["transformer_options"][KEY]
    assert control.strength == 1.0 and (control.latent == 3).all() and control.latent.shape == (1, 16, 3, 4)
    assert model.patches == [] and model.wrappers == {} and model.model_options == {"transformer_options": {}}


class VAE:
    def spacial_compression_encode(self):
        return 8


def test_auto_pose(auto):
    model, image, vae = Patcher(), torch.rand(1, 30, 20, 3), VAE()
    out, positive = auto.Krea2Control().apply(model, "clip", vae, {"samples": torch.zeros(1, 16, 6, 5)}, PROMPT,
                                              "pose", 0.8, control_image=image)
    calls = auto.calls
    assert calls["lora_path"] == ["pose"] and auto.read_calls == [] and calls["control"] == []
    assert out.parent is model and out.patches == [] and out.wrappers == {} and calls["kv_cache"] == [(out, True, 0)]
    assert calls["add_lora"] == [((out, "/loras/krea_2/krea2_pose.st", 0.8, "Krea 2 Control",
                                   "krea_2/krea2_pose_controlnet.safetensors"),
                                  {"log_clean": True, "with_metadata": False})]
    ((clip, prompt, given_vae, (pose_map,), kw),) = calls["prompt"]
    assert positive == "conditioning" and (clip, prompt, given_vae, kw) == ("clip", PROMPT, vae, {"keep_size": (True,)})
    # the map fitted to the latent's 48 x 40 pixels: scaled to cover (60 x 40), then the centre rows
    assert pose_map.shape == (1, 48, 40, 3)


@pytest.mark.parametrize("image", [None, torch.rand(1, 8, 8, 3)])
def test_auto_none(auto, image):
    model = Patcher()
    out, positive = auto.Krea2Control().apply(model, "clip", "vae", {"samples": None}, PROMPT, "none", 0.5,
                                              control_image=image)
    calls = auto.calls
    assert out is model and positive == "conditioning" and calls["prompt"] == [("clip", PROMPT, None, ())]
    assert calls["lora_path"] == calls["control"] == calls["add_lora"] == auto.read_calls == []


@pytest.mark.parametrize("mode, what", [("depth", "a depth map"), ("pose", "a pose map")])
def test_auto_needs_the_control_image(auto, mode, what):
    with pytest.raises(ValueError, match=f"Krea 2 Control: control_type {mode} needs control_image: connect {what}"):
        auto.Krea2Control().apply(Patcher(), "clip", "vae", {"samples": None}, PROMPT, mode, 1.0)
    calls = auto.calls
    assert calls["lora_path"] == calls["prompt"] == calls["control"] == calls["add_lora"] == auto.read_calls == []


def test_auto_pose_refuses_a_batch_before_any_work(auto):
    """The pose map is the edit encode's one reference image: a batch of control images stops the node, naming the
    input, before a LoRA is looked up or loaded."""
    with pytest.raises(ValueError, match=r"^Krea 2 Control: control_type pose takes one control_image, and it holds 2 "
                                         r"images"):
        auto.Krea2Control().apply(Patcher(), "clip", VAE(), {"samples": torch.zeros(1, 16, 6, 5)}, PROMPT, "pose", 0.8,
                                  control_image=torch.rand(2, 30, 20, 3))
    calls = auto.calls
    assert calls["lora_path"] == calls["prompt"] == calls["add_lora"] == calls["kv_cache"] == []


def test_auto_refuses_a_model_with_a_control_lora(auto):
    (loaded,) = auto.Krea2ControlLoRALoader().load(Patcher(), "first.safetensors", 1.0)
    with pytest.raises(ValueError, match="Krea 2 Control: the model already has the control LoRA first.safetensors"):
        auto.Krea2Control().apply(loaded, "clip", "vae", {"samples": torch.zeros(1, 16, 3, 4)}, PROMPT, "depth", 1.0,
                                  control_image=torch.rand(1, 8, 8, 3))
