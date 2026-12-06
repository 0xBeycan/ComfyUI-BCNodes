"""models/krea2/control.py, Krea 2 control LoRAs with an expanded input projection, with core replaced by stand-ins
(core's own model runs it in tests/test_runtime.py, against the mechanism built by hand):

  - read: each block's A / B become core's lora_down / lora_up of the model's weight (no alpha: the strength is the
    official scale), first's image half (:64), bias and control half (64:) split off as copies; checked against the
    live weights' shapes; a file without first, a first of another width, an unknown key, a block the model has not,
    a missing half or another rank's shape stop with an error naming the file;
  - control_tokens: the control latent repeated to the call's frames (5-D x: B x T), patchified by the model's own
    process_img in the call's dtype; another size or a batch it does not divide stops;
  - Project: a call without a control latent stops; otherwise the call's options get a post_input patch first in the
    list, adding strength x control half . control tokens to the noisy tokens only (reference tokens after them
    untouched); the caller's options never changed;
  - attach in a step window: first's differences are taken from the model's own weights, core's backup of them when
    a loaded clone patched them in place (the clones share it), not the live weights another clone left.
"""

import collections
import sys
import types

import pytest
import torch


class Lin:
    def __init__(self, out, inp):
        self.weight = torch.zeros(out, inp)


def model(blocks=2, features=8, image=4, kv=4, mlp=12):
    dit = types.SimpleNamespace(first=Lin(features, image), blocks=[])
    for _ in range(blocks):
        attn = types.SimpleNamespace(wq=Lin(features, features), wk=Lin(kv, features), wv=Lin(kv, features),
                                     wo=Lin(features, features), gate=Lin(features, features))
        mlp_ = types.SimpleNamespace(up=Lin(mlp, features), gate=Lin(mlp, features), down=Lin(features, mlp))
        dit.blocks.append(types.SimpleNamespace(attn=attn, mlp=mlp_))
    return types.SimpleNamespace(diffusion_model=dit)


def get_attr(obj, attr):
    """core's comfy.utils.get_attr; a list stands in for a ModuleList (a missing index: AttributeError)."""
    for name in attr.split("."):
        if isinstance(obj, list):
            if int(name) >= len(obj):
                raise AttributeError(name)
            obj = obj[int(name)]
        else:
            obj = getattr(obj, name)
    return obj


def load_lora(lora, to_load):
    """core's comfy.lora.load_lora for the regular form: {model key: (up, down)}; every key must be used."""
    used = {k for x in to_load for k in (f"{x}.lora_up.weight", f"{x}.lora_down.weight")}
    assert used == set(lora)
    return {to_load[x]: (lora[f"{x}.lora_up.weight"], lora[f"{x}.lora_down.weight"]) for x in to_load}


SHAPES = {"attn.wq": (8, 8), "attn.wk": (4, 8), "attn.wv": (4, 8), "attn.wo": (8, 8), "attn.gate": (8, 8),
          "mlp.up": (12, 8), "mlp.gate": (12, 8), "mlp.down": (8, 12)}


def checkpoint(blocks=2, rank=2, features=8, image=4):
    sd = {"first.weight": torch.arange(features * 2 * image, dtype=torch.float32).reshape(features, 2 * image),
          "first.bias": torch.arange(features, dtype=torch.float32)}
    for n in range(blocks):
        for target, (out, inp) in SHAPES.items():
            sd[f"blocks.{n}.{target}.A"] = torch.randn(rank, inp)
            sd[f"blocks.{n}.{target}.B"] = torch.randn(out, rank)
    return sd


@pytest.fixture
def control(bcnodes, monkeypatch):
    lora = types.ModuleType("comfy.lora")
    lora.load_lora = load_lora
    monkeypatch.setitem(sys.modules, "comfy.lora", lora)
    monkeypatch.setattr(sys.modules["comfy"], "lora", lora, raising=False)
    monkeypatch.setattr(sys.modules["comfy.utils"], "get_attr", get_attr, raising=False)
    monkeypatch.setattr(sys.modules["comfy.utils"], "repeat_to_batch_size",
                        lambda t, n: t.repeat(n // t.shape[0], *[1] * (t.ndim - 1)), raising=False)
    return bcnodes["models.krea2.control"]


def test_read_maps_the_checkpoint(control):
    sd = checkpoint()
    lora = control.read(sd, model(), "ctrl.safetensors", "Krea 2 Control LoRA Loader")
    assert len(lora.blocks) == 16
    up, down = lora.blocks["diffusion_model.blocks.1.mlp.down.weight"]
    assert up is sd["blocks.1.mlp.down.B"] and down is sd["blocks.1.mlp.down.A"]
    assert torch.equal(lora.first_weight, sd["first.weight"][:, :4]) and lora.first_weight.is_contiguous()
    assert torch.equal(lora.control_weight, sd["first.weight"][:, 4:]) and lora.control_weight.is_contiguous()
    assert torch.equal(lora.first_bias, sd["first.bias"])
    assert lora.first_weight.data_ptr() != sd["first.weight"].data_ptr()


def test_a_lora_on_fewer_blocks_is_read(control):
    assert len(control.read(checkpoint(blocks=1), model(blocks=2), "c", "Krea 2 Control LoRA Loader").blocks) == 8


@pytest.mark.parametrize("edit, message", [
    (lambda sd: sd.pop("first.weight"), "has no first.weight / first.bias"),
    (lambda sd: sd.update({"first.weight": torch.zeros(8, 4)}), "this model's first is 8 x 4"),
    (lambda sd: sd.update({"first.bias": torch.zeros(9)}), "this model's first is 8 x 4"),
    (lambda sd: sd.update({"blocks.0.attn.wq.alpha": torch.tensor(2.0)}), "has keys a Krea 2 control LoRA does not: blocks.0.attn.wq.alpha"),
    (lambda sd: sd.update({"blocks.0.norm.A": torch.zeros(2, 8)}), "does not: blocks.0.norm.A"),
    (lambda sd: sd.update({"blocks.5.attn.wq.A": torch.zeros(2, 8), "blocks.5.attn.wq.B": torch.zeros(8, 2)}),
     "does not fit this model at blocks.5.attn.wq.A, blocks.5.attn.wq.B"),
    (lambda sd: sd.pop("blocks.1.mlp.up.B"), "does not fit this model at blocks.1.mlp.up.A"),
    (lambda sd: sd.update({"blocks.0.attn.wk.B": torch.zeros(8, 2)}), "does not fit this model at blocks.0.attn.wk"),
    (lambda sd: sd.update({"blocks.0.attn.wk.A": torch.zeros(3, 8)}), "does not fit this model at blocks.0.attn.wk"),
])
def test_read_refuses(control, edit, message):
    sd = checkpoint()
    edit(sd)
    with pytest.raises(ValueError, match="Krea 2 Control LoRA Loader: ctrl.safetensors .*" + message.replace(".", r"\.")):
        control.read(sd, model(), "ctrl.safetensors", "Krea 2 Control LoRA Loader")


def test_read_refuses_a_model_without_first(control):
    with pytest.raises(ValueError, match="it has no first projection"):
        control.read(checkpoint(), types.SimpleNamespace(diffusion_model=types.SimpleNamespace()), "ctrl.safetensors",
                     "Krea 2 Control LoRA Loader")


class Dit:
    """process_img as core's: pad to 2 x 2, (B, (h w), (c 2 2)); records what it got."""

    def __init__(self):
        self.got = []

    def process_img(self, x, index=0):
        self.got.append(x)
        x = torch.nn.functional.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2))
        b, c, h, w = x.shape
        tokens = x.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)
        return tokens, None, h // 2, w // 2


def test_control_tokens(control):
    dit = Dit()
    latent = torch.arange(2 * 3 * 4 * 6, dtype=torch.float32).reshape(2, 3, 4, 6)
    tokens = control.control_tokens(dit, torch.zeros(2, 3, 2, 4, 6, dtype=torch.bfloat16), latent)
    assert dit.got[0].dtype == torch.bfloat16 and dit.got[0].shape == (4, 3, 4, 6)
    assert torch.equal(dit.got[0][2:], latent.bfloat16()) and tokens.shape == (4, 6, 12)
    with pytest.raises(ValueError, match="the control latent is 6x4, the model is sampling a 8x4 latent"):
        control.control_tokens(dit, torch.zeros(1, 3, 4, 8), latent)
    with pytest.raises(ValueError, match="2 control images for 3 latents"):
        control.control_tokens(dit, torch.zeros(3, 3, 4, 6), latent)


class Executor:
    def __init__(self, img):
        self.class_obj = Dit()
        self.img = img
        self.calls = []

    def __call__(self, x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs):
        self.calls.append((ref_latents, transformer_options, kwargs))
        args = {"img": self.img, "txt": "txt", "img_ids": None, "txt_ids": None, "transformer_options": transformer_options}
        for patch in transformer_options["patches"].get("post_input", []):
            args = patch(args)
        return args["img"]


def test_project_adds_the_control_half_to_the_noisy_tokens(control):
    weight = torch.randn(5, 12)  # features 5, control half of 12 = 3 channels x 2 x 2
    latent = torch.randn(1, 3, 4, 6)
    noisy = torch.randn(2, 6, 5)
    img = torch.cat([noisy, torch.full((2, 3, 5), 7.0)], 1)  # 6 noisy tokens, then 3 reference tokens
    ex = Executor(img.clone())
    other = object()
    options = {"patches": {"post_input": [lambda a: a], "attn1_patch": [other]}, CONTROL_KEY: control.ControlLatent(latent, 0.5)}
    before = {k: (dict(v) if isinstance(v, dict) else v) for k, v in options.items()}
    out = control.Project(weight, "ctrl")(ex, torch.zeros(2, 3, 4, 6), "t", "ctx", None, ["ref"], options, extra=1)
    ref_latents, opts, kwargs = ex.calls[0]
    assert ref_latents == ["ref"] and kwargs == {"extra": 1}
    assert len(opts["patches"]["post_input"]) == 2 and opts["patches"]["attn1_patch"] == [other]
    tokens = Dit().process_img(latent.repeat(2, 1, 1, 1))[0]
    assert torch.allclose(out[:, :6], noisy + 0.5 * tokens @ weight.t(), atol=1e-5)
    assert (out[:, 6:] == 7).all()
    assert options["patches"] == before["patches"] and len(options["patches"]["post_input"]) == 1


CONTROL_KEY = "bcnodes_krea2_control"


def test_project_without_a_control_latent_stops(control):
    with pytest.raises(ValueError, match="Krea 2 Control LoRA ctrl: no control latent. Add Krea 2 Control Apply"):
        control.Project(torch.zeros(5, 12), "ctrl")(Executor(None), torch.zeros(1, 3, 4, 6), "t", "ctx", None, None, {})


class ClonePatcher:
    """A clone core's ModelPatcher made: the shared BaseModel and the shared backup (key -> (weight, inplace_update)),
    add_wrapper_with_key, get_wrappers."""

    def __init__(self, model, backup):
        self.model, self.backup, self.wrappers = model, backup, []

    def get_wrappers(self, kind, key):
        return []

    def add_wrapper_with_key(self, kind, key, wrapper):
        self.wrappers.append(wrapper)


def test_attach_in_a_window_takes_firsts_differences_from_the_models_own_weights(control, bcnodes, monkeypatch):
    """Without dynamic VRAM core patches a loaded clone's weights in place and keeps the originals in the backup the
    clones share: another clone's "set" first (the trained image half, an earlier run without a window) is what a new
    clone sees live. The window's differences are trained - the model's own, from the backup, whatever was loaded."""
    sd = checkpoint()
    trained_w, trained_b = sd["first.weight"][:, :4], sd["first.bias"]
    base = model()
    base.diffusion_model.first.bias = torch.full((8,), -1.0)
    own_w, own_b = base.diffusion_model.first.weight.clone(), base.diffusion_model.first.bias.clone()
    entry = collections.namedtuple("Dimension", ["weight", "inplace_update"])
    backup = {"diffusion_model.first.weight": entry(own_w, True), "diffusion_model.first.bias": entry(own_b, True)}
    base.diffusion_model.first.weight = trained_w.clone()  # an earlier clone's "set" patch, applied in place
    base.diffusion_model.first.bias = trained_b.clone()
    rows = []
    monkeypatch.setattr(sys.modules["comfy.utils"], "load_torch_file", lambda path, safe_load=False: sd, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.patcher_extension",
                        types.SimpleNamespace(WrappersMP=types.SimpleNamespace(DIFFUSION_MODEL="diffusion_model")))
    monkeypatch.setattr(bcnodes["libs.bypass_lora"], "add_bypass", lambda patcher, patches, row, weights: rows.append(patches))
    window = types.SimpleNamespace(strength=lambda s: (lambda sigma, run: s))
    control.attach(ClonePatcher(base, backup), "/loras/ctrl.safetensors", "ctrl", 1.0, "Krea 2 Sampler", window)
    (patches,) = rows
    assert torch.equal(patches["diffusion_model.first.weight"][1][0], trained_w - own_w)
    assert torch.equal(patches["diffusion_model.first.bias"][1][0], trained_b - own_b)
    # no backup entry (nothing patched in place, or core's low-VRAM patches): the live weight is the model's own
    rows.clear()
    fresh = model()
    fresh.diffusion_model.first.bias = torch.zeros(8)
    control.attach(ClonePatcher(fresh, {}), "/loras/ctrl.safetensors", "ctrl", 1.0, "Krea 2 Sampler", window)
    assert torch.equal(rows[0]["diffusion_model.first.weight"][1][0], trained_w)
