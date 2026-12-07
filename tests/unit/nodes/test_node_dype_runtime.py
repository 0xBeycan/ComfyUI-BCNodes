"""DyPE Patcher (nodes/dype.py) and Dual Sampler (nodes/dual_sampler.py) through ComfyUI's validate_prompt +
PromptExecutor, in this process (the comfy_runtime fixture), on tiny Z-Image and Qwen-Image models (core's configs and
architectures, seeded random weights, on the CPU) given to the prompts by test-only nodes with a caption conditioning and
a stand-in VAE (a fixed decode / encode at 8 px per cell; Qwen-Image's latent with its frame axis):
  - each model DyPE takes: DyPE Patcher enable at the model's base_resolution leaves the output bit-identical, on a 2048
    px latent changes it and leaves nothing on the model; Dual Sampler bit-identical to the core chain KSampler ->
    Upscale Latent By -> KSampler(DyPE Patcher at the second pass's first sigma) -> VAE Decode x2 at blend_factor 0, 1
    and 0.5, model_2 optional, DyPE on in the second pass, dype auto off when scale_by is not over dype_auto_scale;
  - a model DyPE does not take (core's Lumina 2 config on the tiny NextDiT): any mode but disable stops naming the models
    DyPE takes, Dual Sampler before its first pass; disable runs as the model is; a DyPE Config for another model stops
    naming both;
  - the ControlNets with DyPE on, each told by the rotary embedder that computes during it;
  - Dual Sampler's start sigma under Qwen Image Shift (dynamic, fixed, shift_terminal) is the second pass's first model
    call's; start_mode sigma bit-identical to the core chain on the cut schedule; start_mode auto within [0.15, 0.75]."""

import gc
import math

import pytest

from _prompt import N

QWEN_UNET = {"image_model": "qwen_image", "in_channels": 64, "out_channels": 16, "num_layers": 1, "attention_head_dim": 128,
             "num_attention_heads": 1, "joint_attention_dim": 32}


def tiny_zimage(kind="ZImage"):
    """A tiny Z-Image on the CPU: core's ZImage config (or another of core's configs of the same model: `kind`) and
    Lumina 2 NextDiT with Z-Image's RoPE (axes 32 / 48 / 48 of one 128-wide head, theta 256, axes_lens 1536 / 512 /
    512) and modulation, dim 256, one layer of each kind, seeded random weights; a ModelPatcher."""
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models
    import torch

    config = getattr(comfy.supported_models, kind)({
        "image_model": "lumina2", "patch_size": 2, "in_channels": 16, "dim": 256, "n_layers": 1, "n_refiner_layers": 1,
        "n_heads": 2, "n_kv_heads": 2, "multiple_of": 32, "ffn_dim_multiplier": 8.0 / 3.0, "norm_eps": 1e-5, "qk_norm": True,
        "cap_feat_dim": 32, "axes_dims": [32, 48, 48], "axes_lens": [1536, 512, 512], "rope_theta": 256.0,
        "z_image_modulation": True, "time_scale": 1000.0, "pad_tokens_multiple": 32})
    config.set_inference_dtype(torch.float32, None)
    model = comfy.model_base.Lumina2(config, device="cpu")
    generator = torch.Generator().manual_seed(0)
    model.diffusion_model.load_state_dict({key: torch.randn(t.shape, generator=generator) * 0.05
                                           for key, t in model.diffusion_model.state_dict().items()})
    return comfy.model_patcher.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


def seeded(module, seed=0):
    """`module` with seeded random weights (x 0.05), in float32 on the CPU."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    module.load_state_dict({key: torch.randn(t.shape, generator=generator) * 0.05 for key, t in module.state_dict().items()})
    return module


def tiny_qwen_image():
    """A tiny Qwen-Image on the CPU: core's QwenImage config and QwenImageTransformer2DModel with Qwen-Image's RoPE (axes
    16 / 56 / 56 of one 128-wide head, theta 10000), one block, captions of 32 features, seeded random weights; a
    ModelPatcher. Its latent is the Qwen VAE's: 16 channels with a frame axis."""
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models
    import torch

    config = comfy.supported_models.QwenImage(dict(QWEN_UNET))
    config.set_inference_dtype(torch.float32, None)
    model = comfy.model_base.QwenImage(config, device="cpu")
    seeded(model.diffusion_model)
    return comfy.model_patcher.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


class StandInVAE:
    """A stand-in VAE at 8 px per cell: decodes 3 latent channels through a sigmoid, encodes their inverse into 16
    channels. frames: the latent has a frame axis, (B, C, 1, h, w), and the decode one too, (B, 1, H, W, 3), as core's
    Wan 2.1 VAE gives Qwen-Image."""
    output_channels = 3

    def __init__(self, frames):
        self.frames = frames

    def decode(self, samples):
        import torch

        return torch.sigmoid(samples[:, :3]).repeat_interleave(8, -2).repeat_interleave(8, -1).movedim(1, -1).contiguous()

    def encode(self, pixels):
        import torch
        import torch.nn.functional as F

        x = torch.logit(F.avg_pool2d(pixels[..., :3].movedim(-1, 1), 8).clamp(1e-3, 1 - 1e-3))
        x = x.repeat(1, 6, 1, 1)[:, :16].contiguous()
        return x.unsqueeze(2) if self.frames else x

    def spacial_compression_encode(self):
        return 8

    def spacial_compression_decode(self):
        return 8

    def vae_output_dtype(self):
        import torch

        return torch.float32


def maker(name, rtype, value):
    """A test-only node class giving `value` as its one `rtype` output."""
    return type(name, (), {"RETURN_TYPES": (rtype,), "FUNCTION": "make", "CATEGORY": "testing",
                           "INPUT_TYPES": classmethod(lambda cls: {"required": {}}), "make": lambda self: (value,)})


def register_nodes(mp, patcher, caption, vae, kept, control=None, patch=None, image=None, sigmas=None):
    """Registers, on the MonkeyPatch `mp`, the test-only nodes: the model, a caption conditioning, the VAE, a control
    net, a model patch, an image, sigmas, and BCTest_DKeep (an output node keeping a LATENT's samples or an IMAGE in
    `kept` under its tag). -> the base prompt (model "1", conditioning "2", VAE "3")."""
    import nodes

    class Keep:
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"tag": ("STRING", {"default": ""})}, "optional": {"latent": ("LATENT",), "image": ("IMAGE",)}}

        def keep(self, tag, latent=None, image=None):
            tensor = latent["samples"] if latent is not None else image
            if tensor is None:
                raise ValueError(f"BCTest_DKeep {tag!r}: link latent or image")
            kept[tag] = tensor.clone()
            return {}

    for key, cls in {"BCTest_DModel": maker("Model", "MODEL", patcher), "BCTest_DCond": maker("Cond", "CONDITIONING", [[caption, {}]]),
                     "BCTest_DVAE": maker("VAE", "VAE", vae), "BCTest_DKeep": Keep,
                     "BCTest_DControl": maker("Control", "CONTROL_NET", control), "BCTest_DPatch": maker("Patch", "MODEL_PATCH", patch),
                     "BCTest_DImage": maker("Image", "IMAGE", image), "BCTest_DSigmas": maker("Sigmas", "SIGMAS", sigmas)}.items():
        mp.setitem(nodes.NODE_CLASS_MAPPINGS, key, cls)
    return {"1": N("BCTest_DModel"), "2": N("BCTest_DCond"), "3": N("BCTest_DVAE")}


def ksampler_node(model, latent, seed, denoise, positive=("2", 0), negative=("2", 0)):
    return N("KSampler", model=model, seed=seed, steps=2, cfg=1.0, sampler_name="dpmpp_sde", scheduler="beta",
             positive=list(positive), negative=list(negative), latent_image=latent, denoise=denoise)


def dual_sampler_node(blend, dype="auto", positive=("2", 0), negative=("2", 0), **kw):
    return N("BC_DualSampler", model=["1", 0], model_2=["1", 0], positive=list(positive), negative=list(negative),
             latent_image=["4", 0], vae=["3", 0], seed=3, steps_1=2, cfg_1=1.0, sampler_1="dpmpp_sde", scheduler_1="beta",
             steps_2=2, cfg_2=1.0, sampler_2="dpmpp_sde", scheduler_2="beta", denoise_2=0.45, upscale_method="bislerp",
             scale_by=2.0, blend_factor=blend, pixel_upscale_method="lanczos", second_seed="increment", dype=dype, **kw)


def run(runtime, prompt):
    """-> (the run went through, the messages of its execution errors)."""
    executor, valid = runtime.run(prompt)
    assert valid[0], valid[1]
    return executor.success, [m[1].get("exception_message", "") for m in executor.status_messages if m[0] == "execution_error"]


def drop_dead_models():
    """Collects an earlier run's freed patchers (they sit in reference cycles until a collection) and drops the entries
    of core's loaded models that core's LoadedModel.is_dead() then calls dead (the patcher freed, the model still
    held)."""
    import comfy.model_management as mm

    gc.collect()
    mm.current_loaded_models[:] = [m for m in mm.current_loaded_models if not m.is_dead()]


# --- each model DyPE takes -------------------------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["Z-Image", "Qwen-Image"], ids=["zimage", "qwen_image"])
def dype_model(request, comfy_runtime):
    """DyPE Patcher and Dual Sampler on a tiny `name` (CPU):
    - DyPE Patcher enable on a latent at the model's base_resolution (Z-Image 1024, Qwen-Image 1328 px), and on a 2048 px
      latent between two runs of the unpatched model;
    - Dual Sampler (1024 x 64 px, x2: DyPE on in the second pass) and the core chain KSampler -> Upscale Latent By ->
      KSampler(DyPE Patcher at the second pass's first sigma) -> VAE Decode x2 at blend_factor 0; at 1 against VAE
      Decode -> ImageScale lanczos -> VAE Encode; at 0.5 against core's Latent Blend of the two; model_2 not linked;
      dype disable; dype auto with scale_by not over dype_auto_scale."""
    import comfy.samplers
    import torch

    name = request.param
    patcher, vae, attribute = {"Z-Image": (tiny_zimage(), StandInVAE(frames=False), "rope_embedder"),
                               "Qwen-Image": (tiny_qwen_image(), StandInVAE(frames=True), "pe_embedder")}[name]
    caption = torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(1))
    kept = {}
    r = {"name": name, "vae": vae, "base_px": {"Z-Image": 1024, "Qwen-Image": 1328}[name]}
    with pytest.MonkeyPatch.context() as mp:
        base = register_nodes(mp, patcher, caption, vae, kept)

        def one_pass(width, mode=None):
            kept.clear()
            patch = {} if mode is None else {"5": N("BC_DyPEPatcher", model=["1", 0], mode=mode, dype_start_sigma=1.0)}
            ok, _ = run(comfy_runtime, {**base, "4": N("EmptySD3LatentImage", width=width, height=64, batch_size=1), **patch,
                                        "6": ksampler_node(["5" if patch else "1", 0], ["4", 0], 3, 1.0),
                                        "7": N("BCTest_DKeep", tag="latent", latent=["6", 0])})
            return kept.get("latent") if ok else None

        r["plain"], r["at_base"] = one_pass(r["base_px"]), one_pass(r["base_px"], "enable")
        r["before"], r["dyped"] = one_pass(2048), one_pass(2048, "enable")
        r["embedder"] = type(getattr(patcher.model.diffusion_model, attribute)).__name__
        r["after"] = one_pass(2048)

        start = float(comfy.samplers.KSampler(patcher, steps=2, device="cpu", sampler="dpmpp_sde", scheduler="beta",
                                              denoise=0.45).sigmas[0])

        def chain(blend):
            prompt = {**base, "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                      "5": ksampler_node(["1", 0], ["4", 0], 3, 1.0),
                      "6": N("LatentUpscaleBy", samples=["5", 0], upscale_method="bislerp", scale_by=2.0),
                      "9": N("VAEDecode", samples=["5", 0], vae=["3", 0]),
                      "11": N("ImageScale", image=["9", 0], upscale_method="lanczos", width=2048, height=128, crop="disabled"),
                      "12": N("VAEEncode", pixels=["11", 0], vae=["3", 0]),
                      "13": N("LatentBlend", samples1=["12", 0], samples2=["6", 0], blend_factor=blend),
                      "7": N("BC_DyPEPatcher", model=["1", 0], mode="enable", dype_start_sigma=start),
                      "8": ksampler_node(["7", 0], [{0.0: "6", 1.0: "12"}.get(blend, "13"), 0], 4, 0.45),
                      "10": N("VAEDecode", samples=["8", 0], vae=["3", 0]),
                      "k1": N("BCTest_DKeep", tag="first", image=["9", 0]), "k2": N("BCTest_DKeep", tag="second", image=["10", 0]),
                      "k3": N("BCTest_DKeep", tag="latent", latent=["8", 0])}
            if blend == 0.0:
                for unused in ("11", "12", "13"):
                    del prompt[unused]
            elif blend == 1.0:
                del prompt["6"], prompt["13"]
            return prompt

        def dual(blend, dype="auto", **kw):
            return {**base, "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                    "5": dual_sampler_node(blend, dype, **kw),
                    "k1": N("BCTest_DKeep", tag="first", image=["5", 0]), "k2": N("BCTest_DKeep", tag="second", image=["5", 1]),
                    "k3": N("BCTest_DKeep", tag="latent", latent=["5", 2])}

        blends, got = {}, {}
        for blend in (0.0, 1.0, 0.5):
            kept.clear()
            ok_a, _ = run(comfy_runtime, chain(blend))
            want = dict(kept)
            kept.clear()
            ok_b, _ = run(comfy_runtime, dual(blend))
            got = dict(kept)
            blends[blend] = (ok_a and ok_b, want, got)
        r["blends"], r["got"] = blends, got
        kept.clear()
        one_model = dual(0.5)
        del one_model["5"]["inputs"]["model_2"]
        r["one_model"] = (run(comfy_runtime, one_model)[0], dict(kept))
        kept.clear()
        ok, _ = run(comfy_runtime, dual(0.5, "disable"))
        r["off"] = (ok, kept.get("latent"))
        kept.clear()
        ok, _ = run(comfy_runtime, dual(0.5, dype_auto_scale=2.0))
        r["auto_off"] = (ok, kept.get("latent"))
    return r


def test_dype_patcher_enable_at_base_resolution_leaves_the_output_bit_identical(dype_model):
    import torch

    r = dype_model
    assert r["plain"] is not None and r["at_base"] is not None and torch.equal(r["plain"], r["at_base"])


def test_dype_patcher_on_2048_px_changes_the_output_and_the_models_own_embedder_is_back(dype_model):
    import torch

    r = dype_model
    assert r["before"] is not None and r["dyped"] is not None and not torch.equal(r["before"], r["dyped"]) \
        and r["embedder"] == "EmbedND", r["embedder"]


def test_dype_patcher_leaves_nothing_on_the_model_its_next_run_is_bit_identical(dype_model):
    import torch

    r = dype_model
    assert r["after"] is not None and torch.equal(r["before"], r["after"])


@pytest.mark.parametrize("blend", [0.0, 1.0, 0.5])
def test_dual_sampler_is_bit_identical_to_the_core_chain(dype_model, blend):
    """First and second image, latent."""
    import torch

    ok, want, got = dype_model["blends"][blend]
    assert ok and set(want) == set(got) == {"first", "second", "latent"} and all(torch.equal(want[k], got[k]) for k in want), \
        {k: (tuple(want[k].shape), tuple(got[k].shape)) for k in want if k in got}


def test_dual_sampler_second_latent_is_2048_x_128_px_in_the_models_layout(dype_model):
    """x2, a multiple of 16."""
    latent = dype_model["got"].get("latent")
    assert latent is not None and tuple(latent.shape[-2:]) == (16, 256) \
        and latent.ndim == (5 if dype_model["vae"].frames else 4), None if latent is None else tuple(latent.shape)


def test_dual_sampler_without_model_2_runs_model_in_both_passes(dype_model):
    """Bit-identical to model_2 = model."""
    import torch

    ok, kept = dype_model["one_model"]
    got = dype_model["got"]
    assert ok and set(kept) == set(got) == {"first", "second", "latent"} and all(torch.equal(kept[k], got[k]) for k in got), \
        sorted(kept)


def test_dual_sampler_had_dype_on_in_the_second_pass(dype_model):
    """dype disable gives another second latent."""
    import torch

    ok, off = dype_model["off"]
    latent = dype_model["got"].get("latent")
    assert ok and off is not None and latent is not None and not torch.equal(off, latent)


def test_dual_sampler_dype_auto_not_over_dype_auto_scale_is_disable(dype_model):
    """scale_by 2.0, dype_auto_scale 2.0: the same second latent as dype disable."""
    import torch

    ok, latent = dype_model["auto_off"]
    off = dype_model["off"][1]
    assert ok and off is not None and latent is not None and torch.equal(latent, off)


# --- a model DyPE does not take ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lumina2(comfy_runtime):
    """Core's Lumina 2 config on the tiny NextDiT, a model DyPE does not take; its model calls counted while a test
    runs."""
    patcher = tiny_zimage("Lumina2")
    calls = []
    hook = patcher.model.diffusion_model.register_forward_pre_hook(lambda module, args: calls.append(1))
    yield patcher, calls
    hook.remove()


def unsupported_dual(mp, patcher, kept, **inputs):
    import torch

    base = register_nodes(mp, patcher, torch.zeros(1, 8, 32), StandInVAE(frames=False), kept)
    prompt = {**base, "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1), "5": dual_sampler_node(0.0),
              "k": N("BCTest_DKeep", tag="latent", latent=["5", 2])}
    prompt["5"]["inputs"].update(inputs)
    return prompt


def test_dual_sampler_dype_auto_on_a_model_dype_does_not_take_stops_before_the_first_pass(comfy_runtime, lumina2,
                                                                                         monkeypatch):
    """Naming the models DyPE takes; the model never runs."""
    patcher, calls = lumina2
    calls.clear()
    ok, errors = run(comfy_runtime, unsupported_dual(monkeypatch, patcher, {}))
    assert not ok and not calls and any("DyPE supports Z-Image, Qwen-Image models; this one is Lumina2" in e for e in errors), \
        (errors, len(calls))


def test_dual_sampler_dype_disable_on_that_model_runs_both_passes(comfy_runtime, lumina2, monkeypatch):
    patcher, calls = lumina2
    calls.clear()
    kept = {}
    ok, errors = run(comfy_runtime, unsupported_dual(monkeypatch, patcher, kept, dype="disable"))
    assert ok and "latent" in kept and calls, errors


def test_dual_sampler_dype_auto_not_over_dype_auto_scale_on_that_model_is_disable(comfy_runtime, lumina2, monkeypatch):
    """Both passes run."""
    patcher, _ = lumina2
    kept = {}
    ok, errors = run(comfy_runtime, unsupported_dual(monkeypatch, patcher, kept, dype="auto", dype_auto_scale=2.0))
    assert ok and "latent" in kept, errors


def test_dype_patcher_enable_on_a_model_dype_does_not_take_is_an_error_naming_the_models(comfy_runtime, lumina2,
                                                                                         monkeypatch):
    import torch

    patcher, _ = lumina2
    base = register_nodes(monkeypatch, patcher, torch.zeros(1, 8, 32), StandInVAE(frames=False), {})
    ok, errors = run(comfy_runtime, {**base, "5": N("BC_DyPEPatcher", model=["1", 0], mode="enable", dype_start_sigma=1.0),
                                     "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                                     "6": ksampler_node(["5", 0], ["4", 0], 3, 1.0),
                                     "k": N("BCTest_DKeep", tag="latent", latent=["6", 0])})
    assert not ok and any("DyPE supports Z-Image, Qwen-Image models" in e for e in errors), errors


def test_dype_patcher_with_a_dype_config_for_another_model_is_an_error_naming_both(comfy_runtime, monkeypatch):
    """A DyPE Config set for Qwen-Image on a Z-Image model."""
    import torch

    base = register_nodes(monkeypatch, tiny_zimage(), torch.zeros(1, 8, 32), StandInVAE(frames=False), {})
    ok, errors = run(comfy_runtime, {**base, "c": N("BC_DyPEConfig", model="Qwen-Image", method="vision_yarn",
                                                    base_resolution=1328, dype_scale=2.0, dype_exponent=1.0,
                                                    yarn_alt_scaling=False, edited=""),
                                     "5": N("BC_DyPEPatcher", model=["1", 0], mode="enable", dype_start_sigma=1.0,
                                            dype_config=["c", 0]),
                                     "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                                     "6": ksampler_node(["5", 0], ["4", 0], 3, 1.0),
                                     "k": N("BCTest_DKeep", tag="latent", latent=["6", 0])})
    assert not ok and any("DyPE Config is set for Qwen-Image, the model is Z-Image" in e for e in errors), errors


# --- the ControlNets --------------------------------------------------------------------------------------------------


class RopeLog:
    """Which rotary embedder computes inside a module's forward: while on, core's EmbedND.forward logs "core" and the
    pack's DyPE embedder (libs/dype/embed.py, every model's) "dype". watch(module) records, for each forward of
    `module`, (the latent's width in cells, the set of kinds computed during it)."""

    def __init__(self, dype_embedder):
        import comfy.ldm.flux.layers

        self.classes = {"core": comfy.ldm.flux.layers.EmbedND, "dype": dype_embedder}
        self.held = {kind: cls.forward for kind, cls in self.classes.items()}
        self.open = []    # the kind lists of the forwards in progress
        self.calls = []   # (module label, width in cells, kinds)
        self.hooks = []
        self.mp = pytest.MonkeyPatch()  # the logged forwards in place, while on

    def __enter__(self):
        for kind, cls in self.classes.items():
            def logged(this, *args, _forward=self.held[kind], _kind=kind, **kwargs):
                for kinds in self.open:
                    kinds.add(_kind)
                return _forward(this, *args, **kwargs)
            self.mp.setattr(cls, "forward", logged)
        return self

    def __exit__(self, *exc):
        self.mp.undo()
        for hook in self.hooks:
            hook.remove()

    def watch(self, module, label):
        def enter(m, args, kwargs):
            x = kwargs.get("x", args[0] if args else None)
            self.open.append(set())
            self.calls.append((label, None if x is None else int(x.shape[-1]), self.open[-1]))

        def leave(m, args, output):
            self.open.pop()

        self.hooks += [module.register_forward_pre_hook(enter, with_kwargs=True), module.register_forward_hook(leave, always_call=True)]

    def of(self, label):
        return [(width, kinds) for name, width, kinds in self.calls if name == label]


def kinds_of(calls):
    return sorted({kind for _, kinds in calls for kind in kinds}) if calls else None


@pytest.fixture(scope="module")
def controlnets(bcnodes, comfy_runtime):
    """ControlNets with DyPE on (DyPE Patcher enable, a 2048 x 64 px latent), each checked by the rotary embedder that
    computes during it (RopeLog): on tiny Qwen-Image core's Fun ControlNet (QwenFunControlNet: the diffusion model's
    embedder, through Apply ControlNet with the stand-in VAE), the InstantX ControlNet (its own embedder) and DiffSynth's
    block-wise model patch (QwenImageDiffsynthControlnet: inside the model); on tiny Z-Image DiffSynth's Fun ControlNet
    model patch (ZImageFunControlnet: the model's rotations). Each computes with DyPE's embedder in every step, with
    core's EmbedND without DyPE (enable on a latent at base_resolution), and the embedders are core's after the run.
    Dual Sampler with the Fun ControlNet: core's in the first pass (1024 px), DyPE's in the second (2048 px). An
    area-conditioned crop (Conditioning Set Area, 1024 of the 2048 px on Z-Image, enable): its model calls compute with
    core's (not larger than base_resolution), the full latent's with DyPE's.

    Before each run the loaded-model entries core's own is_dead() calls dead are dropped: an earlier run's chained clones
    (DiffSynth's, then DyPE's on it) are freed together, so core cannot switch their entry to a parent, and core's
    ControlNet hint re-encode (loaded_models(only_currently_used=True) -> load_models_gpu) would meet it as None.
    -> the results by check."""
    import comfy.controlnet
    import comfy.latent_formats
    import comfy.ldm.lumina.controlnet
    import comfy.ldm.qwen_image.controlnet
    import comfy.model_patcher
    import comfy.ops
    import torch
    from comfy_extras.nodes_model_patch import QwenImageBlockWiseControlNet

    dype_embedder = bcnodes["libs.dype.embed"].DyPEEmbedND
    ops, cpu = comfy.ops.disable_weight_init, torch.device("cpu")
    image = torch.rand(1, 64, 512, 3, generator=torch.Generator().manual_seed(2))
    results = {}

    def qwen_control(kind, log):
        if kind == "fun":
            model = seeded(comfy.ldm.qwen_image.controlnet.QwenImageFunControlNetModel(
                control_in_features=132, inner_dim=128, num_attention_heads=1, attention_head_dim=128, num_control_blocks=1,
                main_model_double=1, injection_layers=(0,), dtype=torch.float32, device=cpu, operations=ops), 3)
            log.watch(model, "control")
            return comfy.controlnet.QwenFunControlNet(model, compression_ratio=1, latent_format=comfy.latent_formats.Wan21(),
                                                      concat_mask=False, load_device=cpu, manual_cast_dtype=None, extra_conds=[])
        model = seeded(comfy.ldm.qwen_image.controlnet.QwenImageControlNetModel(
            extra_condition_channels=0, dtype=torch.float32, device=cpu, operations=ops, **QWEN_UNET), 4)
        log.watch(model, "control")
        return comfy.controlnet.ControlNet(model, compression_ratio=1, latent_format=comfy.latent_formats.Wan21(), concat_mask=False,
                                           load_device=cpu, manual_cast_dtype=None, extra_conds=[])

    def sample(patcher, vae, width, mode, apply, control=None, patch=None):
        """One KSampler run of `patcher` under DyPE Patcher (mode) with the ControlNet `apply` puts on: "cn" core's
        Apply ControlNet on the conditioning, "qwen" / "zimage" core's DiffSynth node on the model."""
        drop_dead_models()
        kept = {}
        with pytest.MonkeyPatch.context() as mp:
            base = register_nodes(mp, patcher, torch.zeros(1, 8, 32), vae, kept, control=control, patch=patch, image=image)
            prompt = {**base, "i": N("BCTest_DImage"), "4": N("EmptySD3LatentImage", width=width, height=64, batch_size=1),
                      "k": N("BCTest_DKeep", tag="latent", latent=["6", 0])}
            model, cond = ["1", 0], (["2", 0], ["2", 0])
            if apply == "cn":
                prompt["a"] = N("ControlNetApplyAdvanced", positive=["2", 0], negative=["2", 0], control_net=["BCc", 0],
                                image=["i", 0], strength=1.0, start_percent=0.0, end_percent=1.0, vae=["3", 0])
                prompt["BCc"] = N("BCTest_DControl")
                cond = (["a", 0], ["a", 1])
            else:
                prompt["p"] = N("BCTest_DPatch")
                if apply == "qwen":
                    prompt["m"] = N("QwenImageDiffsynthControlnet", model=["1", 0], model_patch=["p", 0], vae=["3", 0],
                                    image=["i", 0], strength=1.0)
                else:
                    prompt["m"] = N("ZImageFunControlnet", model=["1", 0], model_patch=["p", 0], vae=["3", 0], strength=1.0,
                                    image=["i", 0])
                model = ["m", 0]
            prompt["5"] = N("BC_DyPEPatcher", model=model, mode=mode, dype_start_sigma=1.0)
            prompt["6"] = ksampler_node(["5", 0], ["4", 0], 3, 1.0, *cond)
            ok, _ = run(comfy_runtime, prompt)
        return ok and "latent" in kept

    qwen = tiny_qwen_image()
    for kind in ("fun", "instantx"):
        for width, mode, want in ((2048, "enable", ["dype"]), (1328, "enable", ["core"])):
            with RopeLog(dype_embedder) as log:
                control = qwen_control(kind, log)
                ran = sample(qwen, StandInVAE(frames=True), width, mode, "cn", control=control)
            got = kinds_of(log.of("control"))
            results[(kind, width)] = (ran and got == want, f"ran {ran} computed {got} in {len(log.of('control'))} calls")
        held = control.control_model.pe_embedder if kind == "instantx" else qwen.model.diffusion_model.pe_embedder
        results[(kind, "after")] = (type(held).__name__ == "EmbedND", type(held).__name__)

    blockwise = seeded(QwenImageBlockWiseControlNet(num_layers=1, in_dim=64, additional_in_dim=0, dim=128, device=cpu,
                                                    dtype=torch.float32, operations=ops), 5)
    held_block = blockwise.control_block
    patched_calls = []
    blockwise.control_block = lambda img, cond, block_id: (patched_calls.append(1), held_block(img, cond, block_id))[1]
    patch = comfy.model_patcher.CoreModelPatcher(blockwise, load_device=cpu, offload_device=cpu)
    for width, mode, want in ((2048, "enable", ["dype"]), (1328, "enable", ["core"])):
        patched_calls.clear()
        with RopeLog(dype_embedder) as log:
            log.watch(qwen.model.diffusion_model, "model")
            ran = sample(qwen, StandInVAE(frames=True), width, mode, "qwen", patch=patch)
        got = kinds_of(log.of("model"))
        results[("diffsynth", width)] = (ran and bool(patched_calls) and got == want,
                                         f"ran {ran} patch calls {len(patched_calls)} computed {got}")

    zimage = tiny_zimage()
    fun = seeded(comfy.ldm.lumina.controlnet.ZImage_Control(dim=256, n_heads=2, n_kv_heads=2, multiple_of=32,
                                                             ffn_dim_multiplier=8.0 / 3.0, norm_eps=1e-5, qk_norm=True,
                                                             n_control_layers=1, control_in_dim=16, dtype=torch.float32,
                                                             device=cpu, operations=ops), 6)
    patch = comfy.model_patcher.CoreModelPatcher(fun, load_device=cpu, offload_device=cpu)
    for width, mode, want in ((2048, "enable", ["dype"]), (1024, "enable", ["core"])):
        with RopeLog(dype_embedder) as log:
            log.watch(zimage.model.diffusion_model, "model")
            log.watch(fun, "control")
            ran = sample(zimage, StandInVAE(frames=False), width, mode, "zimage", patch=patch)
        got = kinds_of(log.of("model"))
        results[("zimage_fun", width)] = (ran and bool(log.of("control")) and got == want,
                                          f"ran {ran} control calls {len(log.of('control'))} computed {got}")

    drop_dead_models()
    kept = {}
    with RopeLog(dype_embedder) as log, pytest.MonkeyPatch.context() as mp:
        control = qwen_control("fun", log)
        base = register_nodes(mp, qwen, torch.zeros(1, 8, 32), StandInVAE(frames=True), kept, control=control, image=image)
        prompt = {**base, "i": N("BCTest_DImage"), "BCc": N("BCTest_DControl"),
                  "a": N("ControlNetApplyAdvanced", positive=["2", 0], negative=["2", 0], control_net=["BCc", 0], image=["i", 0],
                         strength=1.0, start_percent=0.0, end_percent=1.0, vae=["3", 0]),
                  "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                  "5": dual_sampler_node(0.0, "auto", positive=("a", 0), negative=("a", 1)),
                  "k": N("BCTest_DKeep", tag="latent", latent=["5", 2])}
        ok, _ = run(comfy_runtime, prompt)
    by_width = {}
    for width, kinds in log.of("control"):
        by_width.setdefault(width, set()).update(kinds)
    results["dual_fun"] = (ok and by_width == {128: {"core"}, 256: {"dype"}}, f"{by_width}")

    drop_dead_models()
    kept = {}
    with pytest.MonkeyPatch.context() as mp:
        base = register_nodes(mp, zimage, torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(1)),
                          StandInVAE(frames=False), kept)
        prompt = {**base, "s": N("ConditioningSetArea", conditioning=["2", 0], width=1024, height=64, x=0, y=0, strength=1.0),
                  "c": N("ConditioningCombine", conditioning_1=["2", 0], conditioning_2=["s", 0]),
                  "4": N("EmptySD3LatentImage", width=2048, height=64, batch_size=1),
                  "5": N("BC_DyPEPatcher", model=["1", 0], mode="enable", dype_start_sigma=1.0),
                  "6": ksampler_node(["5", 0], ["4", 0], 3, 1.0, ["c", 0], ["2", 0]),
                  "k": N("BCTest_DKeep", tag="latent", latent=["6", 0])}
        with RopeLog(dype_embedder) as log:
            log.watch(zimage.model.diffusion_model, "model")
            ok, _ = run(comfy_runtime, prompt)
    by_width = {}
    for width, kinds in log.of("model"):
        by_width.setdefault(width, set()).update(kinds)
    results["area"] = (ok and by_width == {128: {"core"}, 256: {"dype"}}, f"{by_width}")
    return results


@pytest.mark.parametrize("kind, width", [("fun", 2048), ("fun", 1328), ("instantx", 2048), ("instantx", 1328)],
                         ids=["fun-2048-dype", "fun-1328-core", "instantx-2048-dype", "instantx-1328-core"])
def test_a_qwen_image_controlnet_computes_with_dype_above_base_resolution_and_core_at_it(controlnets, kind, width):
    """The Fun ControlNet with the diffusion model's embedder, the InstantX ControlNet with its own."""
    ok, detail = controlnets[(kind, width)]
    assert ok, detail


@pytest.mark.parametrize("kind", ["fun", "instantx"])
def test_a_qwen_image_controlnets_embedder_is_cores_after_the_runs(controlnets, kind):
    ok, detail = controlnets[(kind, "after")]
    assert ok, detail


@pytest.mark.parametrize("width", [2048, 1328], ids=["2048-dype", "1328-core"])
def test_qwen_image_diffsynth_controlnet_the_model_it_runs_in_computes_with_dype_or_core(controlnets, width):
    ok, detail = controlnets[("diffsynth", width)]
    assert ok, detail


@pytest.mark.parametrize("width", [2048, 1024], ids=["2048-dype", "1024-core"])
def test_zimage_diffsynth_fun_controlnet_the_model_it_runs_in_computes_with_dype_or_core(controlnets, width):
    ok, detail = controlnets[("zimage_fun", width)]
    assert ok, detail


def test_dual_sampler_with_the_qwen_image_fun_controlnet_core_in_the_first_pass_dype_in_the_second(controlnets):
    ok, detail = controlnets["dual_fun"]
    assert ok, detail


def test_zimage_area_conditioning_the_crops_calls_compute_with_core_the_full_latents_with_dype(controlnets):
    ok, detail = controlnets["area"]
    assert ok, detail


# --- Dual Sampler's start sigma ---------------------------------------------------------------------------------------


class Stop(Exception):
    pass


def stop_at_the_second_pass(seen):
    """A forward pre-hook of tiny Qwen-Image stopping the run at the second pass's first model call (2048 px wide):
    there the call's sigma and the DyPE window's start sigma for the step go into `seen`."""
    def hook(module, args, kwargs):
        if args[0].shape[-1] * 8 == 2048:
            seen["call"] = float(args[1].flatten()[0])          # the call's timestep: its sigma (Qwen's multiplier 1)
            seen["start"] = module.pe_embedder.wrapper.step[2].start_sigma  # the DyPE window's Settings for the step
            raise Stop("stopped at the second pass's first model call")
    return hook


@pytest.fixture(scope="module")
def run_start(comfy_runtime):
    """Dual Sampler's DyPE start sigma under Qwen Image Shift, on tiny Qwen-Image: a 1024 x 1536 px first pass, the second
    at 2048 x 3072 px (dype auto). The second pass is stopped at its first model call (the model is not run at that
    size); there the start sigma DyPE uses must equal the sigma that call is given. -> label -> (what the hook saw, the
    first sigma of core's KSampler schedule outside the run, the grid)."""
    import comfy.samplers
    import nodes
    import torch

    qwen = tiny_qwen_image()
    seen = {}
    hook = qwen.model.diffusion_model.register_forward_pre_hook(stop_at_the_second_pass(seen), with_kwargs=True)
    shift = nodes.NODE_CLASS_MAPPINGS["BC_QwenImageShift"]()
    out = {}
    try:
        for label, mode, terminal in (("dynamic", "dynamic", True), ("fixed 3, no terminal", "fixed", False),
                                      ("fixed 3, terminal", "fixed", True)):
            shifted = shift.patch(qwen, mode, 3.0, 1.0, terminal, 0.02, 256, 8192, 0.5, 0.9)[0]
            grid = comfy.samplers.KSampler(shifted, steps=2, device="cpu", sampler="dpmpp_sde", scheduler="beta",
                                           denoise=0.45).sigmas.tolist()
            seen.clear()
            with pytest.MonkeyPatch.context() as mp:
                base = register_nodes(mp, shifted, torch.zeros(1, 8, 32), StandInVAE(frames=True), {})
                drop_dead_models()
                comfy_runtime.run({**base, "4": N("EmptySD3LatentImage", width=1024, height=1536, batch_size=1),
                                   "5": dual_sampler_node(0.0, "auto"), "k": N("BCTest_DKeep", tag="latent", latent=["5", 2])})
            out[label] = (dict(seen), grid[0], grid)  # grid[0]: how the start sigma was read before
    finally:
        hook.remove()
    return out


def test_under_qwen_image_shift_dynamic_the_start_sigma_is_the_refine_passs_first_call(run_start):
    """The start sigma at 2048 x 3072 is the second pass's first model call's: the refine pass's shift (refine_rate
    0.15, not the latent's own), not the schedule core's KSampler gives outside the run."""
    seen, before, grid = run_start["dynamic"]
    # a refine pass (denoise 0.45 on new noise) of 24576 tokens: refine_rate 0.15 from 10816 tokens' mu
    firsts = {}
    for rate in (0.15, 1.0):
        s = math.exp(0.5 + 0.4 * (10816 + rate * (24576 - 10816) - 256) / 7936)
        t = [s * x / (1 + (s - 1) * x) for x in grid]
        firsts[rate] = 1 - (1 - t[0]) / ((1 - t[-2]) / (1 - 0.02))
    assert "call" in seen and seen["start"] == seen["call"] and seen["call"] != before \
        and abs(seen["call"] - firsts[0.15]) < 1e-6 and abs(seen["call"] - firsts[1.0]) > 1e-3, \
        (seen, firsts, before)


def test_under_qwen_image_shift_fixed_3_no_terminal_the_start_sigma_is_the_first_calls_as_before(run_start):
    seen, before, _ = run_start["fixed 3, no terminal"]
    assert "call" in seen and seen["start"] == seen["call"] and seen["call"] == before, (seen, before)


def test_under_qwen_image_shift_fixed_3_terminal_the_start_sigma_is_the_first_calls(run_start):
    """Not the schedule core's KSampler gives outside the run."""
    seen, before, _ = run_start["fixed 3, terminal"]
    assert "call" in seen and seen["start"] == seen["call"] and seen["call"] != before, (seen, before)


@pytest.fixture(scope="module")
def start_modes(bcnodes, comfy_runtime, log_lines):
    """Dual Sampler's start_mode sigma and auto:
    - tiny Z-Image, sigma 0.4 with steps_2 (auto_steps off), DyPE on, and the core chain KSampler -> Upscale Latent By ->
      DyPE Patcher (dype_start_sigma: the cut's first sigma) -> SamplerCustom on the schedule the node cuts (core's beta
      schedule of 256 steps on the model's model_sampling, its sigma at full noise left out, cut at 0.4 into 2 steps by
      libs/start_sigma.cut_schedule) -> VAE Decode x2;
    - tiny Z-Image, auto at blend_factor 0.5 (the round trip through the pixel way too), its console lines;
    - tiny Qwen-Image under Qwen Image Shift dynamic, sigma 0.4 on the beta scheduler, a 2x second pass at 2048 x 3072
      stopped at its first model call, its console lines."""
    import comfy.samplers
    import nodes
    import torch

    patcher = tiny_zimage()
    sampling = patcher.get_model_object("model_sampling")
    full = comfy.samplers.calculate_sigmas(sampling, "beta", 256)
    table = full[int((full >= (float(sampling.sigmas[-1]) + float(sampling.sigmas[-2])) / 2).sum()):]
    cut = bcnodes["libs.start_sigma"].cut_schedule(table, 0.4, 2)
    caption = torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(1))
    kept = {}
    r = {"cut": cut}
    with pytest.MonkeyPatch.context() as mp:
        base = register_nodes(mp, patcher, caption, StandInVAE(frames=False), kept, sigmas=cut)
        chain = {**base, "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                 "5": ksampler_node(["1", 0], ["4", 0], 3, 1.0),
                 "6": N("LatentUpscaleBy", samples=["5", 0], upscale_method="bislerp", scale_by=2.0),
                 "7": N("BC_DyPEPatcher", model=["1", 0], mode="enable", dype_start_sigma=float(cut[0])),
                 "s": N("BCTest_DSigmas"), "ks": N("KSamplerSelect", sampler_name="dpmpp_sde"),
                 "8": N("SamplerCustom", model=["7", 0], add_noise=True, noise_seed=4, cfg=1.0, positive=["2", 0],
                        negative=["2", 0], sampler=["ks", 0], sigmas=["s", 0], latent_image=["6", 0]),
                 "9": N("VAEDecode", samples=["5", 0], vae=["3", 0]), "10": N("VAEDecode", samples=["8", 0], vae=["3", 0]),
                 "k1": N("BCTest_DKeep", tag="first", image=["9", 0]), "k2": N("BCTest_DKeep", tag="second", image=["10", 0]),
                 "k3": N("BCTest_DKeep", tag="latent", latent=["8", 0])}
        kept.clear()
        ok_a, _ = run(comfy_runtime, chain)
        want = dict(kept)

        def dual(blend, **kw):
            return {**base, "4": N("EmptySD3LatentImage", width=1024, height=64, batch_size=1),
                    "5": dual_sampler_node(blend, "auto", **kw),
                    "k1": N("BCTest_DKeep", tag="first", image=["5", 0]), "k2": N("BCTest_DKeep", tag="second", image=["5", 1]),
                    "k3": N("BCTest_DKeep", tag="latent", latent=["5", 2])}

        kept.clear()
        ok_b, _ = run(comfy_runtime, dual(0.0, start_mode="sigma", start_sigma=0.4, auto_steps=False))
        r["sigma"] = (ok_a and ok_b, want, dict(kept))
        kept.clear()
        with log_lines() as lines:
            ok, _ = run(comfy_runtime, dual(0.5, start_mode="auto"))
        r["auto"] = (ok and "latent" in kept, list(lines))

    qwen = tiny_qwen_image()
    seen = {}
    hook = qwen.model.diffusion_model.register_forward_pre_hook(stop_at_the_second_pass(seen), with_kwargs=True)
    shifted = nodes.NODE_CLASS_MAPPINGS["BC_QwenImageShift"]().patch(qwen, "dynamic", 3.0, 1.0, True, 0.02, 256, 8192, 0.5, 0.9)[0]
    try:
        with pytest.MonkeyPatch.context() as mp, log_lines() as lines:
            base = register_nodes(mp, shifted, torch.zeros(1, 8, 32), StandInVAE(frames=True), {})
            drop_dead_models()
            comfy_runtime.run({**base, "4": N("EmptySD3LatentImage", width=1024, height=1536, batch_size=1),
                               "5": dual_sampler_node(0.0, "auto", start_mode="sigma", start_sigma=0.4),
                               "k": N("BCTest_DKeep", tag="latent", latent=["5", 2])})
            r["qwen_shift"] = (dict(seen), list(lines))
    finally:
        hook.remove()
    return r


def test_start_mode_sigma_is_bit_identical_to_the_core_chain_on_the_cut_schedule(start_modes):
    """SamplerCustom on the cut schedule; first and second image, latent."""
    import torch

    ok, want, got = start_modes["sigma"]
    assert ok and set(want) == set(got) == {"first", "second", "latent"} and all(torch.equal(want[k], got[k]) for k in want), \
        (sorted(want), sorted(got), start_modes["cut"].tolist())


def test_start_mode_auto_runs_its_start_sigma_within_the_auto_range(start_modes):
    """The pixel way's round trip included; [0.15, 0.75]."""
    ok, lines = start_modes["auto"]
    starts = [float(line.rsplit("-> start sigma ", 1)[1].split(",")[0]) for line in lines
              if "Dual Sampler auto:" in line and "-> start sigma " in line]
    assert ok and len(starts) == 1 and 0.15 <= starts[0] <= 0.75, (starts, [line for line in lines if "Dual Sampler" in line])


def test_start_mode_sigma_under_qwen_image_shift_dynamic_refines_from_0_4(start_modes):
    """The second pass is a refine pass, its first model call at sigma 0.4, DyPE's start sigma the same (beta)."""
    seen, lines = start_modes["qwen_shift"]
    second = [line for line in lines if "Qwen Image Shift: latent 256x384" in line]
    assert len(second) == 1 and "refine: yes" in second[0] and "call" in seen and abs(seen["call"] - 0.4) < 1e-6 \
        and seen["start"] == seen["call"], (second, seen)
