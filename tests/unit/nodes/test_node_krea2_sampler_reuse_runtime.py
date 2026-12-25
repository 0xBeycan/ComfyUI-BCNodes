"""Krea 2 Sampler's reuse (nodes/krea2_sampler.py) through ComfyUI's executor, in this process (the comfy_runtime fixture),
one executor across the runs so an unchanged upstream output reaches the node as the same object. A tiny Krea 2, the
stand-in VAE and a stand-in CLIP (each encode a seeded conditioning of its text) feed the prompts; the sampler run, the
depth estimate and the depth control's attach are stand-ins that record their calls (the sampler's latent a function of
its settings), so what is counted is which step ran:

- degrid and preset re-run the node and reuse the depth map, the encode, the sampling and the decode; the outputs are a
  fresh run's;
- the seed, the sampler widgets, control_strength and control_end reuse the depth map and the encode and sample again;
- the latent's size makes the depth map again; the prompt text encodes again and reuses the map.
"""

import copy
import os
import zlib

import pytest

import _tiny_krea2
from _prompt import N

UNET = "tiny_krea2_sampler_reuse.safetensors"


@pytest.fixture
def world(comfy_runtime, bcnodes, stand_in_vae, sampling_test_nodes, monkeypatch):
    """(the base prompt, the calls: "estimate", "encode", "sample" in order)."""
    import folder_paths
    import nodes
    import torch

    folder = folder_paths.get_folder_paths("diffusion_models")[0]
    os.makedirs(folder, exist_ok=True)
    width = _tiny_krea2.write_krea2(os.path.join(folder, UNET))
    calls = []

    class StandInClip:
        def tokenize(self, text, **kwargs):
            return {"text": text}

        def encode_from_tokens_scheduled(self, tokens):
            calls.append("encode")
            seed = zlib.crc32(tokens["text"].encode())
            return [[torch.randn(1, 8, width, generator=torch.Generator().manual_seed(seed)), {}]]

    def estimate(rgb, model, resolution, size):
        calls.append("estimate")
        h, w = size
        return (torch.linspace(0.0, 1.0, w).view(1, 1, w, 1).expand(rgb.shape[0], h, w, 3) * float(rgb.mean())).contiguous()

    def ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, *a, **kw):
        calls.append("sample")
        shift = seed / 10 + steps / 100 + cfg / 1000 + len(sampler_name) / 1e4 + float(positive[0][0].mean())
        return {**latent, "samples": latent["samples"] + shift + float(model.model_options.get("bc_test_strength", 0))}

    def apply_depth(patcher, path, name, strength, vae, depth_map, latent, node, window=None):
        patcher.model_options["bc_test_strength"] = strength * 10 + float(depth_map.mean()) + (window is not None)

    monkeypatch.setattr(bcnodes["pipelines.depth_anything"], "estimate", estimate)
    monkeypatch.setattr(bcnodes["pipelines.krea2_control"], "apply_depth", apply_depth)
    monkeypatch.setattr(bcnodes["libs.sampling"], "ksampler", ksampler)
    monkeypatch.setattr(bcnodes["models.krea2.weights"], "lora_path", lambda kind, node: f"/path/to/{kind}.safetensors")
    clip = type("Clip", (), {"RETURN_TYPES": ("CLIP",), "FUNCTION": "make", "CATEGORY": "testing",
                             "INPUT_TYPES": classmethod(lambda cls: {"required": {}}), "make": lambda self: (StandInClip(),)})
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_KRClip", clip)
    base = sampling_test_nodes(monkeypatch, None, torch.zeros(1), stand_in_vae(frames=True), {})
    prompt = {"1": N("UNETLoader", unet_name=UNET, weight_dtype="default"), "2": N("BCTest_KRClip"), "3": base["3"],
              "4": N("EmptyHunyuanLatentVideo", width=128, height=96, length=1, batch_size=1),
              "5": N("EmptyImage", width=30, height=40, batch_size=1, color=0x7A5040),
              "6": N("BC_Krea2Sampler", model=["1", 0], clip=["2", 0], vae=["3", 0], latent=["4", 0], seed=5,
                     preset="turbo", steps=3, cfg=1.0, sampler_name="euler", scheduler="simple", control="depth",
                     control_strength=0.7, control_end=0.5, style=False, style_strength=0.6, style_start=0.0,
                     style_end=1.0, degrid=True, positive="a dancer on a roof", negative="blurry",
                     control_image=["5", 0]),
              "7": N("PreviewAny", source=["6", 0]), "8": N("PreviewAny", source=["6", 1])}
    return prompt, calls


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex)
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def outputs(ex):
    """The image and the latent's samples."""
    image, latent = (value[0] for value in ex.caches.outputs.get_local("6").outputs[:2])
    return image, latent["samples"]


def changed(prompt, **inputs):
    out = copy.deepcopy(prompt)
    out["6"]["inputs"].update(inputs)
    return out


def counts(calls):
    return calls.count("estimate"), calls.count("encode"), calls.count("sample")


@pytest.mark.parametrize("change", [{"degrid": False}, {"preset": "raw"}])
def test_degrid_and_preset_reuse_every_step(comfy_runtime, world, caplog, change):
    import torch

    caplog.set_level("INFO")
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    first = counts(calls)
    assert first == (1, 1, 1)
    ex = run(comfy_runtime, ex, changed(prompt, **change))
    assert counts(calls) == first
    for step in ("depth map", "prompt encode", "sampling", "decode"):
        assert f"Krea 2 Sampler: {step} reused (inputs unchanged)" in caplog.text
    reused = outputs(ex)
    fresh = outputs(run(comfy_runtime, None, changed(prompt, **change)))
    assert counts(calls) == (2, 2, 2)
    assert all(torch.equal(a, b) for a, b in zip(reused, fresh))


@pytest.mark.parametrize("change", [{"seed": 6}, {"steps": 4}, {"cfg": 1.5}, {"sampler_name": "heun"},
                                    {"control_strength": 0.9}, {"control_end": 1.0}])
def test_a_sampling_widget_reuses_the_map_and_the_encode(comfy_runtime, world, change):
    import torch

    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    ex = run(comfy_runtime, ex, changed(prompt, **change))
    assert counts(calls) == (1, 1, 2)
    reused = outputs(ex)
    fresh = outputs(run(comfy_runtime, None, changed(prompt, **change)))
    assert all(torch.equal(a, b) for a, b in zip(reused, fresh))


def test_the_latent_size_makes_the_map_again(comfy_runtime, world):
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    bigger = copy.deepcopy(prompt)
    bigger["4"]["inputs"]["width"] = 160
    run(comfy_runtime, ex, bigger)
    assert counts(calls) == (2, 1, 2)


def test_the_prompt_encodes_again_and_reuses_the_map(comfy_runtime, world):
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    run(comfy_runtime, ex, changed(prompt, positive="a dancer on a bridge"))
    assert counts(calls) == (1, 2, 2)
