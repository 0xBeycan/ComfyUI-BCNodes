"""Krea 2 Control's encode reuse (nodes/krea2_control.py) through ComfyUI's executor, in this process (the comfy_runtime
fixture), one executor across the runs so an unchanged upstream output reaches the node as the same object, depth mode,
with a stand-in CLIP (each encode a seeded conditioning of its text) and the stand-in VAE, its encodes counted; the depth
control's attach and set_control record what they are given:

- strength re-runs the node and reuses the prompt encode and the depth map's encode; the control latent and the
  positive are a fresh run's;
- the prompt encodes the prompt again and reuses the depth map's encode;
- the latent's size encodes the depth map again.
"""

import copy
import zlib

import pytest
import torch

from _prompt import N


@pytest.fixture
def world(comfy_runtime, bcnodes, model_patcher, stand_in_vae, sampling_test_nodes, monkeypatch):
    """(the base prompt, the calls: "text" and "vae" encodes, ("control", its latent) in order)."""
    import nodes

    calls = []
    vae = stand_in_vae(frames=True)
    vae_encode = vae.encode
    monkeypatch.setattr(vae, "encode", lambda pixels: calls.append("vae") or vae_encode(pixels))

    class StandInClip:
        def tokenize(self, text, **kwargs):
            return {"text": text}

        def encode_from_tokens_scheduled(self, tokens):
            calls.append("text")
            seed = zlib.crc32(tokens["text"].encode())
            return [[torch.randn(1, 4, 8, generator=torch.Generator().manual_seed(seed)), {}]]

    control = bcnodes["models.krea2.control"]
    monkeypatch.setattr(control, "attach", lambda patcher, path, name, strength, node, window=None: None)
    monkeypatch.setattr(control, "set_control", lambda patcher, latent, strength: calls.append(("control", latent)))
    monkeypatch.setattr(bcnodes["models.krea2.weights"], "lora_path", lambda kind, node=None: f"/path/to/{kind}.safetensors")
    clip = type("Clip", (), {"RETURN_TYPES": ("CLIP",), "FUNCTION": "make", "CATEGORY": "testing",
                             "INPUT_TYPES": classmethod(lambda cls: {"required": {}}), "make": lambda self: (StandInClip(),)})
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_KCClip", clip)
    base = sampling_test_nodes(monkeypatch, model_patcher(), torch.zeros(1), vae, {})
    prompt = {"1": base["1"], "2": N("BCTest_KCClip"), "3": base["3"],
              "4": N("EmptyHunyuanLatentVideo", width=64, height=48, length=1, batch_size=1),
              "5": N("EmptyImage", width=40, height=30, batch_size=1, color=0x806040),
              "6": N("BC_Krea2Control", model=["1", 0], clip=["2", 0], vae=["3", 0], latent=["4", 0],
                     prompt="a dancer", control_type="depth", strength=1.0, control_image=["5", 0]),
              "7": N("PreviewAny", source=["6", 1])}
    return prompt, calls


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex)
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def changed(base, **inputs):
    out = copy.deepcopy(base)
    out["6"]["inputs"].update(inputs)
    return out


def counts(calls):
    return calls.count("text"), calls.count("vae")


def test_strength_reuses_both_encodes(comfy_runtime, world, caplog):
    caplog.set_level("INFO")
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    assert counts(calls) == (1, 1)
    ex = run(comfy_runtime, ex, changed(prompt, strength=0.6))
    assert counts(calls) == (1, 1)
    assert "Krea 2 Control: prompt encode reused" in caplog.text and "Krea 2 Control: depth map encode reused" in caplog.text
    positive = ex.caches.outputs.get_local("6").outputs[1][0]
    latent = [c[1] for c in calls if isinstance(c, tuple)][-1]["samples"]
    fresh = run(comfy_runtime, None, changed(prompt, strength=0.6))
    assert counts(calls) == (2, 2)
    fresh_latent = [c[1] for c in calls if isinstance(c, tuple)][-1]["samples"]
    assert torch.equal(latent, fresh_latent)
    assert torch.equal(positive[0][0], fresh.caches.outputs.get_local("6").outputs[1][0][0][0])


def test_the_prompt_encodes_again_and_reuses_the_depth_map(comfy_runtime, world):
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    run(comfy_runtime, ex, changed(prompt, prompt="a dancer on a roof"))
    assert counts(calls) == (2, 1)


def test_the_latent_size_encodes_the_depth_map_again(comfy_runtime, world):
    prompt, calls = world
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    bigger = copy.deepcopy(prompt)
    bigger["4"]["inputs"]["width"] = 80
    run(comfy_runtime, ex, bigger)
    assert counts(calls) == (1, 2)
