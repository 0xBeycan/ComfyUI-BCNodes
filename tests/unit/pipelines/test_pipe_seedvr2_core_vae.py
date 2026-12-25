"""The SeedVR2 VAE flows on ComfyUI's real SeedVR2 VAE (comfy/ldm/seedvr/vae.py), whose internals the pack reaches
from one place, models/seedvr2/vae.py: core's VideoAutoencoderKLWrapper at a tiny size (its block channels set to 32,
the rest of the architecture as shipped), its weights seeded, loaded through core's own comfy.sd.VAE, on the CPU as the
unit tests run (--cpu). A change to core's _encode / _decode, its CausalMemoryCache or its planner fails here first:

  - SeedVR2 VAE Encode gives core's VAE Encode latent bit for bit, sliced and whole;
  - SeedVR2 VAE Decode gives core's VAE Decode frames, rounded to float16 as the node stores them;
  - both plan with core's _plan_pass called as core's slicing_encode / slicing_decode call it for the same frames;
  - on core's real _plan_pass, for a 1088x1920 tile of an fp16 VAE on a CUDA card with core's compiler on (stood in
    by core's own predicates, monkeypatched), the decode runs core's plan, except the one-latent slice with the tail
    at once where core would run the tail a frame at a time and that slice's measured need fits the free memory;
  - the forecast of that plan (plan_decode with the free memory given, the RAM check of SeedVR2 Preprocess (Compact)) is
    the same plan, asks core's host-memory budget for nothing and logs nothing; host_caches says where the caches go.
"""

import pytest
import torch

GIB = 2 ** 30


class _Stop(Exception):
    pass


@pytest.fixture
def tiny_vae(monkeypatch):
    """Core's comfy.sd.VAE around core's SeedVR2 VAE with 32 channels per block: every weight of fan-in n drawn
    from N(0, 1 / n), the norms' weights 1, the other biases N(0, 0.01), seeded."""
    import comfy.ldm.seedvr.vae as vae_mod
    import comfy.model_management as mm
    import comfy.sd

    monkeypatch.setattr(vae_mod, "BYTEDANCE_BLOCK_OUT_CHANNELS", (32, 32, 32, 32))
    # Core parks causal caches and head frames in host memory when it can pin them (_offload_caches_for), and reads
    # them back on the device's stream, which a CPU device does not have: core's own encode fails there on ComfyUI
    # 0.47.0. No pin budget, as on a host short of RAM, keeps them where they are made, on core's side and the pack's.
    monkeypatch.setattr(mm, "ensure_pin_budget", lambda size, evict_active=False, loaded=False: False)
    generator = torch.Generator().manual_seed(0)
    sd = {}
    for name, p in vae_mod.VideoAutoencoderKLWrapper().state_dict().items():
        if p.dim() >= 2:
            sd[name] = torch.randn(p.shape, generator=generator) / p[0].numel() ** 0.5
        elif "norm" in name and name.endswith("weight"):
            sd[name] = torch.ones(p.shape)
        else:
            sd[name] = torch.randn(p.shape, generator=generator) * 0.1
    vae = comfy.sd.VAE(sd=sd, dtype=torch.float32)
    vae.throw_exception_if_invalid()
    return vae


def _pixels(n):
    return torch.rand(n, 32, 48, 3, generator=torch.Generator().manual_seed(n))


def _latent(t):
    return torch.randn(1, 16, t, 4, 6, generator=torch.Generator().manual_seed(t))


@pytest.mark.parametrize("frames", [25, 5])  # 25: slices of 5, 4, 4, 4, 4, 4; 5: one slice
def test_encode_is_core_vae_encode(bcnodes, tiny_vae, frames):
    ours = bcnodes["pipelines.seedvr2.encode"].encode(_pixels(frames), tiny_vae, 4096, 256)[0]["samples"]
    core = tiny_vae.encode(_pixels(frames))
    assert ours.shape == core.shape == (1, 16, (frames + 3) // 4, 4, 6)
    assert core.std() > 0.1  # the tiny VAE is not a constant
    assert torch.equal(ours, core)


@pytest.mark.parametrize("latents", [7, 2])  # 7: the first slice of 2 latent frames, then one each; 2: one slice
def test_decode_is_core_vae_decode(bcnodes, tiny_vae, latents):
    ours = bcnodes["pipelines.seedvr2.decode"].decode({"samples": _latent(latents)}, tiny_vae, 4096, 256)[0]
    core = tiny_vae.decode(_latent(latents))
    core = core.reshape(-1, core.shape[-3], core.shape[-2], core.shape[-1])  # VAEDecode's batch of frames
    assert ours.shape == core.shape == (latents * 4 - 3, 32, 48, 3)
    assert core.std() > 0.05
    assert torch.equal(ours, core.to(torch.float16))


def test_the_plans_are_core_plans(bcnodes, tiny_vae, monkeypatch):
    """_plan_pass gets the same arguments from the flows as from core's VAE Encode and Decode on the same clip."""
    import comfy.ldm.seedvr.vae as vae_mod
    import comfy.model_management as mm

    monkeypatch.setattr(mm, "get_free_memory", lambda dev=None, torch_free_too=False: 8 * GIB)
    calls = []
    plan_pass = vae_mod._plan_pass

    def recorded(*args):
        calls.append(args)
        return plan_pass(*args)

    monkeypatch.setattr(vae_mod, "_plan_pass", recorded)
    bcnodes["pipelines.seedvr2.encode"].encode(_pixels(25), tiny_vae, 4096, 256)
    tiny_vae.encode(_pixels(25))
    bcnodes["pipelines.seedvr2.decode"].decode({"samples": _latent(7)}, tiny_vae, 4096, 256)
    tiny_vae.decode(_latent(7))
    assert len(calls) == 4 and calls[0] == calls[1] and calls[2] == calls[3]
    assert calls[0][3] == 6 and calls[2][3] == 6  # latent frames past the first: an encode's and a decode's


# free memory (GiB) for an fp16 1088x1920 decode tile of 6 latent frames, core's compiler on or off -> the plan:
# (latent frames per slice, tail frames per run (None: a slice at once), caches offloaded, caches compiled)
@pytest.mark.parametrize("free_gib, compiler, dtype, plan", [
    (29.4, True, torch.float16, (1, None, False, True)),  # a 5090: core would compile the caches, the tail a frame at a time
    (94.0, True, torch.float16, (4, None, False, True)),  # 96 GB: core's 4 latents a slice, tail at once
    (22.5, True, torch.float16, (1, None, True, False)),  # 24 GB: core's one latent a slice, caches in host memory
    (20.0, True, torch.float16, (1, 1, True, False)),  # less: core's tail a frame at a time, caches in host memory
    (29.4, False, torch.float16, (1, None, True, False)),  # no compiler: core's plan
    (29.4, True, torch.float32, (1, 1, True, False)),  # an fp32 VAE: core's plan
])
def test_decode_plan(bcnodes, tiny_vae, monkeypatch, free_gib, compiler, dtype, plan):
    """Core's real _plan_pass with core's figures; the card is core's predicates and free memory, monkeypatched."""
    import comfy.model_management as mm
    import comfy.model_prefetch

    monkeypatch.setattr(mm, "get_free_memory", lambda dev=None, torch_free_too=False: int(free_gib * GIB))
    monkeypatch.setattr(mm, "extra_reserved_memory", lambda: GIB // 2)
    monkeypatch.setattr(mm, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(mm, "vram_state", mm.VRAMState.NORMAL_VRAM)
    monkeypatch.setattr(mm, "ensure_pin_budget", lambda size, evict_active=False, loaded=False: True)
    monkeypatch.setattr(comfy.model_prefetch, "malloc_graph_enabled", lambda device: compiler)
    monkeypatch.setattr(tiny_vae, "vae_dtype", dtype)
    flow = bcnodes["pipelines.seedvr2.decode"]
    monkeypatch.setattr(flow, "make_room_for_vae", lambda vae, needed: None)
    planned = []

    def stop(model, kind, plan, device, slices, sliced, sink):
        planned.append(tuple(plan))
        raise _Stop

    monkeypatch.setattr(flow, "run_pass", stop)
    with pytest.raises(_Stop):
        flow.decode({"samples": torch.zeros(1, 16, 6, 136, 240)}, tiny_vae, 4096, 256)
    assert planned == [plan]


@pytest.mark.parametrize("free_gib, compiler, dtype, plan, in_ram", [
    (29.4, True, torch.float16, (1, None, False, True), False),
    (94.0, True, torch.float16, (4, None, False, True), False),
    (22.5, True, torch.float16, (1, None, True, False), True),
    (20.0, True, torch.float16, (1, 1, True, False), True),
    (29.4, False, torch.float16, (1, None, True, False), True),
    (29.4, True, torch.float32, (1, 1, True, False), True),
])
def test_decode_plan_forecast(bcnodes, tiny_vae, monkeypatch, caplog, free_gib, compiler, dtype, plan, in_ram):
    import logging

    import comfy.model_management as mm
    import comfy.model_prefetch

    asked = []

    def pin_budget(size, evict_active=False, loaded=False):
        asked.append(size)
        return True

    monkeypatch.setattr(mm, "get_free_memory", lambda dev=None, torch_free_too=False: 0)  # a forecast never reads it
    monkeypatch.setattr(mm, "extra_reserved_memory", lambda: GIB // 2)
    monkeypatch.setattr(mm, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(mm, "vram_state", mm.VRAMState.NORMAL_VRAM)
    monkeypatch.setattr(mm, "ensure_pin_budget", pin_budget)
    monkeypatch.setattr(comfy.model_prefetch, "malloc_graph_enabled", lambda device: compiler)
    monkeypatch.setattr(tiny_vae, "vae_dtype", dtype)
    vae = bcnodes["models.seedvr2.vae"]
    with caplog.at_level(logging.INFO):
        got = vae.plan_decode(vae.vae_model(tiny_vae), tiny_vae, 6, 136, 240, free=int(free_gib * GIB))
    assert tuple(got) == plan and vae.host_caches(got) is in_ram
    assert all(size == 0 for size in asked) and "SeedVR2 VAE Decode" not in caplog.text
