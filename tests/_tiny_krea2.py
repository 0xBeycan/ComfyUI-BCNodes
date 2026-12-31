"""A tiny Krea 2 and what the Krea 2 tests sample it with, for the tests that run prompts on it: core's own
architectures (Krea 2's SingleStreamDiT, Wan 2.1's VAE) at a tiny size with seeded random weights, and LoRAs of the
layouts the pack reads, built on the CPU (no published file, no download). ComfyUI's modules are imported inside the
functions that use them: tests/unit has ComfyUI importable, and so has the execution tests' server, whose test pack
(tests/execution/testing_nodes) builds its models here; the LoRA writers need torch and safetensors only."""

KREA2_WIDTH = 2 * 40  # the tiny Krea 2's conditioning width: two text layers of 40

# each block's linears in the tiny Krea 2: (out, in)
KREA2_TINY_LINEARS = {"attn.wq": (256, 256), "attn.wk": (128, 256), "attn.wv": (128, 256), "attn.wo": (256, 256),
                      "attn.gate": (256, 256), "mlp.up": (768, 256), "mlp.gate": (768, 256), "mlp.down": (256, 768)}


def krea2_net():
    """Core's Krea 2 (SingleStreamDiT) at the tiny size: 256 features, two blocks, two text layers of 40."""
    import comfy.ops
    from comfy.ldm.krea2.model import SingleStreamDiT

    return SingleStreamDiT(features=256, heads=2, kvheads=1, layers=2, txtlayers=2, txtdim=40,
                           operations=comfy.ops.disable_weight_init)


def krea2_state_dict():
    """The tiny Krea 2's weights, seeded random, as a checkpoint holds them (core's loader detects it as Krea 2)."""
    import torch

    generator = torch.Generator().manual_seed(0)
    return {key: torch.randn(t.shape, generator=generator) * 0.05 for key, t in krea2_net().state_dict().items()}


def write_krea2(path):
    """The tiny Krea 2 saved at `path`. -> its conditioning width."""
    from safetensors.torch import save_file

    save_file(krea2_state_dict(), path)
    return KREA2_WIDTH


def wan_vae_state_dict(seed):
    """A tiny Wan 2.1 VAE's weights (core's WanVAE, dim 16, z_dim 16), seeded random, the norms' gammas 1."""
    import comfy.ldm.wan.vae
    import torch

    generator = torch.Generator().manual_seed(seed)
    net = comfy.ldm.wan.vae.WanVAE(dim=16, z_dim=16, temperal_downsample=[False, True, True])
    return {key: torch.ones(t.shape) if key.endswith("gamma") else torch.randn(t.shape, generator=generator) * 0.05
            for key, t in net.state_dict().items()}


def write_wan_vae(path, seed):
    """The tiny Wan 2.1 VAE saved at `path`."""
    from safetensors.torch import save_file

    save_file(wan_vae_state_dict(seed), path)


def write_control_lora(path):
    """A tiny Krea 2 control LoRA for the tiny Krea 2 saved at `path`: rank 4 on the eight linears of both blocks, a
    trained 2 x 64-wide first. -> its state dict."""
    import torch
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(3)
    control_sd = {"first.weight": torch.randn(256, 128, generator=generator) * 0.05,
                  "first.bias": torch.randn(256, generator=generator) * 0.05}
    for block in range(2):
        for target, (out, inp) in KREA2_TINY_LINEARS.items():
            control_sd[f"blocks.{block}.{target}.A"] = torch.randn(4, inp, generator=generator) * 0.05
            control_sd[f"blocks.{block}.{target}.B"] = torch.randn(out, 4, generator=generator) * 0.05
    save_file(control_sd, path)
    return control_sd


def write_plain_lora(path, seed):
    """A tiny plain Krea 2 LoRA for the tiny Krea 2 saved at `path` (the pose and style files' layout): rank 4 lora_A /
    lora_B on the eight linears of both blocks, under diffusion_model."""
    import torch
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(seed)
    lora = {}
    for block in range(2):
        for target, (out, inp) in KREA2_TINY_LINEARS.items():
            key = f"diffusion_model.blocks.{block}.{target}"
            lora[f"{key}.lora_A.weight"] = torch.randn(4, inp, generator=generator) * 0.05
            lora[f"{key}.lora_B.weight"] = torch.randn(out, 4, generator=generator) * 0.05
    save_file(lora, path)


def control_reference(model_path, control_sd, lora_strength, strength):
    """The control LoRA's mechanism by hand on core's SingleStreamDiT with the weights saved at `model_path`: the block
    weights merged with lora_strength x B . A, first a 128-wide linear with the trained weight (its control half x
    strength) and bias, for [noisy, control] on the channels; float32, eval."""
    import comfy.utils
    import torch

    reference = krea2_net()
    state = comfy.utils.load_torch_file(model_path)
    for block in range(2):
        for target in KREA2_TINY_LINEARS:
            key = f"blocks.{block}.{target}"
            state[f"{key}.weight"] = state[f"{key}.weight"] + lora_strength * control_sd[f"{key}.B"] @ control_sd[f"{key}.A"]
    reference.load_state_dict(state)
    first = torch.nn.Linear(128, 256)
    with torch.no_grad():
        first.weight.copy_(torch.cat([control_sd["first.weight"][:, :64],
                                      strength * control_sd["first.weight"][:, 64:]], 1))
        first.bias.copy_(control_sd["first.bias"])
    reference.first = first
    return reference.float().eval()


def record_calls(monkeypatch):
    """Core's Krea 2 forward recorded while `monkeypatch` holds: the list gets, for each call, (it ran inside the
    allocation graph of core's memory compiler, the names of the patches it ran with). The graph itself needs CUDA: its
    scope is replaced by one that only marks the call."""
    import contextlib

    import comfy.model_prefetch
    from comfy.ldm.krea2.model import SingleStreamDiT

    calls, graph = [], []
    forward = SingleStreamDiT._forward

    @contextlib.contextmanager
    def scope(device):
        graph.append(device)
        try:
            yield
        finally:
            graph.pop()

    def recorded(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
        patches = transformer_options.get("patches", {})
        calls.append((bool(graph), tuple(sorted(name for name, held in patches.items() if held))))
        return forward(self, x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)

    monkeypatch.setattr(comfy.model_prefetch, "malloc_graph_scope", scope)
    monkeypatch.setattr(SingleStreamDiT, "_forward", recorded)
    return calls
