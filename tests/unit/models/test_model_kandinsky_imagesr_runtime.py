"""Kandinsky Image Upscale's transformer on ComfyUI core and ComfyUI's device, in this process: tiny seeded configs
(2 blocks of 64, heads of 32, 8x8 latents) saved as safetensors the way the official files are (names, dtypes, the
config in the header); the official forward written out runs on the CPU:

- a bfloat16 file loads through the pack's loader on the operations core picks for it (disable_weight_init: bfloat16
  weights computing in bfloat16), in one CoreModelPatcher kept for the same path; ComfyUI's load_models_gpu loads it;
  its velocity matches the official forward written out (kandinsky_official, bfloat16) within bfloat16 rounding, and
  the same weights in float32 (core's manual_cast, on the CPU) match the official forward in float32 within 1e-5;
- an INT8 ConvRot file (its block linears quantized by comfy-kitchen with ConvRot, group 16, marked with comfy_quant as
  the official export) loads on core's mixed-precision ops: every block linear a core QuantizedTensor with ConvRot and
  its group, the rest bfloat16; its velocity matches the official forward on the dequantized weights (within 5 %: where
  the device runs int8 matmuls the activations are quantized too);
- a file without the config in its header loads with the official config (here the tiny one stands in for it), and one
  whose weights do not fit is refused naming the file;
- an attention override in transformer_options (what attention "sage" sets) gets every attention call, in core's
  (B, heads, tokens, head_dim) layout, and its output is used;
- unload drops the transformer and the VAE the model center holds, counting their bytes."""

import json
import math
import types
from typing import TypedDict

import pytest


class KandinskyConfig(TypedDict):
    """A Kandinsky ImageSR transformer config: the keys of the official transformer_config.json
    (models/kandinsky_imagesr/config.py OFFICIAL_CONFIG)."""

    attention_type: str
    axes_dims: list[int]
    baked_latent_size: int
    baked_visual_modulation: bool
    baked_timesteps: list[float]
    ff_dim: int
    in_visual_dim: int
    model_dim: int
    num_visual_blocks: int
    out_visual_dim: int
    patch_size: list[int]
    time_dim: int
    visual_cond: bool


KANDINSKY_TINY: KandinskyConfig = {
    "attention_type": "regular", "axes_dims": [8, 12, 12], "baked_latent_size": 8, "baked_visual_modulation": True,
    "baked_timesteps": [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18,
                        0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38],
    "ff_dim": 128, "in_visual_dim": 16, "model_dim": 64, "num_visual_blocks": 2, "out_visual_dim": 16,
    "patch_size": [1, 2, 2], "time_dim": 32, "visual_cond": False,
}
KANDINSKY_QUANTIZED = ("self_attention.to_query", "self_attention.to_key", "self_attention.to_value",
                       "self_attention.out_layer", "feed_forward.in_layer", "feed_forward.out_layer")


def kandinsky_state(config, seed):
    """A Kandinsky ImageSR transformer state dict of `config` with the official file's names and dtypes (the
    INT8 ConvRot export's header, less its int8 layers): seeded random values."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    dim, ff, time_dim, rows = config["model_dim"], config["ff_dim"], config["time_dim"], len(config["baked_timesteps"])
    patch = math.prod(config["patch_size"])

    def rand(*shape, scale, dtype=torch.bfloat16, offset=0.0):
        return (torch.randn(*shape, generator=generator) * scale + offset).to(dtype)

    sd = {"visual_embeddings.in_layer.weight": rand(dim, config["in_visual_dim"] * patch, scale=0.15),
          "visual_embeddings.in_layer.bias": rand(dim, scale=0.1)}
    for i in range(config["num_visual_blocks"]):
        p = f"visual_transformer_blocks.{i}."
        for name in ("to_query", "to_key", "to_value", "out_layer"):
            sd[f"{p}self_attention.{name}.weight"] = rand(dim, dim, scale=dim ** -0.5)
            sd[f"{p}self_attention.{name}.bias"] = rand(dim, scale=0.05)
        for name in ("query_norm", "key_norm"):
            sd[f"{p}self_attention.{name}.weight"] = rand(sum(config["axes_dims"]), scale=0.1, offset=1.0)
        sd[f"{p}feed_forward.in_layer.weight"] = rand(ff, dim, scale=dim ** -0.5)
        sd[f"{p}feed_forward.out_layer.weight"] = rand(dim, ff, scale=ff ** -0.5)
        sd[f"{p}visual_modulation_table"] = rand(rows, 6 * dim, scale=0.2)
        sd[f"{p}xattn_bias_table"] = rand(rows, dim, scale=0.1, dtype=torch.float32)
    sd["out_layer.modulation.out_layer.weight"] = rand(2 * dim, time_dim, scale=time_dim ** -0.5, dtype=torch.float32)
    sd["out_layer.modulation.out_layer.bias"] = rand(2 * dim, scale=0.1, dtype=torch.float32)
    sd["out_layer.out_layer.weight"] = rand(config["out_visual_dim"] * patch, dim, scale=dim ** -0.5)
    sd["out_layer.out_layer.bias"] = rand(config["out_visual_dim"] * patch, scale=0.05)
    sd["time_embed_table"] = rand(rows, time_dim, scale=1.0, dtype=torch.float32)
    return sd


def kandinsky_official(sd, config, latent, index, dtype):
    """KandinskyImageSRBakedTransformer3DModel.forward (kandinskylab/kandinsky-image-sr baked_transformer.py, baked
    modulation) and the diffusers Kandinsky 5 layers it uses, written out in plain torch from the file's tensors as
    they run under bfloat16 CUDA autocast: linear and SDPA on `dtype` copies of their arguments (bfloat16 in use),
    layer_norm and the rest as the code writes them, the residual stream in `dtype`. latent (B, C, H, W) float32 ->
    the velocity (B, C, H, W) float32, as the official pipeline reads it (prediction.squeeze(1).permute(0, 3, 1, 2))."""
    import torch
    import torch.nn.functional as F

    def linear(x, name):
        bias = sd.get(f"{name}.bias")
        return F.linear(x.to(dtype), sd[f"{name}.weight"].to(dtype), None if bias is None else bias.to(dtype))

    dim, heads = config["model_dim"], config["model_dim"] // sum(config["axes_dims"])
    pt, ph, pw = config["patch_size"]
    hidden = latent.permute(0, 2, 3, 1).unsqueeze(1).to(dtype)  # (B, 1, H, W, C)
    b, t, h, w, c = hidden.shape
    hidden = hidden.view(b, t // pt, pt, h // ph, ph, w // pw, pw, c).permute(0, 1, 3, 5, 2, 4, 6, 7).flatten(4, 7)
    visual = linear(hidden, "visual_embeddings.in_layer")  # Kandinsky5VisualEmbeddings
    shape = visual.shape[:-1]
    # Kandinsky5RoPE3D: args_i = outer(arange(max_pos), get_freqs(axes_dim // 2)), indexed by position / scale 1
    args = []
    for axis, count in zip(config["axes_dims"], shape[1:]):
        freqs = torch.exp(-math.log(10000.0) * torch.arange(start=0, end=axis // 2, dtype=torch.float32) / (axis // 2))
        args.append(torch.outer(torch.arange(128, dtype=torch.float32), freqs)[torch.arange(count)])
    _, duration, height, width = shape
    rope_args = torch.cat([args[0].view(1, duration, 1, 1, -1).repeat(b, 1, height, width, 1),
                           args[1].view(1, 1, height, 1, -1).repeat(b, duration, 1, width, 1),
                           args[2].view(1, 1, 1, width, -1).repeat(b, duration, height, 1, 1)], dim=-1)
    rope = torch.stack([torch.cos(rope_args), -torch.sin(rope_args), torch.sin(rope_args), torch.cos(rope_args)], dim=-1)
    rope = rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4).flatten(1, 3)  # fractal_flatten, no block mask
    visual = visual.flatten(1, 3)

    def rotary(x):  # Kandinsky5AttnProcessor.apply_rotary: its .to(torch.bfloat16) is the stream's dtype in use
        x_ = x.reshape(*x.shape[:-1], -1, 1, 2).to(torch.float32)
        return (rope * x_).sum(dim=-1).reshape(*x.shape).to(dtype).type_as(x)

    def modulate(x, shift, scale):
        return (F.layer_norm(x.float(), (dim,), eps=1e-5) * (scale.float() + 1.0) + shift.float()).type_as(x)

    for i in range(config["num_visual_blocks"]):
        p = f"visual_transformer_blocks.{i}."
        modulation = sd[f"{p}visual_modulation_table"].index_select(0, torch.tensor([index])).unsqueeze(1)
        attention_params, ff_params = modulation.chunk(2, dim=-1)
        shift, scale, gate = torch.chunk(attention_params, 3, dim=-1)
        out = modulate(visual, shift, scale)
        q, k, v = (linear(out, f"{p}self_attention.{n}") for n in ("to_query", "to_key", "to_value"))
        q, k, v = (x.reshape(*x.shape[:-1], heads, -1) for x in (q, k, v))
        q = F.rms_norm(q.float(), (q.shape[-1],), sd[f"{p}self_attention.query_norm.weight"].float()).type_as(q)
        k = F.rms_norm(k.float(), (k.shape[-1],), sd[f"{p}self_attention.key_norm.weight"].float()).type_as(k)
        q, k = rotary(q), rotary(k)
        out = F.scaled_dot_product_attention(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3))
        out = linear(out.permute(0, 2, 1, 3).flatten(-2, -1), f"{p}self_attention.out_layer")
        visual = (visual.float() + gate.float() * out.float()).type_as(visual)
        bias = sd[f"{p}xattn_bias_table"].index_select(0, torch.tensor([index])).unsqueeze(1)
        visual = (visual.float() + bias).type_as(visual)
        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = modulate(visual, shift, scale)
        out = linear(F.gelu(linear(out, f"{p}feed_forward.in_layer")), f"{p}feed_forward.out_layer")
        visual = (visual.float() + gate.float() * out.float()).type_as(visual)
    visual = visual.reshape(*shape, -1)  # fractal_unflatten
    time_embed = sd["time_embed_table"].index_select(0, torch.tensor([index]))
    shift, scale = torch.chunk(linear(F.silu(time_embed), "out_layer.modulation.out_layer").unsqueeze(1), 2, dim=-1)
    visual = (F.layer_norm(visual.float(), (dim,), eps=1e-5) * (scale.float()[:, None, None] + 1.0)
              + shift.float()[:, None, None]).type_as(visual)
    x = linear(visual, "out_layer.out_layer")
    x = x.view(*x.shape[:4], -1, pt, ph, pw).permute(0, 1, 5, 2, 6, 3, 7, 4).flatten(1, 2).flatten(2, 3).flatten(3, 4)
    return x.squeeze(1).permute(0, 3, 1, 2).float()


def assert_close(ours, reference, tolerance):
    """The largest difference relative to the reference's largest value, at most `tolerance`."""
    error = float((ours - reference).abs().max() / reference.abs().max())
    assert error <= tolerance, f"{error:.3g}"


@pytest.fixture(scope="module")
def files(bcnodes, tmp_path_factory):
    """The tiny files and what the checks compare them with: SimpleNamespace(loader, config_module, net, config, sd,
    latent, index, bf16, velocity(model, dtype, device, options=None))."""
    import torch
    from safetensors.torch import save_file

    config_module = bcnodes["models.kandinsky_imagesr.config"]
    config = KANDINSKY_TINY
    sd = kandinsky_state(config, seed=7)
    path = str(tmp_path_factory.mktemp("kandinsky") / "tiny_bf16.safetensors")
    save_file(sd, path, metadata={config_module.CONFIG_KEY: json.dumps(config)})
    latent = torch.randn(1, 16, 8, 8, generator=torch.Generator().manual_seed(8))
    index = config_module.timestep_index(config["baked_timesteps"], 0.244)

    def velocity(model, dtype, device, options=None):
        x = latent.unsqueeze(2).to(device=device, dtype=dtype)
        return model(x, index, transformer_options=options).squeeze(2).float().cpu()

    return types.SimpleNamespace(loader=bcnodes["models.kandinsky_imagesr.loader"], config_module=config_module,
                                 net=bcnodes["models.kandinsky_imagesr.net"], config=config, sd=sd, latent=latent,
                                 index=index, bf16=path, velocity=velocity)


@pytest.fixture(scope="module")
def bf16(files):
    """The bfloat16 file through the loader: SimpleNamespace(patcher, kept: the same patcher for the path again,
    managed: in ComfyUI's loaded models after load_models_gpu, velocity)."""
    import comfy.model_management as mm
    import torch

    patcher = files.loader.dit(files.bf16)
    kept = files.loader.dit(files.bf16) is patcher
    mm.load_models_gpu([patcher])
    managed = any(lm.model is patcher for lm in mm.current_loaded_models)
    velocity = files.velocity(patcher.model, torch.bfloat16, patcher.load_device)
    return types.SimpleNamespace(patcher=patcher, kept=kept, managed=managed, velocity=velocity)


@pytest.fixture(scope="module")
def int8(files):
    """The INT8 ConvRot export of the same weights: (its path, the state dict with those weights dequantized)."""
    import torch
    from comfy_kitchen.tensor import TensorWiseINT8Layout
    from safetensors.torch import save_file

    marker = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}).encode()),
                          dtype=torch.uint8)
    quantized, dequantized = dict(files.sd), dict(files.sd)
    for i in range(files.config["num_visual_blocks"]):
        for name in KANDINSKY_QUANTIZED:
            key = f"visual_transformer_blocks.{i}.{name}"
            qdata, params = TensorWiseINT8Layout.quantize(files.sd[f"{key}.weight"], is_weight=True, per_channel=True,
                                                          convrot=True, convrot_groupsize=16)
            quantized.update({f"{key}.weight": qdata, f"{key}.weight_scale": params.scale.reshape(-1, 1).float(),
                              f"{key}.comfy_quant": marker.clone()})
            dequantized[f"{key}.weight"] = TensorWiseINT8Layout.dequantize(qdata, params)
    path = files.bf16.replace("tiny_bf16", "tiny_int8_convrot")
    save_file(quantized, path, metadata={files.config_module.CONFIG_KEY: json.dumps(files.config)})
    return path, dequantized


def test_bf16_file_on_the_operations_core_picks_one_patcher_kept_for_the_path_in_comfyui_loaded_models(bf16):
    """disable_weight_init, bfloat16."""
    import comfy.ops
    import torch

    linear = bf16.patcher.model.visual_transformer_blocks[0].self_attention.to_query
    assert type(linear) is comfy.ops.disable_weight_init.Linear
    assert linear.weight.dtype == torch.bfloat16
    assert bf16.kept
    assert bf16.managed


def test_bf16_the_velocity_matches_the_official_forward_in_bfloat16(files, bf16):
    import torch

    assert_close(bf16.velocity, kandinsky_official(files.sd, files.config, files.latent, files.index, torch.bfloat16), 0.02)


def test_float32_the_velocity_matches_the_official_forward_in_float32(files):
    import comfy.ops
    import torch

    full = files.net.KandinskyImageSR(files.config, comfy.ops.manual_cast, dtype=torch.float32).eval().requires_grad_(False)
    full.load_state_dict(files.sd)
    assert_close(files.velocity(full, torch.float32, "cpu"),
          kandinsky_official(files.sd, files.config, files.latent, files.index, torch.float32), 1e-5)


def test_an_attention_override_gets_every_attention_call_in_core_layout_its_output_used(files, bf16):
    """Core's (B, heads, tokens, head_dim) layout."""
    import torch

    calls = []

    def override(func, q, k, v, heads, **kwargs):
        calls.append((tuple(q.shape), heads, kwargs.get("skip_reshape")))
        return func(q, k, v, heads, **kwargs)

    routed = files.velocity(bf16.patcher.model, torch.bfloat16, bf16.patcher.load_device,
                            {"optimized_attention_override": override})
    tokens, head_dim = 16, sum(files.config["axes_dims"])
    assert calls == [((1, 2, tokens, head_dim), 2, True)] * 2
    assert torch.equal(routed, bf16.velocity)


def test_int8_convrot_file_every_block_linear_a_core_quantized_tensor_the_rest_bfloat16(files, int8):
    """ConvRot, group 16."""
    import comfy.model_management as mm
    import torch
    from comfy.quant_ops import QuantizedTensor

    patcher = files.loader.dit(int8[0])
    mm.load_models_gpu([patcher])
    blocks = patcher.model.visual_transformer_blocks
    weights = [blocks[i].get_submodule(name).weight for i in range(len(blocks)) for name in KANDINSKY_QUANTIZED]
    plain = patcher.model.visual_embeddings.in_layer.weight
    assert len(weights) == 12
    assert all(isinstance(w, QuantizedTensor) and w._params.convrot and w._params.convrot_groupsize == 16
               for w in weights), [type(w).__name__ for w in weights]
    assert not isinstance(plain, QuantizedTensor)
    assert plain.dtype == torch.bfloat16


def test_int8_convrot_the_velocity_matches_the_official_forward_on_the_dequantized_weights(files, int8):
    import comfy.model_management as mm
    import torch

    patcher = files.loader.dit(int8[0])
    mm.load_models_gpu([patcher])
    assert_close(files.velocity(patcher.model, torch.bfloat16, patcher.load_device),
          kandinsky_official(int8[1], files.config, files.latent, files.index, torch.bfloat16), 0.05)


def test_a_file_without_the_config_header_loads_with_the_official_config(files, bf16, monkeypatch):
    """The same velocity; the tiny config stands in for the official one."""
    import comfy.model_management as mm
    import torch
    from safetensors.torch import save_file

    bare = files.bf16.replace("tiny_bf16", "tiny_no_header")
    save_file(files.sd, bare)
    monkeypatch.setattr(files.config_module, "OFFICIAL_CONFIG", dict(files.config))
    patcher = files.loader.dit(bare)
    mm.load_models_gpu([patcher])
    assert torch.equal(files.velocity(patcher.model, torch.bfloat16, patcher.load_device), bf16.velocity)


def test_a_file_whose_weights_do_not_fit_is_refused_naming_it(files, monkeypatch):
    from safetensors.torch import save_file

    wrong = files.bf16.replace("tiny_bf16", "tiny_wrong")
    save_file(kandinsky_state({**files.config, "ff_dim": 96}, seed=7), wrong)
    monkeypatch.setattr(files.config_module, "OFFICIAL_CONFIG", dict(files.config))
    with pytest.raises(ValueError) as refused:
        files.loader.dit(wrong)
    assert str(refused.value).startswith("tiny_wrong.safetensors is not a Kandinsky ImageSR 2.0 transformer"), refused.value


def test_unload_drops_the_transformer_and_the_vae_counting_their_bytes(bcnodes, files, center_held):
    import torch

    loader = files.loader
    patcher = loader.dit(files.bf16)
    expected = loader.module_bytes(patcher.model)
    # a VAE the model center holds (core's comfy.sd.VAE): only its first_stage_model is counted
    vae = types.SimpleNamespace(first_stage_model=torch.nn.Linear(4, 4, bias=False))
    bcnodes["models.shared.center"].load(loader.VAE_KIND, "/vae/flux.safetensors", lambda path: vae)
    freed = loader.unload()
    assert freed == {"tiny_bf16.safetensors": expected, "flux.safetensors": 64}
    assert center_held() == {}
    assert loader.unload() == {}
