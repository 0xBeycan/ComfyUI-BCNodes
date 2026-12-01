"""Kandinsky ImageSR 2.0's transformer: the official KandinskyImageSRBakedTransformer3DModel and its
KandinskyImageSRBakedBlock (kandinskylab/kandinsky-image-sr, src/kandinsky_image_sr/baked_transformer.py, MIT) with
baked modulation, built on ComfyUI core's Kandinsky 5 layers (comfy/ldm/kandinsky5/model.py: VisualEmbeddings,
SelfAttention, FeedForward, OutLayer) and the operations the loader picks, so a file's int8 layers load as core
QuantizedTensors and ComfyUI's model management moves the weights. The state dict keys are the official file's.

The text-free model has no text or time encoders and no cross-attention: their zero-text outputs are baked per
timestep into tables, one row per baked timestep. Per block, visual_modulation_table (bfloat16) holds the AdaLN
shift / scale / gate of self-attention then feed-forward, and xattn_bias_table (float32) the cross-attention's
output for empty text, added to the residual stream; time_embed_table (float32) feeds the output layer.

The forward is the official one under bfloat16 CUDA autocast (the official model refuses anything else), written
out with the residual stream in the input's dtype (bfloat16 in use): the norms, the AdaLN math and the residual
sums in float32, rounded back to the stream's dtype after each, as the official .float() ... .type_as(x) does;
query / key RMSNorm in float32; RoPE in float32 (core's apply_rope1, the official rotation); projections,
attention and the feed-forward in the stream's dtype; the output layer's modulation linear in the stream's dtype
too (autocast casts its float32 weight and input to bfloat16). Core modules are imported inside the functions
that use them.
"""

import math

import torch
import torch.nn.functional as F


def _row(table, index, device):
    """Row `index` of a baked table as (1, 1, width) on `device` (a table may stay on the CPU when ComfyUI loads the
    model partly)."""
    return table[index:index + 1].to(device).unsqueeze(1)


def _modulate(norm, x, shift, scale):
    """AdaLN in float32, back in x's dtype."""
    return (norm(x.float()) * (scale.float() + 1.0) + shift.float()).to(x.dtype)


def _gate(x, out, gate):
    """The gated residual sum in float32, back in x's dtype."""
    return (x.float() + gate.float() * out.float()).to(x.dtype)


def _rms_norm(layer, x):
    """Query / key RMSNorm in float32 (its weight cast through core, whatever the model management did with it), back
    in x's dtype."""
    from comfy.ops import CastBiasWeightContext

    with CastBiasWeightContext(layer, device=x.device, dtype=torch.float32, bias_dtype=torch.float32,
                               offloadable=True) as (weight, _bias):
        return F.rms_norm(x.float(), layer.normalized_shape, weight, layer.eps).to(x.dtype)


def _self_attention(module, x, freqs, transformer_options):
    """Kandinsky5AttnProcessor without text: q / k RMSNorm and RoPE, attention through core (its optimized attention,
    or the override transformer_options carries), the output projection."""
    from comfy.ldm.flux.math import apply_rope1
    from comfy.ldm.kandinsky5.model import attention

    heads = (*x.shape[:-1], module.num_heads, -1)
    query = apply_rope1(_rms_norm(module.query_norm, module.to_query(x).view(heads)), freqs)
    key = apply_rope1(_rms_norm(module.key_norm, module.to_key(x).view(heads)), freqs)
    value = module.to_value(x).view(heads)
    return module.out_layer(attention(query, key, value, module.num_heads, transformer_options=transformer_options))


def rope(grid, axes_dims, device):
    """The official Kandinsky5RoPE3D at positions 0.. of each axis of `grid` (latent frames, rows, columns in
    patches; the bundle's scale_factor is 1): per axis outer(position, exp(-ln(10000) k / (d / 2))) in float32, built
    on the CPU as its buffers are, cos / sin on `device`; as (1, tokens, 1, head_dim / 2, 2, 2) rotation matrices
    [[cos, -sin], [sin, cos]], the layout core's apply_rope1 takes."""
    frames, rows, cols = grid
    args = []
    for count, dim in zip(grid, axes_dims):
        half = dim // 2
        freq = torch.exp(-math.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / half)
        args.append(torch.outer(torch.arange(count, dtype=torch.float32), freq))
    grid_args = torch.cat([args[0].view(frames, 1, 1, -1).expand(frames, rows, cols, -1),
                           args[1].view(1, rows, 1, -1).expand(frames, rows, cols, -1),
                           args[2].view(1, 1, cols, -1).expand(frames, rows, cols, -1)], dim=-1).to(device)
    cos, sin = torch.cos(grid_args), torch.sin(grid_args)
    return torch.stack([cos, -sin, sin, cos], dim=-1).view(1, frames * rows * cols, 1, -1, 2, 2)


class BakedBlock(torch.nn.Module):
    """KandinskyImageSRBakedBlock with baked visual modulation: AdaLN self-attention, the baked cross-attention
    output, AdaLN feed-forward."""

    def __init__(self, model_dim, ff_dim, head_dim, num_timesteps, operation_settings):
        super().__init__()
        from comfy.ldm.kandinsky5.model import FeedForward, SelfAttention

        operations, device, dtype = (operation_settings[key] for key in ("operations", "device", "dtype"))
        self.register_buffer("visual_modulation_table",
                             torch.empty(num_timesteps, 6 * model_dim, device=device, dtype=torch.bfloat16))
        self.self_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=device, dtype=dtype)
        self.self_attention = SelfAttention(model_dim, head_dim, operation_settings=operation_settings)
        self.feed_forward_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=device, dtype=dtype)
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings=operation_settings)
        self.register_buffer("xattn_bias_table", torch.empty(num_timesteps, model_dim, device=device, dtype=torch.float32))

    def forward(self, x, index, freqs, transformer_options):
        attention_params, ff_params = _row(self.visual_modulation_table, index, x.device).chunk(2, dim=-1)
        shift, scale, gate = attention_params.chunk(3, dim=-1)
        out = _self_attention(self.self_attention, _modulate(self.self_attention_norm, x, shift, scale), freqs,
                              transformer_options)
        x = _gate(x, out, gate)
        x = (x.float() + _row(self.xattn_bias_table, index, x.device)).to(x.dtype)
        shift, scale, gate = ff_params.chunk(3, dim=-1)
        out = self.feed_forward(_modulate(self.feed_forward_norm, x, shift, scale))
        return _gate(x, out, gate)


class KandinskyImageSR(torch.nn.Module):
    """The baked Kandinsky ImageSR transformer of `config` (models/kandinsky_imagesr/config.py: the file's
    transformer config). One call takes one latent tile of baked_latent_size and one baked timestep row."""

    def __init__(self, config, operations, device=None, dtype=None):
        super().__init__()
        from comfy.ldm.kandinsky5.model import OutLayer, VisualEmbeddings

        settings = {"operations": operations, "device": device, "dtype": dtype}
        self.patch_size = tuple(config["patch_size"])
        self.axes_dims = tuple(config["axes_dims"])
        self.baked_timesteps = tuple(float(t) for t in config["baked_timesteps"])
        self.baked_latent_size = int(config["baked_latent_size"])
        model_dim, time_dim = config["model_dim"], config["time_dim"]
        self.visual_embeddings = VisualEmbeddings(config["in_visual_dim"] * math.prod(self.patch_size), model_dim,
                                                  self.patch_size, operation_settings=settings)
        self.visual_transformer_blocks = torch.nn.ModuleList([
            BakedBlock(model_dim, config["ff_dim"], sum(self.axes_dims), len(self.baked_timesteps), settings)
            for _ in range(config["num_visual_blocks"])])
        self.out_layer = OutLayer(model_dim, time_dim, config["out_visual_dim"], self.patch_size,
                                  operation_settings=settings)
        self.register_buffer("time_embed_table",
                             torch.empty(len(self.baked_timesteps), time_dim, device=device, dtype=torch.float32))

    def forward(self, x, index, transformer_options=None):
        """x: one latent tile (1, channels, frames, baked_latent_size, baked_latent_size) in the dtype the transformer
        runs in (bfloat16 in use); index: the baked timestep's row (config.timestep_index); transformer_options: core's
        (an attention override). -> the velocity, x's shape and dtype."""
        size = self.baked_latent_size
        if tuple(x.shape[-2:]) != (size, size):
            raise ValueError(f"the baked transformer takes {size}x{size} latents, got {tuple(x.shape[-2:])}")
        options = transformer_options or {}
        visual = self.visual_embeddings(x)  # (B, frames, rows, columns, model_dim) in patches
        grid = tuple(visual.shape[1:4])
        freqs = rope(grid, self.axes_dims, x.device)
        visual = visual.flatten(1, 3)
        for block in self.visual_transformer_blocks:
            visual = block(visual, index, freqs, options)
        return self._out(visual, _row(self.time_embed_table, index, x.device)[:, 0], grid)

    def _out(self, x, time_embed, grid):
        """Kandinsky5OutLayer: the modulation linear on SiLU(time_embed) in x's dtype, AdaLN in float32, the
        projection, the patches back to (B, channels, frames, rows, columns) as core's OutLayer lays them out."""
        layer = self.out_layer
        shift, scale = layer.modulation.out_layer(F.silu(time_embed).to(x.dtype)).unsqueeze(1).chunk(2, dim=-1)
        x = layer.out_layer(_modulate(layer.norm, x, shift, scale))
        pt, ph, pw = self.patch_size
        x = x.view(x.shape[0], *grid, -1, pt, ph, pw)
        return x.permute(0, 4, 1, 5, 2, 6, 3, 7).flatten(2, 3).flatten(3, 4).flatten(4, 5)
