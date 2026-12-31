"""Krea 2 control LoRAs with an expanded input projection (Patil/Krea-2-depth-controlnet's format), on core's Krea 2
model. Written from the model card and the checkpoint's keys and shapes; the official inference code
(Tanmaypatil123/Krea-2-controlnet) was read for its facts only.

The checkpoint holds a rank-r LoRA on eight linears of every block (blocks.N.attn.{wq,wk,wv,wo,gate},
blocks.N.mlp.{up,gate,down}: A (r, in), B (out, r)) and the whole trained input projection first.weight
(features, 2 x 64), first.bias (features). The model's patch tokens are 64 features (16 latent channels x 2 x 2); the
control image's latent is concatenated to the noisy latent on the channel axis, [noisy, control], so each token is 128
features and first's weight has the image half (:64) and the control half (64:). The official layer is a linear of the
128 features with the trained weight and bias: image half . noisy tokens + control half . control tokens + bias.

Here the block LoRA goes through core's LoRA patches at the loader's strength (the official scale, alpha / rank x
lora_scale with alpha = rank, is lora_scale), and the trained image half and bias replace first's own through core's
"set" patches (the trained image half is not the base model's: the training moved it), merged through
libs/lora_merge.py as every merge of the pack, so the model's weights stay under ComfyUI's model management (offload,
low VRAM, quantized weights, other LoRAs) and merge as a full load merges them. The control half is the one part
a 64-feature first cannot hold: Project, a DIFFUSION_MODEL wrapper, adds control half . control tokens to first's
output inside each model call, through a post_input patch on that call's own options (nothing is left on the model
after the call). The control tokens are the control latent (process_latent_in, as the official encode's normalisation)
patchified by core's own process_img, so they line up with the noisy tokens; reference tokens after them (an edit's)
get no control.

In a step window (Krea 2 Sampler's control_end), the control runs beside the weights on libs/bypass_lora's engine
instead, one scheduled row on at 1 inside the window and at 0 outside: the block LoRA with each key's multiplier the
loader's strength, and first's trained image half and bias as their differences from the model's own (W_t - W_o,
b_t - b_o) beside first, so first is the trained one inside the window and the model's own outside it; Project adds
the control half inside the window only. The model's own is its weight before any patch: core's backup of it when a
loaded clone patched it in place (the clones share the backup; another clone's "set" first may be what is live), the
live weight otherwise.
"""

from dataclasses import dataclass

import torch

from .patched_calls import PatchingWrapper
from .patched_calls import put_on as put_wrapper_on

WRAPPER_KEY = "bcnodes_krea2_control"
CONTROL_KEY = "bcnodes_krea2_control"  # the transformer_options entry set_control sets
TARGETS = ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate", "mlp.up", "mlp.gate", "mlp.down")
PREFIX = "diffusion_model."


@dataclass
class ControlLoRA:
    """A control LoRA read against a model: core's LoRA patches of the blocks by model key, first's trained image
    half and bias, the control half (features, 64)."""
    blocks: dict
    first_weight: torch.Tensor
    first_bias: torch.Tensor
    control_weight: torch.Tensor


@dataclass
class ControlLatent:
    """Krea 2 Control Apply's control: the latent after process_latent_in, as frames (N, 16, h, w), and its strength."""
    latent: torch.Tensor
    strength: float


def _live_shape(model, key):
    import comfy.utils

    try:
        return tuple(comfy.utils.get_attr(model, key).shape)
    except AttributeError:
        return None


def read(state_dict, model, name, node):
    """A control LoRA's state dict checked against the model's live weights (`model`: the BaseModel) -> ControlLoRA.
    Stops with an error, prefixed with the `node` name, naming the file for a key it does not know, a missing first
    projection, a block the model has not or a shape that does not fit."""
    import comfy.lora

    from ...libs.lora_keys import first_names

    def fail(what):
        raise ValueError(f"{node}: {name} {what}")

    if "first.weight" not in state_dict or "first.bias" not in state_dict:
        fail("has no first.weight / first.bias: it is not a Krea 2 control LoRA with an expanded input projection.")
    first = _live_shape(model, PREFIX + "first.weight")
    if first is None:
        fail("does not fit this model: it has no first projection (link a Krea 2 model).")
    weight, bias = state_dict["first.weight"], state_dict["first.bias"]
    features, image = first
    if tuple(weight.shape) != (features, 2 * image) or tuple(bias.shape) != (features,):
        fail(f"has first.weight {tuple(weight.shape)} and first.bias {tuple(bias.shape)}; this model's first is "
             f"{features} x {image}, so a control LoRA for it has {features} x {2 * image} and {features}.")

    lora, to_load, unknown, misfit = {}, {}, [], []
    for key, tensor in state_dict.items():
        if key in ("first.weight", "first.bias"):
            continue
        stem, _, part = key.rpartition(".")
        target = stem.split(".", 2)[-1] if stem.startswith("blocks.") else None
        if part not in ("A", "B") or target not in TARGETS:
            unknown.append(key)
            continue
        model_key = f"{PREFIX}{stem}.weight"
        live = _live_shape(model, model_key)
        other = state_dict.get(f"{stem}.{'B' if part == 'A' else 'A'}")
        if live is None or other is None:
            misfit.append(key)
            continue
        if part == "A":
            rank = tensor.shape[0]
            if tuple(tensor.shape) != (rank, live[1]) or tuple(other.shape) != (live[0], rank):
                misfit.append(stem)
                continue
            # core's LoRA: lora_up (B) @ lora_down (A); no alpha, so the scale is the strength alone
            lora[f"{stem}.lora_up.weight"], lora[f"{stem}.lora_down.weight"] = other, tensor
            to_load[stem] = model_key
    if unknown:
        fail(f"has keys a Krea 2 control LoRA does not: {first_names(unknown)}.")
    if misfit:
        fail(f"does not fit this model at {first_names(sorted(set(misfit)))} (a block it has not, a missing A or B, "
             "or another size): link the Krea 2 model it was trained for.")
    blocks = comfy.lora.load_lora(lora, to_load)
    return ControlLoRA(blocks, weight[:, :image].contiguous(), bias.contiguous(), weight[:, image:].contiguous())


def attach(patcher, path, name, strength, node, window=None):
    """The control LoRA file at `path` (`name` in messages) on `patcher`, a clone the node made, in place: the block
    LoRA at `strength` (none at 0), the trained first's image half and bias as core "set" patches, the Project wrapper.
    With a `window` (libs/step_window.Window) all of it only in the window's steps: the block LoRA and first's
    differences as one scheduled bypass row. A model that already has a control LoRA stops with an error prefixed with
    the `node` name."""
    import comfy.utils

    present = on_model(patcher)
    if present is not None:
        raise ValueError(f"{node}: the model already has the control LoRA {present.name}; one control LoRA per model.")
    lora = read(comfy.utils.load_torch_file(path, safe_load=True), patcher.model, name, node)
    if window is None:
        from ...libs.lora_merge import merge

        if strength != 0:
            merge(patcher, lora.blocks, strength, node, name)
        merge(patcher, {PREFIX + "first.weight": ("set", (lora.first_weight,)),
                        PREFIX + "first.bias": ("set", (lora.first_bias,))}, 1.0, node, name)
    else:
        from ...libs.bypass_lora import Row, add_bypass

        first = {PREFIX + "first." + part: ("diff", (trained.float() - _own(patcher, "first." + part),))
                 for part, trained in (("weight", lora.first_weight), ("bias", lora.first_bias))}
        blocks = lora.blocks if strength != 0 else {}
        add_bypass(patcher, {**blocks, **first}, Row(node, name, 1.0, window.strength(1.0)),
                   {(key[0] if isinstance(key, tuple) else key): strength for key in blocks})
    put_wrapper_on(patcher, WRAPPER_KEY, Project(lora.control_weight, name, window))


def _own(patcher, key):
    """The model's own diffusion_model.`key` in float32 on the CPU, dequantized when it is a quantized tensor: core's
    backup of it when a loaded clone patched it in place (as core's get_key_patches reads it), the live weight
    otherwise."""
    import comfy.utils

    backup = patcher.backup.get(PREFIX + key)
    tensor = (comfy.utils.get_attr(patcher.model, PREFIX + key) if backup is None else backup.weight).data
    tensor = tensor.dequantize() if hasattr(tensor, "dequantize") else tensor
    return tensor.float().cpu()


def set_control(patcher, control_latent, strength):
    """The control latent (a LATENT dict from the image encode) and its strength on `patcher`, a clone the node made,
    in place: the latent normalised by the model's process_latent_in, stored as frames in its transformer_options."""
    samples = control_latent["samples"].float()
    # Krea 2's latent format (Wan 2.1's) normalises a 5-D latent: an image latent as one frame
    latent = patcher.model.process_latent_in(samples if samples.ndim == 5 else samples.unsqueeze(2))
    frames = latent.movedim(2, 1).reshape(-1, latent.shape[1], *latent.shape[-2:])
    patcher.model_options["transformer_options"][CONTROL_KEY] = ControlLatent(frames, strength)


def on_model(patcher):
    """The Project wrapper a Krea 2 Control LoRA Loader put on this model, or None."""
    from comfy.patcher_extension import WrappersMP

    found = patcher.get_wrappers(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    return found[-1] if found else None


def control_tokens(dit, x, latent):
    """The control latent as the call's control tokens (frames, L, 64): frames of a 5-D x, the control's frames
    repeated to them (the cond and uncond halves of a batch get the same), patchified by core's process_img."""
    import comfy.utils

    frames = x.shape[0] * (x.shape[2] if x.ndim == 5 else 1)
    height, width = x.shape[-2:]
    if tuple(latent.shape[-2:]) != (height, width):
        raise ValueError(f"Krea 2 Control: the control latent is {latent.shape[-1]}x{latent.shape[-2]}, the model "
                         f"is sampling a {width}x{height} latent. Encode the control image with Krea 2 Control Image "
                         "Encode for the latent being sampled.")
    if frames % latent.shape[0]:
        raise ValueError(f"Krea 2 Control: {latent.shape[0]} control images for {frames} latents; give one control "
                         "image, or one per latent of the batch.")
    control = comfy.utils.repeat_to_batch_size(latent.to(x.device, x.dtype), frames)
    return dit.process_img(control)[0]


class Project(PatchingWrapper):
    """The DIFFUSION_MODEL wrapper: (executor, x, timesteps, context, attention_mask, ref_latents, transformer_options,
    **kwargs), as SingleStreamDiT.forward. Adds strength x control half . control tokens to first's output for the
    noisy tokens through a post_input patch, the first of the call's own; a call without a control latent stops. With
    a `window` (libs/step_window.Window), a call outside its steps runs as it is."""

    def __init__(self, control_weight, name, window=None):
        self.control_weight = control_weight
        self.name = name
        self.window = window

    def adds_patches(self, ref_latents, transformer_options):
        if self.window is None:
            return True
        from ...libs.step_window import call_sigmas

        return self.window.on(*call_sigmas(transformer_options))

    def __call__(self, executor, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={},
                 **kwargs):
        if not self.adds_patches(ref_latents, transformer_options):
            return executor(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)
        control = transformer_options.get(CONTROL_KEY)
        if control is None:
            raise ValueError(f"Krea 2 Control LoRA {self.name}: no control latent. Add Krea 2 Control Apply after the "
                             "loader, with the control image's latent from Krea 2 Control Image Encode.")
        tokens = control_tokens(executor.class_obj, x, control.latent)
        weight = self.control_weight.to(tokens.device, tokens.dtype).t()
        noisy = tokens.shape[1]

        def add(args):
            img = args["img"]
            t, w = tokens.to(img.dtype), weight.to(img.dtype)
            for i in range(img.shape[0]):
                img[i, :noisy].addmm_(t[i], w, alpha=control.strength)
            return args

        patches = transformer_options.get("patches", {})
        options = {**transformer_options, "patches": {**patches, "post_input": [add, *patches.get("post_input", [])]}}
        return executor(x, timesteps, context, attention_mask, ref_latents, options, **kwargs)
