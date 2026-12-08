"""A LoRA file added to a MODEL (no CLIP) after the keys core would leave out are renamed
(libs/lora_keys.py). The LoRA goes through core's format conversion first, so the renames see the
keys core's loader sees. Two ways in, each adding onto a clone the node made, in place:

- `add_lora`: what core's own loader (`load_lora_for_models`) does to the clone it makes, which
  merges every patch into its weight, through libs/lora_merge.py (merged in every load mode as core's
  full load merges it: dynamic VRAM's precision; a patch on a parameter of a module with child layers,
  such as Wan's modulation, ComfyUI 0.47.0's load leaves out, with a console line); Lora
  Loader (Key Fix) and each row of Power Lora Loader. Its two steps, `lora_patches` (the file read
  once) and `put_patches`, put one file on two clones of one model (Krea 2 Sampler's sampling model
  and its model output);
- `add_bypass_lora`: every adapter on a module's weight, and every difference of a Linear or conv
  layer, runs beside it instead (libs/bypass_lora.py), so a quantized weight is never requantized
  with the LoRA in it; any other patch is merged (libs/lora_merge.py) and named in the console line.
  Lora Loader (Unmerged) and each row of Power Lora Loader (Unmerged). With a schedule, an uncond
  factor or block weights (Scheduled Lora Loader) its strength can change between model calls and per
  block (libs/lora_schedule.py). A DoRA file is an error: bypass mode has no weight to take its
  magnitude from.

A LoRA none of whose keys the model takes (a LoRA for another model) stops the node with an error
(`_checked`): applied, it would change nothing. So does a LoRA with any patch of another shape than
the weight it goes on (libs/lora_fit.py: a LoRA for another model whose layer names this one
shares), before anything is applied: core would add it scrambled or leave it out with a console line,
and bypass mode would stop in the sampler. A LoRA some of whose keys the model does not take is
applied with the warning the key fix prints.

A node makes one clone of the model connected and adds every LoRA it applies onto it, in row
order: the MODEL it returns is one clone below the model ComfyUI keeps alive. ComfyUI's record of a
loaded model (model_management.LoadedModel) follows a freed clone to its parent only while that
parent lives; a clone per row would chain temporary clones the garbage collector can free together.

ComfyUI is imported inside the functions.
"""

import logging

from ..libs.lora_fit import misfits
from ..libs.lora_keys import first_names, fix_keys


def _fixed_lora(model, path, node, lora_name, log_clean):
    """The LoRA file at `path` through core's format conversion and the key fix, with its metadata
    and the model's key map: (lora, metadata, key_map). With nothing to rename, `lora` holds the
    keys and tensors a plain core load hands core's loader.

    One console line, `[BCNodes] <node>: <lora_name>: ...`, says how many keys were renamed and how
    many still match no module of the model (a warning naming the first five when there are any);
    with `log_clean` False it is printed only when a key was renamed or matches no module."""
    import comfy.lora
    import comfy.lora_convert
    import comfy.utils

    lora, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    lora = comfy.lora_convert.convert_lora(lora)
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    fix = fix_keys(lora.keys(), key_map)
    lora = {fix.renamed.get(k, k): v for k, v in lora.items()}
    if log_clean or fix.renamed or fix.unmapped:
        line = (f"[BCNodes] {node}: {lora_name}: {len(lora)} keys, {len(fix.renamed)} renamed "
                f"({fix.modulation} .diff_m -> .modulation.diff, {fix.prefixed} given the diffusion_model. prefix), "
                f"{len(fix.unmapped)} match no module of this model")
        if fix.unmapped:
            logging.warning("%s and are not applied: %s", line, first_names(fix.unmapped))
        else:
            logging.info(line)
    return lora, metadata, key_map


def _checked(patches, lora, model, node, lora_name):
    """`patches` (core's load_lora of `lora` for `model`, the ModelPatcher), or an error when the model takes none of
    the LoRA's keys, or when any patch has another shape than the weight it goes on (libs/lora_fit.misfits), naming the
    first five."""
    if not patches:
        raise ValueError(f"{node}: {lora_name} changes nothing in this model: none of its {len(lora)} keys matches a "
                         "layer of it. It is a LoRA for another model (or in a key format ComfyUI does not read): pick "
                         "the LoRA made for this model, or remove it.")
    wrong = misfits(model.model, patches)
    if wrong:
        shown = first_names([f"{key} {_size(shape)} on {_size(target)}" for key, shape, target in wrong])
        raise ValueError(f"{node}: {lora_name} does not fit this model: {len(wrong)} of its {len(patches)} patches have "
                         f"another shape than the weight they go on ({shown}). It is a LoRA for another model whose "
                         "layer names this one shares: pick the LoRA made for this model, or remove it.")
    return patches


def _size(shape):
    return "x".join(str(n) for n in shape)


def add_lora(model, path, strength, node, lora_name, *, log_clean, with_metadata):
    """The LoRA file at `path` added at `strength` onto `model`, a ModelPatcher clone the node made,
    in place, after the key fix's console line (`_fixed_lora`): the model half of core's loader
    (comfy.sd.load_lora_for_models) on that clone, its conversion, core's load_lora with the model's
    key map (model_lora_keys_unet, `_fixed_lora`'s), the patches added at `strength` (`put_patches`)
    and core's "NOT LOADED" line for each patch no weight took. `with_metadata` attaches the file's
    metadata as core does (core's Get IC-LoRA Parameters reads it there); the patches do not depend on
    it."""
    patches, metadata = lora_patches(model, path, node, lora_name, log_clean=log_clean)
    if with_metadata and metadata:
        model.set_attachments("lora_metadata", metadata)
    put_patches(model, patches, strength, node, lora_name)


def lora_patches(model, path, node, lora_name, *, log_clean):
    """(patches, metadata) of the LoRA file at `path` for `model`'s key map, after the key fix's console line: add_lora's
    read, for put_patches on one or more clones of one model (the file read once)."""
    import comfy.lora
    import comfy.lora_convert

    lora, metadata, key_map = _fixed_lora(model, path, node, lora_name, log_clean)
    patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(lora), key_map)
    return _checked(patches, lora, model, node, lora_name), metadata


def put_patches(model, patches, strength, node, lora_name):
    """`patches` (from lora_patches) added at `strength` onto `model`, a clone the node made, in place, as core's
    add_patches adds them but merged in every load mode as core's full load merges them (libs/lora_merge.merge;
    `node` and `lora_name` name its console line), with core's "NOT LOADED" line for each patch no weight took."""
    from ..libs.lora_merge import merge

    applied = set(merge(model, patches, strength, node, lora_name))
    for key in patches:
        if key not in applied:
            logging.warning("NOT LOADED {}".format(key))


def add_bypass_lora(model, path, strength, node, lora_name, *, log_clean, with_metadata, schedule=None,
                    uncond_factor=1.0, block_weights=""):
    """The LoRA file at `path` added at `strength` onto `model`, a ModelPatcher clone the node made,
    in place: every adapter on a module's weight, and every .diff / .diff_b of a Linear or conv layer,
    beside it, a slice of a fused weight included, on top of the bypass adapters already on the model
    (earlier rows, earlier loaders); every other patch merged (libs/bypass_lora.add_bypass). `log_clean`
    and `with_metadata` as in `add_lora`. `schedule` (sigma, the run's sigmas -> strength) and
    `uncond_factor` make it a scheduled row (libs/bypass_lora.Row: any patch that cannot run beside a
    layer an error); `block_weights` (libs/lora_schedule's spec) multiplies each key's strength by its
    block's weight, and a spec naming blocks when no key of the LoRA is in a numbered block is an
    error. A DoRA file (.dora_scale keys) is an error before anything is applied: bypass mode has no
    weight to take the magnitude from.

    After the key fix's line, one more: how many patches run beside their layers (how many of them on a
    slice) and how many are merged, naming the first five merged; a warning naming the first five keys
    applied neither way when there are any. With `log_clean` False it is printed only when a patch is
    merged or applied neither way."""
    import comfy.lora

    from ..libs.bypass_lora import Row, add_bypass

    lora, metadata, key_map = _fixed_lora(model, path, node, lora_name, log_clean)
    dora = sum(k.endswith(".dora_scale") for k in lora)
    if dora:
        raise ValueError(f"{node}: {lora_name} is a DoRA ({dora} modules carry a magnitude, .dora_scale), which bypass "
                         "mode cannot apply: it has no weight to take the magnitude from. Load it with a loader that "
                         "merges it: Lora Loader (Key Fix), Power Lora Loader, or Scheduled Lora Loader at a constant "
                         "strength.")
    patches = _checked(comfy.lora.load_lora(lora, key_map), lora, model, node, lora_name)
    weights = _block_weights(patches, block_weights, node, lora_name)
    applied = add_bypass(model, patches, Row(node, lora_name, strength, schedule, uncond_factor), weights)
    if with_metadata and metadata:
        model.set_attachments("lora_metadata", metadata)
    line = (f"[BCNodes] {node}: {lora_name}: {applied.bypass} patches beside their layers "
            f"({applied.sliced} on a slice of a fused weight), {len(applied.merged)} merged")
    if applied.merged:
        line += f" (not on a Linear or conv layer): {first_names([str(k) for k in applied.merged])}"
    if applied.missed:
        logging.warning("%s; %d not applied: %s", line, len(applied.missed), first_names([str(k) for k in applied.missed]))
    elif log_clean or applied.merged:
        logging.info(line)


def _block_weights(patches, spec, node, lora_name):
    """{weight key: block multiplier} of `patches` under a block-weight spec ({} for an empty one)."""
    from ..libs.lora_schedule import block_of_key, block_weight, parse_block_weights

    blocks, groups = parse_block_weights(spec, node)
    if not blocks and not groups:
        return {}
    keys = [key[0] if isinstance(key, tuple) else key for key in patches]
    if blocks and all(block_of_key(key)[0] is None for key in keys):
        raise ValueError(f"{node}: block_weights names blocks, but no key of {lora_name} is in a numbered block of a "
                         "layout it knows (Qwen-Image transformer_blocks.N, Z-Image layers.N, Krea 2 / Wan blocks.N): "
                         "use the groups (other, refiner) or clear block_weights.")
    return {key: block_weight(key, blocks, groups) for key in keys}
