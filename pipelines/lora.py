"""A LoRA file applied to a MODEL (no CLIP) after the keys core would leave out are renamed
(libs/lora_keys.py). The LoRA goes through core's format conversion first, so the renames see the
keys core's loader sees. Two ways in:

- `apply_lora`: core's own loader (`load_lora_for_models`), which merges every patch into its
  weight; Lora Loader (Key Fix) and each row of Power Lora Loader;
- `apply_bypass_lora`: every adapter on a module's weight runs beside the weight instead
  (libs/bypass_lora.py), so a quantized weight is never requantized with the LoRA in it; Quantized
  Lora Loader and each row of Quantized Power Lora Loader.

ComfyUI is imported inside the functions.
"""

import logging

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


def apply_lora(model, path, strength, node, lora_name, *, log_clean, with_metadata):
    """`model` (a ModelPatcher) patched with the LoRA file at `path` at `strength` through core's
    loader, with the key fix's console line (`_fixed_lora`). `with_metadata` hands the file's
    metadata to core, which attaches it to the patched model (core's Get IC-LoRA Parameters reads it
    there); the patches do not depend on it."""
    import comfy.sd

    lora, metadata, _ = _fixed_lora(model, path, node, lora_name, log_clean)
    model, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0,
                                             lora_metadata=metadata if with_metadata else None)
    return model


def apply_bypass_lora(model, path, strength, node, lora_name, *, log_clean, with_metadata):
    """`model` (a ModelPatcher) cloned and given the LoRA file at `path` at `strength`: every adapter
    on a module's weight beside the weight, a slice of a fused weight included, on top of the bypass
    adapters earlier loaders put on the model; every other patch merged as core merges it
    (libs/bypass_lora.add_bypass). `log_clean` and `with_metadata` as in `apply_lora`.

    After the key fix's line, one more: how many adapters run beside their weights (how many of them
    on a slice) and how many patches are merged; a warning naming the first five keys applied
    neither way when there are any, with `log_clean` False printed only then. A DoRA file gets a
    warning of its own: bypass mode has no weight to take the magnitude from, so those modules get
    the plain LoRA."""
    import comfy.lora

    from ..libs.bypass_lora import add_bypass

    lora, metadata, key_map = _fixed_lora(model, path, node, lora_name, log_clean)
    patches = comfy.lora.load_lora(lora, key_map)
    model = model.clone()
    applied = add_bypass(model, patches, strength)
    if with_metadata and metadata:
        model.set_attachments("lora_metadata", metadata)
    line = (f"[BCNodes] {node}: {lora_name}: {applied.bypass} adapters beside their weights "
            f"({applied.sliced} on a slice of a fused weight), {applied.merged} patches merged")
    if applied.missed:
        logging.warning("%s, %d not applied: %s", line, len(applied.missed), first_names([str(k) for k in applied.missed]))
    elif log_clean:
        logging.info(line)
    dora = sum(k.endswith(".dora_scale") for k in lora)
    if dora:
        logging.warning("[BCNodes] %s: %s: %d modules carry a DoRA magnitude (.dora_scale), which bypass mode leaves out: "
                        "they get the plain LoRA", node, lora_name, dora)
    return model
