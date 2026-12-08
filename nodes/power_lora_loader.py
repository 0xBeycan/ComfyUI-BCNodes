"""BC_PowerLoraLoader (Power Lora Loader), BC_UnmergedPowerLoraLoader (Power Lora Loader (Unmerged))

A MODEL in, any number of LoRA rows, a MODEL out. Each row is
{"on": bool, "lora": file name, "strength": float}; the rows are edited on
the node (web/js/power_lora_loader.js) and arrive as inputs lora_N through
the flexible optional mapping, in row order (the prompt keeps the widget
order and the numbers may have gaps). There is no CLIP in or out: LoRAs are
applied to the model only, each through pipelines/lora.py, the path of Lora
Loader (Key Fix): the keys core's loader would leave out are renamed first.
Every row goes onto one clone of the model connected, in row order. A
console line names a row's LoRA only when a key was renamed or matches no
module of the model. Unlike Lora Loader (Key Fix), the node attaches no LoRA
metadata to the model, as it never did: core's Get IC-LoRA Parameters reads
that attachment, and a row's file would replace what an earlier loader set.
No MODEL on the model input stops the node, rows or not: it runs only when
its MODEL output is used, and None there fails the next node. A row that is
on, at a strength other than 0, with a LoRA picked ("None" is the row's empty
pick) stops the node when its file is not in the loras folder, and so does a
LoRA none of whose keys this model takes, or with a patch of another shape than
the weight it goes on (pipelines/lora.py). A saved name no
longer at its path is looked up by its name without the extension or below a
subfolder: one such file is used, with a console line naming it; several stop
the node.

Power Lora Loader (Unmerged): the same rows (the same frontend), each applied
in bypass mode as Lora Loader (Unmerged) applies its LoRA
(pipelines/lora.add_bypass_lora): the adapters run beside the weights, so a
quantized weight is never requantized with a LoRA merged into it, and the rows'
adapters may share a layer.
"""

import logging
import re

from .common import ANY, FlexibleOptionalInputType, require_input

_ROW = re.compile(r"^lora_(\d+)$")
NONE = "None"  # a row's empty pick (web/js/power_lora_loader.js)


def _lora_path(name, node):
    """Full path of a LoRA by its listed name; else of the one listed file the name gives without its extension or
    below a subfolder, with a console line naming it; None when no file has it. Several such files stop `node`."""
    import folder_paths

    path = folder_paths.get_full_path("loras", name)
    if path is not None:
        return path
    matches = [candidate for candidate in folder_paths.get_filename_list("loras")
               if candidate == name or candidate.rsplit(".", 1)[0] == name or candidate.endswith("/" + name)]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"{node}: LoRA {name} is not in the loras folder at that path, and {len(matches)} files match "
                         f"it: {', '.join(matches)}. Pick the one you mean in the row.")
    logging.info("[BCNodes] %s: LoRA %s is not in the loras folder at that path; using %s", node, name, matches[0])
    return folder_paths.get_full_path("loras", matches[0])


class PowerLoraLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": FlexibleOptionalInputType(ANY, {"model": ("MODEL",)}),
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("MODEL",)
    FUNCTION = "load_loras"
    CATEGORY = "BCNodes/loaders"
    SEARCH_ALIASES = ['BCNodes', 'power lora loader', 'lora loader', 'multiple loras']
    LOG_NAME = "Power Lora Loader"  # the node in its console lines

    def load_loras(self, model=None, **kwargs):
        model = require_input(model, self.LOG_NAME, "model", "MODEL")
        rows = [v for k, v in kwargs.items() if _ROW.match(k) and isinstance(v, dict)]
        patched = None  # one clone of the model connected for every row (pipelines/lora.py), made at the first LoRA
        for row in rows:
            if not row.get("on") or row.get("lora") in (None, "", NONE):
                continue
            strength = float(row.get("strength", 1.0))
            if strength == 0:
                continue
            path = _lora_path(row["lora"], self.LOG_NAME)
            if path is None:
                raise ValueError(f"{self.LOG_NAME}: LoRA not found in the loras folder: {row['lora']}. Put the file "
                                 "there and refresh (R), pick another LoRA in the row, or turn the row off.")
            if patched is None:
                patched = model.clone()
            self._apply(patched, path, strength, row["lora"])
        return (model if patched is None else patched,)

    def _apply(self, model, path, strength, lora_name):
        """Adds one row's LoRA onto `model`, the node's clone, in place."""
        from ..pipelines.lora import add_lora

        add_lora(model, path, strength, self.LOG_NAME, lora_name, log_clean=False, with_metadata=False)


class UnmergedPowerLoraLoader(PowerLoraLoader):
    SEARCH_ALIASES = ['BCNodes', 'unmerged power lora loader', 'power lora loader', 'bypass lora', 'nvfp4 lora',
                      'int8 lora', 'mxfp8 lora', 'fp8 lora', 'multiple loras']
    LOG_NAME = "Power Lora Loader (Unmerged)"
    DESCRIPTION = ("Power Lora Loader for quantized models (NVFP4, MXFP8, INT8, FP8): each row's LoRA runs beside the "
                   "layers instead of being merged into them, as Lora Loader (Unmerged) applies its LoRA, so no LoRA is "
                   "requantized into the model's coarse grid. Rows may share a layer, and keys on a slice of a fused "
                   "layer (Z-Image's to_q / to_k / to_v) add to their slice only.")

    def _apply(self, model, path, strength, lora_name):
        from ..pipelines.lora import add_bypass_lora

        add_bypass_lora(model, path, strength, self.LOG_NAME, lora_name, log_clean=False, with_metadata=False)


NODE_CLASS_MAPPINGS = {
    "BC_PowerLoraLoader": PowerLoraLoader,
    "BC_UnmergedPowerLoraLoader": UnmergedPowerLoraLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_PowerLoraLoader": "Power Lora Loader",
    "BC_UnmergedPowerLoraLoader": "Power Lora Loader (Unmerged)",
}
