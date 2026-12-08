"""BC_ScheduledLoraLoader (Scheduled Lora Loader), BC_ScheduledLoraStack (Scheduled Lora Stack)

A LoRA whose strength follows the sampler run in three sigma phases (early / mid / late, with optional ramps between
them), with optional per-block multipliers and a factor on the uncond chunks of a CFG call; ported from ComfyUI-ZQX's
Scheduled LoRA (Bypass) and Scheduled LoRA Stack (Bypass). A scheduled LoRA runs beside the weights on
libs/bypass_lora.py, the engine of Lora Loader (Unmerged): its strength changes inside one sampler run, with no
re-patching between steps, and a quantized weight keeps its values. A LoRA whose three strengths are equal, with no block weights and an
uncond factor of 1, is merged like Lora Loader (Key Fix) (no metadata attached); one at 0 in all three is not read.
The key fix of Lora Loader (Key Fix) runs first; a missing LoRA file, a LoRA the model takes no key of, a patch of
another shape than its weight, or no MODEL on the model input (the node before it gave none) is an error, as in every
LoRA loader of the pack. The stack's LoRAs go
onto one clone of the model connected, in slot order.
"""

from .common import require_input

NONE = "None"  # a stack slot without a LoRA
SLOTS = 4

_SIGMA_TIP = (" A run's first model call prints the LoRA's strength at each step with the step's sigma, which shows "
              "where the boundaries fall in that schedule.")


def _strength(tip):
    return ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01, "tooltip": tip})


def _uncond():
    return ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05, "tooltip":
                      "Multiplies the strength on the uncond half of a CFG call only: a weight-space, first-order form "
                      "of LoRAtorio's CFG re-centring (arXiv 2508.11624, sec. 2.2). No effect at cfg 1, where "
                      "ComfyUI runs no uncond pass."})


def _phases():
    """The phase boundaries, the ramp and the block weights (the stack's LoRAs share them)."""
    return {
        "sigma_early_end": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.001, "round": 0.0001, "tooltip":
                            "Sigma at or above it uses strength_early: the first steps, where the layout and pose are "
                            "set. Must be above sigma_late_start." + _SIGMA_TIP}),
        "sigma_late_start": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.001, "round": 0.0001,
                             "tooltip": "Sigma at or below it uses strength_late: the last steps (texture, detail). "
                             "Between the two, strength_mid." + _SIGMA_TIP}),
        "blend": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.2, "step": 0.005, "tooltip":
                  "The sigma width of a linear ramp centred on each boundary; 0: hard switches. Shrunk so the two "
                  "ramps never overlap or leave [0, 1]."}),
        "block_weights": ("STRING", {"default": "", "multiline": False, "tooltip":
                          "Optional multipliers per block, e.g. '0-19:1, 20-59:0.3, other:1, refiner:1': a numbered "
                          "block range, or a group (other: every layer outside the numbered blocks; refiner: Z-Image's "
                          "refiners). A later entry overrides an earlier one; a layer not named gets 1. Numbered "
                          "blocks are known for Qwen-Image, Z-Image, Krea 2 and Wan. Not empty: the LoRA runs beside "
                          "the weights even at a constant strength."}),
    }


def _apply(patched, lora_name, early, mid, late, uncond_factor, sigma_early_end, sigma_late_start, blend,
           block_weights, node):
    """One LoRA onto `patched`, the node's clone, in place: merged when its strength is constant, else a scheduled
    row beside the weights. The file is found and read only when a strength is not 0."""
    import logging

    import folder_paths

    from ..libs.lora_schedule import three_phase_curve
    from ..pipelines.lora import add_bypass_lora, add_lora

    path = folder_paths.get_full_path_or_raise("loras", lora_name)
    if early == mid == late and not block_weights.strip() and uncond_factor == 1.0:
        add_lora(patched, path, early, node, lora_name, log_clean=True, with_metadata=False)
        logging.info("[BCNodes] %s: %s: a constant strength %g, merged", node, lora_name, early)
        return

    def schedule(sigma, run_sigmas):
        return three_phase_curve(sigma, early, mid, late, sigma_early_end, sigma_late_start, blend)

    add_bypass_lora(patched, path, early, node, lora_name, log_clean=True, with_metadata=False,
                    schedule=None if early == mid == late else schedule, uncond_factor=uncond_factor,
                    block_weights=block_weights)
    logging.info("[BCNodes] %s: %s: early %g (sigma >= %g), mid %g, late %g (sigma <= %g), blend %g%s%s", node,
                 lora_name, early, sigma_early_end, mid, late, sigma_late_start, blend,
                 "" if uncond_factor == 1.0 else f", uncond x{uncond_factor:g}",
                 f"; block weights {block_weights.strip()}" if block_weights.strip() else "")


class ScheduledLoraLoader:
    NODE = "Scheduled Lora Loader"

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"), {"tooltip": "The LoRA file (models/loras)."}),
                "strength_early": _strength("The strength at sigma >= sigma_early_end (the first steps)."),
                "strength_mid": _strength("The strength between the two boundaries."),
                "strength_late": _strength("The strength at sigma <= sigma_late_start (the last steps)."),
                "uncond_factor": _uncond(),
                **_phases(),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "BCNodes/loaders"
    SEARCH_ALIASES = ["BCNodes", "scheduled lora loader", "lora schedule", "sigma lora", "bypass lora", "lora loader"]
    DESCRIPTION = ("A LoRA whose strength changes during the sampler run: strength_early in the first steps (sigma at or "
                   "above sigma_early_end), strength_late in the last (at or below sigma_late_start), strength_mid "
                   "between, with optional ramps, per-block multipliers and a factor on the uncond half of CFG. It "
                   "runs beside the weights, as Lora Loader (Unmerged) does, so it switches inside one run with no "
                   "re-patching. Equal strengths, no block weights and uncond_factor 1: merged like Lora Loader (Key "
                   "Fix).")

    def load(self, model, lora_name, strength_early, strength_mid, strength_late, uncond_factor, sigma_early_end,
             sigma_late_start, blend, block_weights):
        from ..libs.lora_schedule import validate_three_phase

        require_input(model, self.NODE, "model", "MODEL")
        validate_three_phase(sigma_early_end, sigma_late_start, blend, self.NODE)
        if strength_early == strength_mid == strength_late == 0:
            return (model,)
        patched = model.clone()
        _apply(patched, lora_name, strength_early, strength_mid, strength_late, uncond_factor, sigma_early_end,
               sigma_late_start, blend, block_weights, self.NODE)
        return (patched,)


class ScheduledLoraStack:
    NODE = "Scheduled Lora Stack"

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        names = [NONE] + folder_paths.get_filename_list("loras")
        required = {"model": ("MODEL",)}
        for i in range(1, SLOTS + 1):
            required[f"lora_{i}"] = (names, {"default": NONE, "tooltip": "This slot's LoRA (models/loras); None: unused."})
            required[f"strength_early_{i}"] = _strength("The strength at sigma >= sigma_early_end (the first steps).")
            required[f"strength_mid_{i}"] = _strength("The strength between the two boundaries.")
            required[f"strength_late_{i}"] = _strength("The strength at sigma <= sigma_late_start (the last steps).")
            required[f"uncond_factor_{i}"] = _uncond()
        required.update(_phases())
        return {"required": required}

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "BCNodes/loaders"
    SEARCH_ALIASES = ["BCNodes", "scheduled lora stack", "lora schedule", "sigma lora", "bypass lora", "multiple loras"]
    DESCRIPTION = ("Up to four Scheduled Lora Loader LoRAs in one node, sharing the sigma boundaries, the ramp and the "
                   "block weights; all on one copy of the model, in slot order. A slot set to None is unused.")

    def load(self, model, sigma_early_end, sigma_late_start, blend, block_weights, **slots):
        from ..libs.lora_schedule import validate_three_phase

        require_input(model, self.NODE, "model", "MODEL")
        validate_three_phase(sigma_early_end, sigma_late_start, blend, self.NODE)
        patched = None  # one clone of the model connected for every slot, made at the first LoRA
        for i in range(1, SLOTS + 1):
            name = slots[f"lora_{i}"]
            early, mid, late = (slots[f"strength_{phase}_{i}"] for phase in ("early", "mid", "late"))
            if name == NONE or early == mid == late == 0:
                continue
            if patched is None:
                patched = model.clone()
            _apply(patched, name, early, mid, late, slots[f"uncond_factor_{i}"], sigma_early_end, sigma_late_start,
                   blend, block_weights, self.NODE)
        return (model if patched is None else patched,)


NODE_CLASS_MAPPINGS = {
    "BC_ScheduledLoraLoader": ScheduledLoraLoader,
    "BC_ScheduledLoraStack": ScheduledLoraStack,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_ScheduledLoraLoader": "Scheduled Lora Loader",
    "BC_ScheduledLoraStack": "Scheduled Lora Stack",
}
