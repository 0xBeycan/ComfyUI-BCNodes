"""BC_LoraLoaderKeyFix (Lora Loader (Key Fix)), BC_QuantizedLoraLoader (Quantized Lora Loader)

Lora Loader (Key Fix): MODEL + one LoRA file -> MODEL, applied as core's own loader applies it
(the model half of `load_lora_for_models`, no CLIP) after the keys core would leave out are renamed
(libs/lora_keys.py: lightx2v's `.diff_m` modulation differences, PEFT keys without the
`diffusion_model.` prefix or with PEFT's `base_model.model.` in its place), by pipelines/lora.py,
the path Power Lora Loader's rows take too. The LoRA goes through core's format conversion first,
so the renames see the keys core's loader sees.
One console line says how many keys were renamed and how many still match no module of the model.

Quantized Lora Loader: the same surface and key fix, but every adapter on a module's weight runs
beside the weight in bypass mode (pipelines/lora.add_bypass_lora), so a quantized weight (NVFP4,
MXFP8, INT8) is never requantized with the LoRA merged into it; adapters on a slice of a fused
weight (Z-Image's to_q / to_k / to_v on attention.qkv) are applied to their slice.
"""


class LoraLoaderKeyFix:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The diffusion model the LoRA is applied to."}),
                "lora_name": (folder_paths.get_filename_list("loras"), {"tooltip": "LoRA file under models/loras."}),
                "strength": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01,
                                       "tooltip": "How strongly the LoRA changes the model; 0 returns the model untouched."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "BCNodes/loaders"
    SEARCH_ALIASES = ["BCNodes", "lora loader", "lora key fix", "diff_m", "peft lora", "lightx2v", "svi"]
    DESCRIPTION = ("Applies a LoRA to the model with every tensor core can map. Keys ComfyUI's own loader leaves out "
                   "are renamed first: lightx2v's .diff_m modulation differences become .modulation.diff, and PEFT keys "
                   "without the diffusion_model. prefix (official SVI 2.0 files) get it, in place of PEFT's "
                   "base_model.model. prefix too (fal's Krea 2 LoRAs). Keys core already maps are "
                   "untouched. The console says how many keys were renamed and how many still match no module of "
                   "the model (core lists those as 'lora key not loaded').")

    def load(self, model, lora_name, strength):
        # as core's LoRA loader and Power Lora Loader: nothing to apply to, or nothing to apply
        if model is None or strength == 0:
            return (model,)
        import folder_paths

        from ..pipelines.lora import add_lora

        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        patched = model.clone()
        add_lora(patched, path, strength, "Lora Loader (Key Fix)", lora_name, log_clean=True, with_metadata=True)
        return (patched,)


class QuantizedLoraLoader(LoraLoaderKeyFix):
    SEARCH_ALIASES = ["BCNodes", "quantized lora loader", "bypass lora", "nvfp4 lora", "int8 lora", "mxfp8 lora", "fp8 lora",
                      "z-image lora"]
    DESCRIPTION = ("Applies a LoRA to a quantized model (NVFP4, MXFP8, INT8, FP8) without merging it into the weights: "
                   "each LoRA module runs beside its layer and adds its output, so the LoRA is never requantized into "
                   "the model's coarse grid, where a small LoRA is lost in rounding noise. Keys on a slice of a fused "
                   "layer (Z-Image's to_q / to_k / to_v on attention.qkv) add to their slice only, and loaders chain: "
                   "several LoRAs may share a layer. Patches that are not LoRA modules (.diff) are merged as ComfyUI "
                   "merges them. The key fix of Lora Loader (Key Fix) runs first. Each adapted layer runs two extra small "
                   "matmuls per model call.")

    def load(self, model, lora_name, strength):
        if model is None or strength == 0:
            return (model,)
        import folder_paths

        from ..pipelines.lora import add_bypass_lora

        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        patched = model.clone()
        add_bypass_lora(patched, path, strength, "Quantized Lora Loader", lora_name, log_clean=True, with_metadata=True)
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "BC_LoraLoaderKeyFix": LoraLoaderKeyFix,
    "BC_QuantizedLoraLoader": QuantizedLoraLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_LoraLoaderKeyFix": "Lora Loader (Key Fix)",
    "BC_QuantizedLoraLoader": "Quantized Lora Loader",
}
