"""BC_LoraLoaderKeyFix (Lora Loader (Key Fix)), BC_QuantizedLoraLoader (Quantized Lora Loader)

Lora Loader (Key Fix): MODEL + one LoRA file -> MODEL, applied as core's own loader applies it
(the model half of `load_lora_for_models`, no CLIP) after the keys core would leave out are renamed
(libs/lora_keys.py: lightx2v's `.diff_m` modulation differences, PEFT keys without the
`diffusion_model.` prefix or with PEFT's `base_model.model.` in its place), by pipelines/lora.py,
the path Power Lora Loader's rows take too. The LoRA goes through core's format conversion first,
so the renames see the keys core's loader sees. Its patches merge in every load mode as core's full
load merges them (libs/lora_merge.py: dynamic VRAM's precision). The renamed `.diff_m` differences
patch Wan's modulation parameters, which ComfyUI 0.47.0's load leaves out; the pack does not apply
them either, and a console line says so (libs/lora_merge.py).
One console line says how many keys were renamed and how many still match no module of the model.

Quantized Lora Loader: the same surface and key fix, but every adapter on a module's weight, and
every difference of a Linear or conv layer, runs beside it in bypass mode
(pipelines/lora.add_bypass_lora), so a quantized weight (NVFP4, MXFP8, INT8) is never requantized
with the LoRA merged into it; adapters on a slice of a fused weight (Z-Image's to_q / to_k / to_v on
attention.qkv) are applied to their slice. Any other patch is merged and named in the console; a
DoRA file is an error.

No MODEL on the model input (the node before it gave none) stops either node: its output is used,
and None there fails the next node.
"""

from .common import require_input


class LoraLoaderKeyFix:
    NODE = "Lora Loader (Key Fix)"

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
                   "the model (core lists those as 'lora key not loaded'). The LoRA is merged as ComfyUI merges it "
                   "fully loaded in every load mode, under dynamic VRAM too. Patches on Wan's modulation parameters "
                   "(the renamed .diff_m) are left out by ComfyUI 0.47.0's load and not applied by this node either; "
                   "the console says so.")

    def load(self, model, lora_name, strength):
        require_input(model, self.NODE, "model", "MODEL")
        if strength == 0:  # as core's LoRA loader: nothing to apply
            return (model,)
        import folder_paths

        from ..pipelines.lora import add_lora

        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        patched = model.clone()
        add_lora(patched, path, strength, self.NODE, lora_name, log_clean=True, with_metadata=True)
        return (patched,)


class QuantizedLoraLoader(LoraLoaderKeyFix):
    NODE = "Quantized Lora Loader"
    SEARCH_ALIASES = ["BCNodes", "quantized lora loader", "bypass lora", "nvfp4 lora", "int8 lora", "mxfp8 lora", "fp8 lora",
                      "z-image lora"]
    DESCRIPTION = ("Applies a LoRA to a quantized model (NVFP4, MXFP8, INT8, FP8) without merging it into the weights: "
                   "each LoRA module runs beside its layer and adds its output, so the LoRA is never requantized into "
                   "the model's coarse grid, where a small LoRA is lost in rounding noise. Keys on a slice of a fused "
                   "layer (Z-Image's to_q / to_k / to_v on attention.qkv) add to their slice only, and loaders chain: "
                   "several LoRAs may share a layer. A .diff or bias difference on a Linear or conv layer runs beside "
                   "it too; any other patch (a norm's .diff, a set weight) is merged, and the console names it. A DoRA "
                   "file is an error. The key fix of Lora Loader (Key Fix) runs first. Each adapted layer runs two "
                   "extra small matmuls per model call.")

    def load(self, model, lora_name, strength):
        require_input(model, self.NODE, "model", "MODEL")
        if strength == 0:
            return (model,)
        import folder_paths

        from ..pipelines.lora import add_bypass_lora

        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        patched = model.clone()
        add_bypass_lora(patched, path, strength, self.NODE, lora_name, log_clean=True, with_metadata=True)
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "BC_LoraLoaderKeyFix": LoraLoaderKeyFix,
    "BC_QuantizedLoraLoader": QuantizedLoraLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_LoraLoaderKeyFix": "Lora Loader (Key Fix)",
    "BC_QuantizedLoraLoader": "Quantized Lora Loader",
}
