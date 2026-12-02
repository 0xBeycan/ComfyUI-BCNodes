"""VAE DeGrid — the faint 2-pixel grid a VAE leaves in flat areas, removed.

    BC_VAEDeGrid (VAE DeGrid)

The notch and its measurement are libs/degrid.py.
"""

import torch

from .common import LINK_INPUTS, drop_unwanted, heavy_wanted, wants


class VAEDeGrid:
    """A notch at the Nyquist frequency, where the grid's energy stands out from the local content."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The VAE Decode output, before any upscaler or sharpener."}),
                "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off: the images pass unchanged."}),
                "mode": (["auto", "manual"], {"default": "auto", "tooltip":
                         "auto: each image's limit follows the grid strength measured in it (3 x the grid's RMS where "
                         "it dominates), never above limit. manual: limit as set."}),
                "limit": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip":
                          "The most a pixel changes, in 0..1 image units (0.02 is about 5 of 255 levels): real 2-3 px "
                          "texture the notch catches changes no more than this."}),
                "skip_when_clean": ("BOOLEAN", {"default": True, "tooltip":
                                    "An image whose measured grid is below a quarter of an 8-bit level on every axis "
                                    "comes back unchanged, bit for bit."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "removed_grid", "report")
    OUTPUT_TOOLTIPS = ("The images without the grid, in the input's dtype.",
                       "The component subtracted, amplified around grey: 0.5 + 0.5 x correction / limit (grey: nothing "
                       "removed; black and white: the limit).",
                       "The grid strength measured per image and axis (x, y, checker) in 8-bit levels, and what was "
                       "done.")
    # nodes/common.py: removed_grid is not built when nothing links it; image is dropped at return
    HEAVY_OUTPUTS = ("image", "removed_grid")
    FUNCTION = "run"
    CATEGORY = "BCNodes/image"
    SEARCH_ALIASES = ["BCNodes", "degrid", "vae grid", "checkerboard", "grid artifact", "qwen image", "krea 2", "nyquist"]
    DESCRIPTION = ("Removes the faint 2-pixel grid a VAE (Qwen-Image's, which Krea 2 also uses) leaves in flat areas "
                   "such as skin and sky. Per image and channel it measures the energy at the Nyquist frequency (the "
                   "+/- pattern along x, along y and the checkerboard) against what the local content explains, and "
                   "subtracts it with a narrow notch, each pixel's change clamped to the limit, so real fine texture "
                   "stays. Put it right after VAE Decode, before any upscaler or sharpener.")

    def run(self, image, enabled, mode, limit, skip_when_clean, prompt_graph=None, unique_id=None):
        from ..libs.degrid import degrid, report_text
        from ..libs.image import output_dtype

        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("VAE DeGrid: connect an image batch (B, H, W, C)")
        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        want_removed = wants(wanted, "removed_grid")
        grid_shape = (*image.shape[:3], min(image.shape[3], 3))
        if enabled:
            out, removed, reports = degrid(image, mode, limit, skip_when_clean, want_removed)
            text = report_text(reports, mode)
        else:
            out, text = image, "VAE DeGrid: off, the images pass unchanged"
            removed = torch.full(grid_shape, 0.5, dtype=output_dtype(image), device=image.device) if want_removed else None
        if removed is None:  # not linked: drop_unwanted returns it empty
            removed = torch.empty((0, *grid_shape[1:]), dtype=output_dtype(image), device=image.device)
        return drop_unwanted(type(self), (out, removed, text), wanted)


NODE_CLASS_MAPPINGS = {
    "BC_VAEDeGrid": VAEDeGrid,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_VAEDeGrid": "VAE DeGrid",
}
