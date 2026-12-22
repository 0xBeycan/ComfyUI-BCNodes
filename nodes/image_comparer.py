"""BC_ImageComparer (Image Comparer), BC_BatchGallery (Batch Gallery): images looked at on the node

Image Comparer: two images, compared on the node with a draggable divider (web/js/comparer.js).
The images are written to ComfyUI's temp folder the way Preview Image does it
and handed to the frontend as a_images / b_images.

The first input is shown as B (it fills the node), the second as A (drawn
from the left edge up to the pointer). The input keys keep their old names
(image_a first) so saved workflows keep their links; only the labels follow
the sides.

Batch Gallery: a batch as a grid (web/js/batch_gallery.js); the images picked there go on, and until one is, nothing
after the node runs. `selected` holds the picks and the id of the batch they were made on.
"""

import re

from .common import require_input


class ImageComparer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "image_a": ("IMAGE", {"display_name": "image_b"}),
                "image_b": ("IMAGE", {"display_name": "image_a"}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "compare"
    OUTPUT_NODE = True
    CATEGORY = "BCNodes/workflow"
    SEARCH_ALIASES = ['BCNodes', 'image comparer', 'compare images', 'before after']

    def compare(self, image_a=None, image_b=None, prompt=None, extra_pnginfo=None):
        result = {"ui": {"a_images": [], "b_images": []}}
        previewer = None
        for key, images in (("b_images", image_a), ("a_images", image_b)):
            if images is None or len(images) == 0:
                continue
            if previewer is None:
                from nodes import PreviewImage

                previewer = PreviewImage()
            result["ui"][key] = previewer.save_images(images, "bcnodes.compare.", prompt, extra_pnginfo)["ui"]["images"]
        return result


def _batch_id(images):
    """The batch's id: a hash of its shape and of about 65,000 of its values, evenly spread."""
    from hashlib import blake2b

    values = images.reshape(-1)
    sample = values[::max(1, len(values) // 65536)].float().cpu().numpy()
    return blake2b(repr(tuple(images.shape)).encode() + sample.tobytes(), digest_size=6).hexdigest()


def _picked(selected, batch, count):
    """The indices `selected` names ("3, 17", "3, 17 @<batch id>"), in its order; none when they were picked on
    another batch."""
    match = re.fullmatch(r"([\d,\s]*)(?:@\s*(\w+))?\s*", selected)
    if match is None:
        raise ValueError(f"Batch Gallery: selected is {selected!r}; write the images' numbers, separated by commas "
                         "(3, 17), or pick them in the gallery.")
    if match[2] and match[2] != batch:
        return []
    numbers = list(dict.fromkeys(int(n) for n in re.findall(r"\d+", match[1])))
    wrong = [n for n in numbers if not 1 <= n <= count]
    if wrong:
        raise ValueError(f"Batch Gallery: selected names image {wrong[0]}, and the batch holds 1 to {count}.")
    return [n - 1 for n in numbers]


class BatchGallery:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The batch to pick from."}),
                "selected": ("STRING", {"default": "", "multiline": False, "tooltip": (
                    "The picked images' numbers, from 1, in the order they go on. The gallery fills it in, with the batch they "
                    "were picked from after @; picks made on another batch are dropped. Typed without @ they are taken for "
                    "any batch.")}),
            },
            "optional": {
                "preselected": ("STRING", {"forceInput": True, "tooltip": (
                    "The images picked while selected is empty, as numbers from 1 (Pose Retarget's key_frames).")}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    OUTPUT_TOOLTIPS = ("The picked images, in the order they were picked. With none picked the nodes after it do not run.",)
    FUNCTION = "pick"
    OUTPUT_NODE = True
    CATEGORY = "BCNodes/workflow"
    SEARCH_ALIASES = ["BCNodes", "batch gallery", "gallery", "image picker", "select images", "choose image"]
    DESCRIPTION = ("Shows an image batch as a gallery: pick images with a click, run again, and only those go on, in the "
                   "order they were picked. With none picked the nodes after it do not run. Picks made on another batch "
                   "are dropped.")

    def pick(self, images, selected, preselected="", prompt=None, extra_pnginfo=None):
        from comfy_execution.graph import ExecutionBlocker

        if len(require_input(images, "Batch Gallery", "images", "IMAGE")) == 0:
            return {"ui": {"gallery": [], "batch": [""], "preselected": [""]}, "result": (ExecutionBlocker(None),)}
        batch = _batch_id(images)
        picked = _picked(selected, batch, len(images)) or _picked(preselected or "", batch, len(images))

        from nodes import PreviewImage

        gallery = PreviewImage().save_images(images, "bcnodes.gallery.", prompt, extra_pnginfo)["ui"]["images"]
        # no message: nothing picked yet is the first run, not an error
        return {"ui": {"gallery": gallery, "batch": [batch], "preselected": [preselected or ""]},
                "result": (images[picked] if picked else ExecutionBlocker(None),)}


NODE_CLASS_MAPPINGS = {
    "BC_ImageComparer": ImageComparer,
    "BC_BatchGallery": BatchGallery,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_ImageComparer": "Image Comparer",
    "BC_BatchGallery": "Batch Gallery",
}
