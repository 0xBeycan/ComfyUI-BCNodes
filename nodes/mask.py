"""Mask nodes.

    BC_MaskFillHoles    (Mask Fill Holes)
    BC_MaskGrow         (MaskGrow)
    BC_DrawMaskOnImage  (Draw Mask On Image)
    BC_BlockifyMask     (Blockify Mask)
    BC_RepeatMaskBatch  (Repeat Mask Batch)
    BC_SAM3Detect       (SAM 3 Detect)

Fill Holes and Grow work on 8-bit quantised masks and return (B, H, W). Every output keeps a half-
precision input's dtype (float16 / bfloat16, read a frame at a time as float32 levels: libs/image.py)
and is float32 otherwise. No mask (nothing connected, or a node before it that gave none) stops the
node with an error naming the input; an empty mask returns a blank (1, 64, 64) mask (Draw Mask On
Image returns the image unchanged). The mask operations are in libs/mask.py, which imports cv2 and
PIL inside the functions that use them.
"""

import torch

from .common import DEVICES, LINK_INPUTS, compute_device, drop_unwanted, heavy_wanted, require_input

EMPTY_MASK_SHAPE = (1, 64, 64)


def _empty_mask():
    return torch.zeros(EMPTY_MASK_SHAPE, dtype=torch.float32)


def _frames(mask):
    """Any of (H, W) / (B, H, W) / (B, 1, H, W) -> (B, H, W) on the CPU, half precision kept and any
    other dtype as float32, or None when there is nothing to process."""
    from ..libs.image import is_half

    if not isinstance(mask, torch.Tensor) or mask.ndim < 2 or mask.numel() == 0:
        return None
    mask = mask.detach().cpu()
    if not is_half(mask):
        mask = mask.float()
    return mask.reshape(-1, mask.shape[-2], mask.shape[-1])


class MaskFillHoles:
    """Fill the enclosed holes of every mask in the batch. Output is hard 0/1."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"optional": {"masks": ("MASK",)}}

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("MASKS",)
    FUNCTION = "fill_region"
    CATEGORY = "BCNodes/mask"
    SEARCH_ALIASES = ['BCNodes', 'mask fill holes', 'fill holes']

    def fill_region(self, masks=None):
        from ..libs.mask import fill_holes

        frames = _frames(require_input(masks, "Mask Fill Holes", "masks", "MASK"))
        if frames is None:
            return (_empty_mask(),)

        return (fill_holes(frames),)


class MaskGrow:
    """Grow (dilate) or shrink (erode) a mask by `grow` pixels with a cross
    kernel, then Gaussian-blur it by `blur`."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "invert_mask": ("BOOLEAN", {"default": False}),
                "grow": ("INT", {"default": 4, "min": -999, "max": 999, "step": 1}),
                "blur": ("INT", {"default": 4, "min": 0, "max": 999, "step": 1}),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "mask_grow"
    CATEGORY = "BCNodes/mask"
    SEARCH_ALIASES = ['BCNodes', 'mask grow', 'grow mask', 'shrink mask', 'erode', 'dilate']

    def mask_grow(self, invert_mask, grow, blur, mask=None):
        from ..libs.mask import grow_and_blur

        frames = _frames(require_input(mask, "MaskGrow", "mask", "MASK"))
        if frames is None:
            return (_empty_mask(),)

        return (grow_and_blur(frames, invert_mask, grow, blur),)


class DrawMaskOnImage:
    """Paint a colour over the image where the mask is set, blended by mask x alpha."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "color": ("STRING", {"default": "0, 0, 0",
                                     "tooltip": "RGB or RGBA, comma-separated, all values 0-1 or all 0-255 (any value above 1 "
                                                "puts the whole colour, alpha included, on 0-255), or #rgb / #rgba / #rrggbb / "
                                                "#rrggbbaa. Alpha is the opacity, 1 when absent. Ex: 255, 0, 0, 128"}),
            },
            "optional": {
                "device": (DEVICES, {"default": "cpu", "tooltip": "Device the frames are blended on."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "apply"
    CATEGORY = "BCNodes/mask"
    DESCRIPTION = ("Blends each frame towards `color` by mask x alpha; an RGBA image keeps the larger of its alpha and "
                   "the mask. A mask of another size is scaled to the image (nearest), fewer masks than frames repeat.")
    SEARCH_ALIASES = ["BCNodes", "draw mask on image", "mask overlay", "fill mask", "paint mask", "composite mask"]

    def apply(self, image, mask, color, device="cpu"):
        from ..libs.mask import draw_mask_on_image

        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("Draw Mask On Image: connect an image batch (B, H, W, C)")
        frames = _frames(require_input(mask, "Draw Mask On Image", "mask", "MASK"))
        if frames is None or image.shape[0] == 0:
            return (image,)
        return (draw_mask_on_image(image, frames, color, compute_device(device)),)


class BlockifyMask:
    """Each mask as the blocks of its bounding box that hold any of it."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK",),
                "block_size": ("INT", {"default": 32, "min": 8, "max": 512, "step": 1,
                                       "tooltip": "Block size in pixels (smaller = smaller blocks)."}),
            },
            "optional": {
                "device": (DEVICES, {"default": "cpu", "tooltip": "Device the masks are processed on."}),
            },
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "process"
    CATEGORY = "BCNodes/mask"
    DESCRIPTION = ("Divides the bounding box of each mask into blocks of about block_size pixels (the last row and "
                   "column take the remainder) and fills every block that holds any part of the mask.")
    SEARCH_ALIASES = ["BCNodes", "blockify mask", "block mask", "pixelate mask", "grid mask"]

    def process(self, masks, block_size, device="cpu"):
        from ..libs.mask import blockify

        frames = _frames(require_input(masks, "Blockify Mask", "masks", "MASK"))
        if frames is None:
            return (_empty_mask(),)
        return (blockify(frames, block_size, compute_device(device)),)


class RepeatMaskBatch:
    """The whole mask batch repeated `amount` times, as Repeat Image Batch does for images."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "amount": ("INT", {"default": 1, "min": 1, "max": 4096}),
            },
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "repeat"
    CATEGORY = "BCNodes/mask"
    SEARCH_ALIASES = ["BCNodes", "repeat mask batch", "duplicate mask", "repeat masks", "clone mask"]

    def repeat(self, mask, amount):
        frames = _frames(require_input(mask, "Repeat Mask Batch", "mask", "MASK"))
        if frames is None:
            return (_empty_mask(),)
        return (frames if amount == 1 else frames.repeat((amount, 1, 1)),)


class SAM3Detect:
    """SAM 3 detection, the checkpoint loaded inside (the BC packs' model center: one copy shared with every BC node
    that uses it): core's SAM3_Detect with the text, box and point prompts it takes."""

    @classmethod
    def INPUT_TYPES(cls):
        from ..models.sam3.checkpoint import DEFAULT_SAM3, choices

        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {"default": "", "tooltip": "What to find, in words (\"face\", \"person\", \"red "
                                                                 "car\"). Empty: the boxes and points alone."}),
                "sam3_model": (choices(), {"default": DEFAULT_SAM3,
                                          "tooltip": "SAM 3 checkpoint under models/checkpoints; the default is "
                                                     "downloaded when missing."}),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                        "tooltip": "SAM 3 detection threshold."}),
                "refine_iterations": ("INT", {"default": 2, "min": 0, "max": 5,
                                              "tooltip": "SAM decoder refinement passes (0 = the detector's raw masks)."}),
                "individual_masks": ("BOOLEAN", {"default": False,
                                                 "tooltip": "One mask per detection, in the boxes' order, instead of "
                                                            "one union mask per frame."}),
            },
            "optional": {
                "bboxes": ("BOUNDING_BOX", {"forceInput": True, "tooltip": "Boxes to segment within."}),
                "positive_coords": ("STRING", {"forceInput": True,
                                               "tooltip": "Points on the object, as JSON [{\"x\": int, \"y\": int}, ...] "
                                                          "in pixels (Points Editor's format)."}),
                "negative_coords": ("STRING", {"forceInput": True,
                                               "tooltip": "Points off the object, in the same format."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("MASK", "BOUNDING_BOX")
    RETURN_NAMES = ("masks", "bboxes")
    # nodes/common.py: masks are dropped at return when nothing links them
    HEAVY_OUTPUTS = ("masks",)
    FUNCTION = "detect"
    CATEGORY = "BCNodes/mask"
    SEARCH_ALIASES = ["BCNodes", "sam3", "sam 3", "segment anything", "text detection", "open vocabulary", "segment"]
    DESCRIPTION = ("Finds what the prompt names, the boxes hold or the points mark, with SAM 3: its masks and boxes, "
                   "as core's SAM3 Detect gives them. The SAM 3 checkpoint is picked here and loaded inside, once for "
                   "every BC node that uses it; the default is downloaded when missing.")

    def detect(self, image, prompt, sam3_model, threshold, refine_iterations, individual_masks, bboxes=None,
               positive_coords=None, negative_coords=None, prompt_graph=None, unique_id=None):
        from ..models.sam3.detect import detect, text_condition
        from ..models.sam3.loader import load

        image = require_input(image, "SAM 3 Detect", "image", "IMAGE")
        text = (prompt or "").strip()
        if not text and bboxes is None and not positive_coords and not negative_coords:
            raise ValueError("SAM 3 Detect: nothing to find: write a prompt, or connect boxes or points.")
        if image.shape[0] == 0:
            return (torch.zeros((0, *image.shape[1:3])), [])
        model, clip = load(sam3_model)
        cond = text_condition(clip, text) if text else None
        masks, boxes = detect(model, cond, image, threshold, refine_iterations, individual_masks, bboxes,
                              positive_coords, negative_coords)
        return drop_unwanted(type(self), (masks, boxes), heavy_wanted(type(self), prompt_graph, unique_id))


NODE_CLASS_MAPPINGS = {
    "BC_MaskFillHoles": MaskFillHoles,
    "BC_MaskGrow": MaskGrow,
    "BC_DrawMaskOnImage": DrawMaskOnImage,
    "BC_BlockifyMask": BlockifyMask,
    "BC_RepeatMaskBatch": RepeatMaskBatch,
    "BC_SAM3Detect": SAM3Detect,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_MaskFillHoles": "Mask Fill Holes",
    "BC_MaskGrow": "MaskGrow",
    "BC_DrawMaskOnImage": "Draw Mask On Image",
    "BC_BlockifyMask": "Blockify Mask",
    "BC_RepeatMaskBatch": "Repeat Mask Batch",
    "BC_SAM3Detect": "SAM 3 Detect",
}
