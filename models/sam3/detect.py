"""SAM 3 detection through ComfyUI core's SAM3_Detect node (imported on the first call)."""


def text_condition(clip, text):
    """The conditioning SAM 3 detects `text` with: encoded once, then handed to every detect call."""
    return clip.encode_from_tokens_scheduled(clip.tokenize(text))


def detect(model, cond, image, threshold, refine_iterations=2, individual_masks=False, bboxes=None,
           positive_coords=None, negative_coords=None):
    """SAM 3 detection through the core node, `cond` from text_condition (None: no text) -> (B, H, W) union mask,
    per-frame boxes (a list per frame of {x, y, width, height, score} in pixels). `refine_iterations` 0 skips the
    SAM decoder's mask refinement (the boxes are the detector's either way). `individual_masks` True: the masks one
    per detection instead, (N, H, W) over the whole batch, in the boxes' order. `bboxes` (core's BOUNDING_BOX: a
    box, a list of boxes, or a list per frame) and `positive_coords` / `negative_coords` (JSON [{"x", "y"}, ...] in
    pixels) are core's box and point prompts, as it takes them."""
    from comfy_extras.nodes_sam3 import SAM3_Detect

    out = SAM3_Detect.execute(model, image, conditioning=cond, bboxes=bboxes, positive_coords=positive_coords,
                              negative_coords=negative_coords, threshold=threshold,
                              refine_iterations=refine_iterations, individual_masks=individual_masks)
    masks, boxes = out.args
    return masks.float().cpu(), boxes
