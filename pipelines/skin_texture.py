"""Rendered skin comes out as a smooth gradient; grain on top of it reads as
noise over plastic. This flow puts a surface under the grain: inside a skin
mask it (a) boosts the image's own high-frequency detail and (b) multiplies
in a synthetic pore field — band-passed noise at pore scale with sparse
darker pits — in linear light, so the texture follows the shading instead
of sitting on it like a sticker. Highlights and deep shadows get less, and
the whole effect fades when the tallest face is small in the frame (pore-scale
detail has nowhere to live there).

The mask comes from SAM 3 (the multiplex checkpoint under models/checkpoints,
downloaded on first use when missing): "skin" minus "eyes / eyebrows / lips
/ teeth". A connected `mask` replaces the skin detection; `exclude_mask` is
subtracted either way. Nothing here moves geometry — moles and marks live
in the low band the flow never touches. Everything beyond torch (SAM 3,
folder_paths, comfy.*) is imported on the first run.
"""

import torch

from ..libs.filters import gauss_reflect
from ..libs.image import float_frame, output_dtype
from ..libs.mask import fit_mask_frame
from ..libs.texture import apply_texture, pore_noise
from ..models.sam3.detect import detect, text_condition
from ..models.sam3.loader import load

SKIN_PROMPT = "skin:6"
EXCLUDE_PROMPT = "eyes:4, eyebrows:4, lips:2, teeth:2"
FACE_PROMPT = "face:2"

FACE_FULL_FRACTION = 0.30  # face height / frame height at which texture is at full strength


def face_gate(boxes, height):
    """1.0 when the tallest face box of a frame (SAM 3's boxes, {x, y, width,
    height, score} in pixels) spans FACE_FULL_FRACTION of the frame height,
    fading linearly to 0 as the face gets smaller; 1.0 when there is no face
    (a body-only frame keeps its texture). The boxes, not the union mask: two
    small faces far apart are two small faces."""
    if not boxes:
        return 1.0
    face_h = max(float(box["height"]) for box in boxes) / float(height)
    return float(min(1.0, face_h / FACE_FULL_FRACTION))


def _skin(image, sam3_model, threshold):
    """SAM 3's skin mask of every frame, (B, H, W) float32 on the CPU: "skin" minus the excluded parts, clamped."""
    model, clip = load(sam3_model)
    skin_cond, drop_cond = text_condition(clip, SKIN_PROMPT), text_condition(clip, EXCLUDE_PROMPT)
    b, h, w, _ = image.shape
    out = torch.empty((b, h, w))
    for i in range(b):
        frame = float_frame(image[i:i + 1])
        out[i] = (detect(model, skin_cond, frame, threshold)[0] - detect(model, drop_cond, frame, threshold)[0]).clamp(0, 1)[0]
    return out


def _gate(image, sam3_model, threshold):
    """The batch's face gate: the smallest face_gate of its frames (one gate for the batch)."""
    model, clip = load(sam3_model)
    face_cond = text_condition(clip, FACE_PROMPT)
    h = image.shape[1]
    return min(face_gate(detect(model, face_cond, float_frame(image[i:i + 1]), threshold)[1][0], h) for i in range(image.shape[0]))


def run(image, sam3_model, texture, detail, pore_scale, feather, seed, threshold, mask, exclude_mask, want_image=True,
        last_skin=None):
    """(image textured inside the skin mask, the skin mask), one frame at a time into outputs of the
    image's dtype when that is half precision (each frame read through libs/image.float_frame), float32 otherwise.
    `want_image` False: neither the face gate nor the texture is worked out, the image is [0, H, W, 3]
    (the mask does not read them). `last_skin`: the node's nodes/common.LastResult of SAM 3's work (the skin mask
    before exclude_mask and feather, and the face gate once the image is wanted), decided by the image, sam3_model and
    threshold and reused while they are unchanged; None: it runs."""
    from ..libs.reuse import step

    b, h, w, _ = image.shape
    gate = 1.0
    found = None
    if mask is None:
        found = step(last_skin, (image,), (sam3_model, threshold),
                     lambda: {"skin": _skin(image, sam3_model, threshold), "gate": None},
                     "Skin Texture: skin segmentation reused (inputs unchanged)")
        if want_image:  # the face only gates the texture: one gate for the batch, before any frame is textured
            if found["gate"] is None:  # the kept detection's own: worked out once, the first time it is wanted
                found["gate"] = _gate(image, sam3_model, threshold)
            gate = found["gate"]

    skin_out = torch.empty((b, h, w), dtype=output_dtype(image))
    out = torch.empty((b if want_image else 0, h, w, 3), dtype=output_dtype(image))
    noise = pore_noise(b, h, w, seed) if want_image and texture > 0 else None
    for i in range(b):
        frame = float_frame(image[i:i + 1]) if want_image else None
        skin = found["skin"][i:i + 1] if found is not None else fit_mask_frame(mask, i, h, w, b)[None]
        if exclude_mask is not None:
            skin = (skin - fit_mask_frame(exclude_mask, i, h, w, b)[None].to(skin.device)).clamp(0, 1)
        skin = skin.to(image.device)
        if feather > 0:
            skin = gauss_reflect(skin.unsqueeze(1), feather * max(h, w) / 1024.0).squeeze(1).clamp(0, 1)
        skin_out[i] = skin[0]
        if want_image:
            out[i] = apply_texture(frame, skin, texture=texture, detail=detail, pore_scale=pore_scale,
                                   noise=None if noise is None else next(noise), gate=gate)[0]
    return (out, skin_out)
