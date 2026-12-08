"""Repeat Mask Batch through its node method: the whole batch repeated in order, as core's Repeat
Image Batch does for images (`x.repeat((amount, 1, 1, 1))`, written out for (B, H, W)); a (H, W)
mask counts as one frame; amount 1 hands the input on without a copy.

Every mask node: no mask (nothing connected, or None from the node before) stops it with an error
naming the input; an empty mask gives the blank (1, 64, 64) mask (Draw Mask On Image: the image).
"""

import re

import pytest
import torch

IMAGE = torch.rand(1, 8, 8, 3)
# node class, display name, its mask input, the call with that input given as `mask`
CALLS = (
    ("MaskFillHoles", "Mask Fill Holes", "masks", lambda node, mask: node.fill_region(mask)),
    ("MaskGrow", "MaskGrow", "mask", lambda node, mask: node.mask_grow(False, 2, 1, mask=mask)),
    ("DrawMaskOnImage", "Draw Mask On Image", "mask", lambda node, mask: node.apply(IMAGE, mask, "255, 0, 0")),
    ("BlockifyMask", "Blockify Mask", "masks", lambda node, mask: node.process(mask, 8)),
    ("RepeatMaskBatch", "Repeat Mask Batch", "mask", lambda node, mask: node.repeat(mask, 2)),
)


@pytest.mark.parametrize("cls, display, name, call", CALLS, ids=[c[0] for c in CALLS])
def test_no_mask_stops_naming_the_input(bcnodes, cls, display, name, call):
    with pytest.raises(ValueError, match=rf"^{re.escape(display)}: the {name} input got no MASK: it is not connected, or the node feeding it gave none\.$"):
        call(getattr(bcnodes["mask"], cls)(), None)


@pytest.mark.parametrize("cls, display, name, call", CALLS, ids=[c[0] for c in CALLS])
def test_an_empty_mask_gives_the_blank_mask(bcnodes, cls, display, name, call):
    (out,) = call(getattr(bcnodes["mask"], cls)(), torch.zeros(0, 8, 8))
    if cls == "DrawMaskOnImage":
        assert out is IMAGE
    else:
        assert torch.equal(out, torch.zeros(1, 64, 64))


def test_the_optional_mask_inputs_stop_when_nothing_is_connected(bcnodes):
    """Mask Fill Holes and MaskGrow declare their mask optional: called without it, as ComfyUI calls a node whose
    optional input is not linked, they stop too."""
    with pytest.raises(ValueError, match="^Mask Fill Holes: the masks input got no MASK"):
        bcnodes["mask"].MaskFillHoles().fill_region()
    with pytest.raises(ValueError, match="^MaskGrow: the mask input got no MASK"):
        bcnodes["mask"].MaskGrow().mask_grow(False, 2, 1)


def test_repeat_is_the_batch_in_order(bcnodes):
    mask = torch.rand(2, 5, 7)
    (out,) = bcnodes["mask"].RepeatMaskBatch().repeat(mask, 3)
    assert torch.equal(out, mask.repeat((3, 1, 1))) and torch.equal(out[2], mask[0])


def test_repeat_of_a_single_2d_mask(bcnodes):
    mask = torch.rand(5, 7)
    (out,) = bcnodes["mask"].RepeatMaskBatch().repeat(mask, 4)
    assert out.shape == (4, 5, 7) and torch.equal(out[3], mask)


def test_repeat_once_is_the_input(bcnodes):
    mask = torch.rand(2, 5, 7)
    (out,) = bcnodes["mask"].RepeatMaskBatch().repeat(mask, 1)
    assert out.data_ptr() == mask.data_ptr() and torch.equal(out, mask)
