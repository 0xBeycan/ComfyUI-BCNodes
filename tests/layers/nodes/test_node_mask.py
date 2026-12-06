"""Repeat Mask Batch through its node method: the whole batch repeated in order, as core's Repeat
Image Batch does for images (`x.repeat((amount, 1, 1, 1))`, written out for (B, H, W)); a (H, W)
mask counts as one frame; amount 1 hands the input on without a copy.

A mask node whose mask input is required (Draw Mask On Image, Blockify Mask, Repeat Mask Batch): None
from the node before stops it with an error naming the input. Mask Fill Holes and MaskGrow declare their
mask optional and keep v2.1.1's documented behaviour without one: no mask (nothing connected, or None)
gives the blank (1, 64, 64) mask. Every mask node: an empty mask gives the blank mask (Draw Mask On
Image: the image).
"""

import pytest
import torch

IMAGE = torch.rand(1, 8, 8, 3)
# node class, display name, its mask input, the call with that input given as `mask`
OPTIONAL = (
    ("MaskFillHoles", "Mask Fill Holes", "masks", lambda node, mask: node.fill_region(mask)),
    ("MaskGrow", "MaskGrow", "mask", lambda node, mask: node.mask_grow(False, 2, 1, mask=mask)),
)
REQUIRED = (
    ("DrawMaskOnImage", "Draw Mask On Image", "mask", lambda node, mask: node.apply(IMAGE, mask, "255, 0, 0")),
    ("BlockifyMask", "Blockify Mask", "masks", lambda node, mask: node.process(mask, 8)),
    ("RepeatMaskBatch", "Repeat Mask Batch", "mask", lambda node, mask: node.repeat(mask, 2)),
)
CALLS = OPTIONAL + REQUIRED


@pytest.mark.parametrize("cls, display, name, call", REQUIRED, ids=[c[0] for c in REQUIRED])
def test_no_mask_on_a_required_input_stops_naming_it(bcnodes, cls, display, name, call):
    with pytest.raises(ValueError, match=rf"^{display}: the {name} input got no MASK: it is not connected, or the node feeding it gave none\.$"):
        call(getattr(bcnodes["mask"], cls)(), None)


@pytest.mark.parametrize("cls, display, name, call", OPTIONAL, ids=[c[0] for c in OPTIONAL])
def test_no_mask_on_an_optional_input_gives_the_blank_mask(bcnodes, cls, display, name, call):
    (out,) = call(getattr(bcnodes["mask"], cls)(), None)
    assert torch.equal(out, torch.zeros(1, 64, 64)) and out.dtype == torch.float32


@pytest.mark.parametrize("cls, display, name, call", CALLS, ids=[c[0] for c in CALLS])
def test_an_empty_mask_gives_the_blank_mask(bcnodes, cls, display, name, call):
    (out,) = call(getattr(bcnodes["mask"], cls)(), torch.zeros(0, 8, 8))
    if cls == "DrawMaskOnImage":
        assert out is IMAGE
    else:
        assert torch.equal(out, torch.zeros(1, 64, 64))


def test_the_optional_mask_inputs_give_the_blank_mask_when_nothing_is_connected(bcnodes):
    """Mask Fill Holes and MaskGrow declare their mask optional: called without it, as ComfyUI calls a node whose
    optional input is not linked, each gives the blank (1, 64, 64) mask, as v2.1.1 documented."""
    assert torch.equal(bcnodes["mask"].MaskFillHoles().fill_region()[0], torch.zeros(1, 64, 64))
    assert torch.equal(bcnodes["mask"].MaskGrow().mask_grow(False, 2, 1)[0], torch.zeros(1, 64, 64))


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
