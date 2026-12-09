"""Logic Boolean and the mask nodes on the real server: their outputs downstream, and a mask node whose output is used
while nothing is connected to its mask stopping with an error naming the input."""

import pytest
from _prompt import N


def test_logic_boolean_is_mask_empty_and_the_mask_nodes_end_to_end(comfy_server):
    result = comfy_server.run({
        "1": N("BC_MathExpression", expression="0.7"),
        "2": N("BC_LogicBoolean", boolean=["1", 1]),
        "3": N("SolidMask", value=0.0, width=32, height=32),
        "4": N("BC_IsMaskEmpty", mask=["3", 0]),
        "5": N("BC_MaskFillHoles", masks=["3", 0]),
        "6": N("BC_MaskGrow", invert_mask=True, grow=2, blur=1, mask=["3", 0]),
        "7": N("PreviewAny", source=["2", 0]),
        "8": N("PreviewAny", source=["4", 0]),
        "9": N("BC_MathExpression", expression="a.width", a=["5", 0]),
        "10": N("BC_MathExpression", expression="a.width", a=["6", 0]),
    })
    assert result.error is None, result.error
    # LogicBoolean: linked FLOAT 0.7 -> True
    assert result.outputs["7"]["text"] == ["True"]
    # IsMaskEmpty: zero mask -> True
    assert result.outputs["8"]["text"] == ["True"]
    # MaskFillHoles / MaskGrow: (B, H, W) out
    assert result.outputs["9"]["value"] == [32] and result.outputs["10"]["value"] == [32]


@pytest.mark.parametrize("key, inputs, message", [
    ("BC_MaskFillHoles", {},
     "Mask Fill Holes: the masks input got no MASK: it is not connected, or the node feeding it gave none."),
    ("BC_MaskGrow", {"invert_mask": False, "grow": 1, "blur": 1},
     "MaskGrow: the mask input got no MASK: it is not connected, or the node feeding it gave none."),
], ids=["BC_MaskFillHoles", "BC_MaskGrow"])
def test_a_mask_node_with_nothing_connected_and_its_output_used_stops_naming_the_input(comfy_server, key, inputs,
                                                                                        message):
    result = comfy_server.run({"1": N(key, **inputs), "2": N("PreviewAny", source=["1", 0])})
    assert result.error is not None
    assert (result.error["node_id"], result.error["exception_message"].strip()) == ("1", message)


def test_draw_mask_on_image_blockify_mask_and_repeat_mask_batch_end_to_end(comfy_server):
    # Draw Mask On Image paints through a full mask, Blockify keeps a full mask full, Repeat Mask Batch triples the
    # batch.
    result = comfy_server.run({
        "1": N("EmptyImage", width=32, height=16, batch_size=2, color=0),
        "2": N("SolidMask", value=1.0, width=32, height=16),
        "3": N("BC_DrawMaskOnImage", image=["1", 0], mask=["2", 0], color="255, 0, 0, 128", device="cpu"),
        "4": N("ImageToMask", image=["3", 0], channel="red"),
        "5": N("BC_IsMaskEmpty", mask=["4", 0]),
        "6": N("PreviewAny", source=["5", 0]),
        "7": N("BC_BlockifyMask", masks=["2", 0], block_size=8, device="cpu"),
        "8": N("BC_RepeatMaskBatch", mask=["7", 0], amount=3),
        "9": N("MaskToImage", mask=["8", 0]),
        "10": N("GetImageSize", image=["9", 0]),
        "11": N("BC_MathExpression", expression="a * 1000000 + b * 1000 + c", a=["10", 0], b=["10", 1], c=["10", 2]),
    })
    assert result.error is None, result.error
    # DrawMaskOnImage: validates, runs, paints the red channel
    assert result.outputs["6"]["text"] == ["False"]
    # BlockifyMask -> RepeatMaskBatch: 32x16, 1 mask x 3
    assert result.outputs["11"]["value"] == [32016003]
