"""Which of the pack's deterministic nodes the server's cache serves: comfy_execution/caching.py builds a node's key
from its own inputs and IS_CHANGED value plus those of every ancestor, so one node answering NaN would re-run its whole
subtree. Every deterministic node, queued twice with nothing changed, runs zero nodes the second time. The inputs are
this file's own (the server's cache lives for the session)."""

import pytest
from _prompt import N

SOLID = N("SolidMask", value=0.0, width=8, height=8)
IMAGE = N("EmptyImage", width=16, height=8, batch_size=1, color=0)
SCALE = dict(aspect_ratio="original", proportional_width=1, proportional_height=1, fit="crop", method="lanczos",
             round_to_multiple="16", scale_to_side="longest", scale_to_length=64, background_color="#000000")

DETERMINISTIC = {
    "LogicBoolean": {"1": N("BC_LogicBoolean", boolean=0.7), "2": N("PreviewAny", source=["1", 0])},
    "IsMaskEmpty": {"1": SOLID, "2": N("BC_IsMaskEmpty", mask=["1", 0]), "3": N("PreviewAny", source=["2", 0])},
    "MaskFillHoles": {"1": SOLID, "2": N("BC_MaskFillHoles", masks=["1", 0]),
                      "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
    "MaskGrow": {"1": SOLID, "2": N("BC_MaskGrow", invert_mask=False, grow=1, blur=1, mask=["1", 0]),
                 "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
    "ImageScaleByAspectRatio": {"1": IMAGE, "2": N("BC_ImageScaleByAspectRatio", image=["1", 0], **SCALE),
                                "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
    "JoinImageLists": {"1": IMAGE, "2": IMAGE, "3": N("BC_JoinImageLists", In1=["1", 0], In2=["2", 0]),
                       "4": N("BC_MathExpression", expression="b", b=["3", 1])},
    "MathExpression": {"1": N("BC_MathExpression", expression="2 + 3")},
    "PromptList": {"1": N("BC_PromptList", prepend_text="", multiline_text="x\ny", append_text="", start_index=0,
                          max_rows=10),
                   "2": N("PreviewAny", source=["1", 0])},
    "AspectPromptList": {"1": N("BC_AspectPromptList", prepend_text="", multiline_text="[8x8]\nx\ny", append_text=""),
                         "2": N("PreviewAny", source=["1", 0])},
    "AnySwitch": {"1": N("BC_MathExpression", expression="7"), "2": N("BC_AnySwitch", any_01=["1", 0]),
                  "3": N("PreviewAny", source=["2", 0])},
    "SelectSwitch": {"1": N("BC_MathExpression", expression="7"),
                     "2": N("BC_SelectSwitch", selected="option_a", option_a=["1", 0]),
                     "3": N("PreviewAny", source=["2", 0])},
    # x, y, z: tests/execution/test_lists.py shows x, y through the same nodes
    "ShowText": {"1": N("BC_PromptList", prepend_text="", multiline_text="x\ny\nz", append_text="", start_index=0,
                        max_rows=10),
                 "2": N("BC_ShowText", text=["1", 0]), "3": N("PreviewAny", source=["2", 0])},
    "ImageComparer": {"1": IMAGE, "2": N("BC_ImageComparer", image_a=["1", 0], image_b=["1", 0])},
    "DrawMaskOnImage": {"1": IMAGE, "2": SOLID, "3": N("BC_DrawMaskOnImage", image=["1", 0], mask=["2", 0],
                                                       color="0, 0, 0"),
                        "4": N("BC_MathExpression", expression="a.width", a=["3", 0])},
    "BlockifyMask": {"1": SOLID, "2": N("BC_BlockifyMask", masks=["1", 0], block_size=8),
                     "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
    "RepeatMaskBatch": {"1": SOLID, "2": N("BC_RepeatMaskBatch", mask=["1", 0], amount=2),
                        "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
    "ImageResize": {"1": IMAGE, "2": N("BC_ImageResize", image=["1", 0], width=8, height=8, upscale_method="bilinear",
                                       keep_proportion="stretch", pad_color="0, 0, 0", crop_position="center",
                                       divisible_by=2),
                    "3": N("BC_MathExpression", expression="a.width", a=["2", 0])},
    # 33: tests/execution/test_image_nodes.py runs the same nodes on 3
    "AnythingEverywhere / FastGroupsBypasser": {"1": N("BC_MathExpression", expression="33"),
                                                "2": N("BC_AnythingEverywhere", anything=["1", 0]),
                                                "3": N("BC_FastGroupsBypasser"), "4": N("PreviewAny", source=["1", 0])},
}


@pytest.mark.parametrize("name", list(DETERMINISTIC))
def test_a_deterministic_node_runs_zero_nodes_on_the_second_queue(run_twice, name):
    _, executed = run_twice(DETERMINISTIC[name])
    assert executed == []
