"""The image nodes on the real server: Image Scale By Aspect Ratio and Image Resize (their outputs in order, a MASK
never None), Image Comparer's previews, Anything Everywhere / Fast Groups Bypasser staying out of the way, and core's
type check still on."""

import json

from _prompt import N

SCALE = dict(aspect_ratio="original", proportional_width=1, proportional_height=1, fit="crop", method="lanczos",
             round_to_multiple="16", scale_to_side="longest", scale_to_length=64, background_color="#000000")


def test_image_scale_by_aspect_ratio_gives_its_five_outputs_in_order(comfy_server):
    # width / height INTs into math nodes, MASK never None
    result = comfy_server.run({
        "1": N("EmptyImage", width=96, height=48, batch_size=1, color=0),
        "2": N("BC_ImageScaleByAspectRatio", image=["1", 0], **SCALE),
        "3": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["2", 0]),
        "4": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["2", 1]),
        "5": N("BC_MathExpression", expression="a * 1000 + b", a=["2", 3], b=["2", 4]),
        "6": N("PreviewAny", source=["2", 2]),
        "7": N("SolidMask", value=0.0, width=64, height=64),
        "8": N("BC_ImageScaleByAspectRatio", image=["1", 0], mask=["7", 0], **SCALE),
        "9": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["8", 1]),
    })
    assert result.error is None, result.error
    # IMAGE 96x48 -> 64x32
    assert result.outputs["3"]["value"] == [64032]
    # no mask wired -> zero MASK 64x32, not None
    assert result.outputs["4"]["value"] == [64032]
    # width / height INT outputs
    assert result.outputs["5"]["value"] == [64032]
    # BOX is [orig_width, orig_height]
    assert json.loads(result.outputs["6"]["text"][0]) == [96, 48]
    # 64x64 placeholder mask -> zero MASK 64x32
    assert result.outputs["9"]["value"] == [64032]


def test_image_scale_with_no_image_on_a_linked_output_stops_the_node_it_feeds(comfy_server):
    # The output passes on an optional input with nothing to give: blocked (core's ExecutionBlocker), so the node it
    # feeds stops with the message.
    result = comfy_server.run({
        "9": N("SolidMask", value=1.0, width=96, height=48),
        "1": N("BC_ImageScaleByAspectRatio", mask=["9", 0], **SCALE),
        "2": N("BC_MathExpression", expression="1", a=["1", 0]),
        "3": N("PreviewAny", source=["9", 0]),
    })
    assert result.error is not None
    assert (result.error["node_id"], result.error["exception_message"]) == (
        "2", "Execution Blocked: Image Scale By Aspect Ratio: no IMAGE on the image input. Connect image, or unlink "
             "Image Scale By Aspect Ratio's image output.")


def test_image_resize_pads_crops_and_gives_int_outputs(comfy_server):
    # four outputs; pad writes the padding mask; width / height are INTs
    result = comfy_server.run({
        "1": N("EmptyImage", width=96, height=48, batch_size=2, color=0),
        "2": N("BC_ImageResize", image=["1", 0], width=64, height=64, upscale_method="lanczos", keep_proportion="pad",
               pad_color="0, 0, 0", crop_position="center", divisible_by=2),
        "3": N("BC_MathExpression", expression="a * 1000 + b", a=["2", 1], b=["2", 2]),
        "4": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["2", 0]),
        "5": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["2", 3]),
        "6": N("BC_ImageResize", image=["1", 0], width=0, height=24, upscale_method="area", keep_proportion="crop",
               pad_color="0, 0, 0", crop_position="left", divisible_by=8, device="cpu"),
        "7": N("BC_MathExpression", expression="a * 1000 + b", a=["6", 1], b=["6", 2]),
    })
    assert result.error is None, result.error
    # pad 96x48 -> 64x64, INT outputs
    assert result.outputs["3"]["value"] == [64064] and result.outputs["4"]["value"] == [64064]
    # pad without a mask -> 64x64 padding mask
    assert result.outputs["5"]["value"] == [64064]
    # crop, width 0 keeps the source width -> 96x24
    assert result.outputs["7"]["value"] == [96024]


def test_image_comparer_previews_both_sides_in_temp(comfy_server):
    result = comfy_server.run({
        "1": N("EmptyImage", width=16, height=16, batch_size=2, color=0),
        "2": N("EmptyImage", width=16, height=16, batch_size=1, color=255),
        "3": N("BC_ImageComparer", image_a=["1", 0], image_b=["2", 0]),
        "4": N("BC_ImageComparer", image_a=["1", 0]),
    })
    assert result.error is None, result.error
    # The first input (key image_a) is the B side, the second (image_b) the A side.
    shown = result.outputs["3"]
    assert len(shown["b_images"]) == 2 and len(shown["a_images"]) == 1 and shown["b_images"][0]["type"] == "temp"
    # one side only
    assert len(result.outputs["4"]["b_images"]) == 2 and result.outputs["4"]["a_images"] == []


def test_anything_everywhere_and_fast_groups_bypasser_are_never_in_the_way(comfy_server):
    # present in the prompt, never executed
    result = comfy_server.run({
        "1": N("BC_MathExpression", expression="3"),
        "2": N("BC_AnythingEverywhere", anything=["1", 0]),
        "3": N("BC_FastGroupsBypasser"),
        "4": N("PreviewAny", source=["1", 0]),
    })
    assert result.error is None, result.error
    assert result.outputs["4"]["text"] == ["3"]


def test_validation_rejects_image_into_float(comfy_server):
    # type checking is still on: a real mismatch is rejected
    result = comfy_server.run({
        "1": N("EmptyImage", width=8, height=8, batch_size=1, color=0),
        "2": N("BC_LogicBoolean", boolean=["1", 0]),
        "3": N("PreviewAny", source=["2", 0]),
    })
    assert result.prompt_id is None and result.error is not None


def test_batch_gallery_stops_until_an_image_is_picked_then_only_it_and_what_follows_run(comfy_server):
    def prompt(selected):
        return {
            "1": N("EmptyImage", width=32, height=16, batch_size=4, color=0x123456),
            "2": N("BC_BatchGallery", images=["1", 0], selected=selected),
            "4": N("PreviewImage", images=["2", 0]),
        }
    first = comfy_server.run(prompt(""))
    assert first.error is None, first.error
    assert len(first.outputs["2"]["gallery"]) == 4
    assert "4" not in first.outputs
    batch = first.outputs["2"]["batch"][0]
    second = comfy_server.run(prompt(f"3, 1 @{batch}"))
    assert second.error is None, second.error
    assert len(second.outputs["4"]["images"]) == 2
    assert "1" in second.cached
