"""Unused heavy outputs (nodes/common.py) on the real server: the pack, loaded as ComfyUI loads it, stamps into Image
Resize's inputs (IMAGE heavy; width linked to an output node) which of its heavy outputs the prompt links, as POST
/prompt runs it, and a linked IMAGE reaches its consumer in full."""

STAMP = "bc_linked_heavy"


def N(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


UNUSED_A = {"1": N("EmptyImage", width=64, height=48, batch_size=4, color=0),
            "2": N("BC_ImageResize", image=["1", 0], width=32, height=24, upscale_method="bilinear",
                   keep_proportion="stretch", pad_color="0, 0, 0", crop_position="center", divisible_by=2),
            "3": N("BC_MathExpression", expression="a", a=["2", 1])}
# + IMAGE's frame count shown
UNUSED_AB = {**UNUSED_A, "4": N("GetImageSize", image=["2", 0]), "5": N("PreviewAny", source=["4", 2])}


def test_the_server_stamps_an_unlinked_heavy_output_empty(comfy_server):
    result = comfy_server.run(UNUSED_A)
    assert result.error is None, result.error
    assert result.prompt["2"]["inputs"][STAMP] == ""


def test_the_server_stamps_a_linked_heavy_output_and_its_consumer_gets_every_frame(comfy_server):
    result = comfy_server.run(UNUSED_AB)
    assert result.error is None, result.error
    assert result.prompt["2"]["inputs"][STAMP] == "IMAGE"
    assert int(result.outputs["5"]["text"][0]) == 4
