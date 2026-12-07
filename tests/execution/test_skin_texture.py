"""Skin Texture on the real server with a connected mask: no SAM 3 needed; the IMAGE and MASK outputs validate
downstream and the node is deterministic in its inputs."""

from _prompt import N


def test_skin_texture_on_a_connected_mask_gives_an_image_and_a_mask_and_is_cached(comfy_server, run_twice):
    sam3 = comfy_server.get("/object_info/BC_SkinTexture")["BC_SkinTexture"]["input"]["required"]["sam3_model"][1]["default"]
    first, executed = run_twice({
        "1": N("EmptyImage", width=96, height=64, batch_size=1, color=10329501),
        "2": N("SolidMask", value=1.0, width=96, height=64),
        "3": N("BC_SkinTexture", image=["1", 0], sam3_model=sam3, texture=0.5, detail=0.6, pore_scale=1.0, feather=4,
               seed=1, threshold=0.5, mask=["2", 0]),
        "4": N("BC_MathExpression", expression="a.width", a=["3", 0]),
        "5": N("BC_IsMaskEmpty", mask=["3", 1]),
        "6": N("PreviewAny", source=["5", 0]),
    })
    # runs on a connected mask, outputs an image and a non-empty mask
    assert first.outputs["4"]["value"] == [96] and first.outputs["6"]["text"] == ["False"]
    # cached on the second queue
    assert executed == []
