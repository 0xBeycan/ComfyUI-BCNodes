"""The list nodes on the real server: Join Image Lists (In3 exists only on the canvas), Prompt List, Aspect Prompt List
and Show Text, whose list outputs fan out downstream."""

from _prompt import N


def test_join_image_lists_joins_in_slot_order_with_a_canvas_only_input(comfy_server):
    result = comfy_server.run({
        "1": N("EmptyImage", width=64, height=48, batch_size=2, color=0),
        "2": N("EmptyImage", width=32, height=16, batch_size=1, color=0),
        "3": N("EmptyImage", width=8, height=8, batch_size=3, color=0),
        "4": N("BC_JoinImageLists", In1=["1", 0], In2=["2", 0], In3=["3", 0]),
        "5": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["4", 0]),
        "6": N("BC_MathExpression", expression="b", b=["4", 1]),
    })
    # canvas-only In3 validates and executes
    assert result.error is None, result.error
    # Joined keeps slot order
    assert result.outputs["5"]["value"] == [64048, 32016, 8008]
    # Sizes
    assert result.outputs["6"]["value"] == [1, 1, 1]


def test_prompt_list_fans_out_its_two_lists_and_gives_one_help_string(comfy_server):
    result = comfy_server.run({
        "1": N("BC_PromptList", prepend_text="[", multiline_text="one\ntwo\nthree\nfour", append_text="]", start_index=1,
               max_rows=2),
        "2": N("PreviewAny", source=["1", 0]),
        "3": N("PreviewAny", source=["1", 1]),
        "4": N("PreviewAny", source=["1", 2]),
    })
    assert result.error is None, result.error
    assert result.outputs["2"]["text"] == ["[two]", "[three]"]
    assert result.outputs["3"]["text"] == ["two", "three"]
    assert len(result.outputs["4"]["text"]) == 1


def test_aspect_prompt_list_drives_one_latent_per_prompt_at_its_sections_size(comfy_server):
    result = comfy_server.run({
        "1": N("BC_AspectPromptList", prepend_text="[", multiline_text="[64x32]\none\ntwo\n\n[32x48]\nthree",
               append_text="]"),
        "2": N("PreviewAny", source=["1", 0]),
        "3": N("EmptyLatentImage", width=["1", 2], height=["1", 3], batch_size=1),
        "4": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["3", 0]),
    })
    assert result.error is None, result.error
    assert result.outputs["2"]["text"] == ["[one]", "[two]", "[three]"]
    assert result.outputs["4"]["value"] == [64032, 64032, 32048]


def test_show_text_shows_the_list_and_passes_it_on(comfy_server):
    result = comfy_server.run({
        "1": N("BC_PromptList", prepend_text="", multiline_text="x\ny", append_text="", start_index=0, max_rows=10),
        "2": N("BC_ShowText", text=["1", 0]),
        "3": N("PreviewAny", source=["2", 0]),
    })
    assert result.error is None, result.error
    assert result.outputs["2"]["text"] == ["x", "y"]
    assert result.outputs["3"]["text"] == ["x", "y"]
