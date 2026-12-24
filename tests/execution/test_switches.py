"""Any Switch and Select Switch on the real server: wildcard links, the fall-through of an empty switch, the lazy option
inputs of which only the selected branch runs; Sampler Select's names through Select Switch."""

from _prompt import N

EMPTY_SWITCH_LINE = ("[BCNodes] Any Switch (node 2): no input holds a value (nothing is connected, or every node "
                     "connected gave none): it gives none, and a following Any Switch takes its next input")


def test_any_switch_falls_through_an_empty_switch_into_an_int_input(comfy_server, log_messages):
    # Node 2 holds no value (as a switch whose sources are muted): it gives None with a console line, and node 3 falls
    # through to its next input.
    result = comfy_server.run({
        "1": N("BC_MathExpression", expression="7"),
        "2": N("BC_AnySwitch"),
        "3": N("BC_AnySwitch", any_01=["2", 0], any_02=["1", 0]),
        "4": N("EmptyImage", width=8, height=8, batch_size=["3", 0], color=0),
        "5": N("BC_MathExpression", expression="a", a=["3", 0]),
        "6": N("BC_MathExpression", expression="a.width", a=["4", 0]),
    })
    # wildcard links validate and execute
    assert result.error is None, result.error
    # an empty switch gives none and the next one falls through to its next input
    assert result.outputs["5"]["value"] == [7]
    # '*' output accepted by an INT input
    assert result.outputs["6"]["value"] == [8]
    # the empty switch's one console line names it
    assert [line for line in log_messages(result) if line.startswith("[BCNodes] Any Switch")] == [EMPTY_SWITCH_LINE]


def test_an_empty_any_switch_feeding_mask_grow_stops_mask_grow_saying_its_input_got_no_value(comfy_server):
    result = comfy_server.run({"1": N("BC_AnySwitch"), "2": N("BC_MaskGrow", mask=["1", 0], invert_mask=False, grow=1,
                                                                blur=1),
                               "3": N("PreviewAny", source=["2", 0])})
    assert result.error is not None
    assert (result.error["node_id"], result.error["exception_message"].strip()) == (
        "2", "MaskGrow: the mask input got no MASK: it is not connected, or the node feeding it gave none.")


def select_prompt(selected, color):
    """Canvas-only option slots, a selected name no static list holds, lazy option inputs: node 2 is option_a's
    branch, node 3 option_b's. Each test its own `color`: which nodes run is read, and the server's cache serves
    nodes another test ran."""
    return {
        "1": N("EmptyImage", width=16, height=8, batch_size=1, color=color),
        "2": N("ImageInvert", image=["1", 0]),
        "3": N("ImageScaleBy", image=["1", 0], upscale_method="nearest-exact", scale_by=2.0),
        "4": N("BC_SelectSwitch", selected=selected, option_a=["2", 0], option_b=["3", 0]),
        "5": N("BC_MathExpression", expression="a.width", a=["4", 0]),
    }


def test_select_switch_gives_the_selected_input_and_runs_only_its_branch(comfy_server):
    result = comfy_server.run(select_prompt("option_b", 0x5E1EC1))
    # canvas-only options and selected validate and execute
    assert result.error is None, result.error
    # the selected input comes out
    assert result.outputs["5"]["value"] == [32]
    # The switch is announced twice: once when it asks for its lazy input, once when it runs.
    assert sorted(set(result.executed)) == ["1", "3", "4", "5"]


def test_select_switch_with_an_unconnected_selection_fails_naming_it_and_runs_no_branch(comfy_server):
    result = comfy_server.run(select_prompt("option_c", 0x5E1EC2))
    assert result.error is not None
    assert "'option_c' has no input connected" in result.error["exception_message"]
    assert "2" not in result.executed and "3" not in result.executed


def test_select_switch_with_an_empty_selection_fails_validation(comfy_server):
    result = comfy_server.run(select_prompt("", 0x5E1EC3))
    assert result.prompt_id is None and result.error is not None


def test_select_switch_selected_driven_by_a_string_output(comfy_server):
    prompt = select_prompt(["6", 0], 0x5E1EC4)
    prompt["6"] = N("PrimitiveString", value="option_a")
    result = comfy_server.run(prompt)
    assert result.error is None, (result.error, result.node_errors)
    assert result.outputs["5"]["value"] == [16]


def test_sampler_select_gives_its_names_through_select_switch_and_to_a_combo_input(comfy_server):
    result = comfy_server.run({
        "1": N("BC_SamplerSelect", sampler_name="euler", scheduler="bc_beta"),
        "2": N("BC_SamplerSelect", sampler_name="lcm", scheduler="simple"),
        "3": N("BC_SelectSwitch", selected="balanced", balanced=["1", 1], sharp=["2", 1]),
        "4": N("PreviewAny", source=["3", 0]),
        "5": N("KSamplerSelect", sampler_name=["2", 0]),
        "6": N("PreviewAny", source=["5", 0]),
    })
    # a COMBO output validates against core's sampler_name list
    assert result.error is None, (result.error, result.node_errors)
    # the selected preset's scheduler, a name core's own list does not hold
    assert result.outputs["4"]["text"] == ["bc_beta"]
