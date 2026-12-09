"""Math Expression on the real server: its language, an empty expression, a blocked output, and what the server's
cache does with it: the expression decides whether a second queue runs it again."""

from _prompt import N


def test_math_expression_language(comfy_server):
    result = comfy_server.run({
        "1": N("BC_MathExpression", expression="2"),
        "2": N("BC_MathExpression", expression="5"),
        "3": N("EmptyLatentImage", width=128, height=64, batch_size=1),
        "4": N("BC_MathExpression",
               expression="iif(b > a and not (a == 3), max(a, b) ** 2 + floor(7 / 2) + c.width - c.height, -1)",
               a=["1", 0], b=["2", 0], c=["3", 0]),
        "5": N("BC_MathExpression",
               expression="round(sqrt(b) * 100) + int(a / 2) + min(1, 2, 3) + abs(-4) + pow(2, 3) + ceil(0.2)",
               a=["1", 0], b=["2", 0]),
        "6": N("BC_MathExpression", expression=""),
    })
    assert result.error is None, result.error
    # iif / compare / bool / pow / floor / latent size
    assert result.outputs["4"]["value"] == [25 + 3 + 128 - 64]
    # round / sqrt / int / min / abs / pow / ceil
    assert result.outputs["5"]["value"] == [224 + 1 + 1 + 4 + 8 + 1]
    # empty expression, nothing linked: runs, no value shown
    assert result.outputs["6"]["value"] == []


def test_an_empty_expression_on_a_linked_output_stops_the_node_it_feeds(comfy_server):
    # a number from an empty expression, with nothing to give: blocked (core's ExecutionBlocker), so the node it feeds
    # stops with the message
    result = comfy_server.run({
        "9": N("SolidMask", value=1.0, width=96, height=48),
        "1": N("BC_MathExpression", expression=" "),
        "2": N("BC_MathExpression", expression="1", a=["1", 1]),
        "3": N("PreviewAny", source=["9", 0]),
    })
    assert result.error is not None
    assert (result.error["node_id"], result.error["exception_message"]) == (
        "2", "Execution Blocked: Math Expression: the expression is empty. Write one, or unlink Math Expression's INT "
             "and FLOAT outputs.")


def test_b_greater_than_a_through_logic_boolean_is_cached_down_to_the_last_node(run_twice):
    # "b > a" over Get Image Size, through Logic Boolean into a consumer (the shape of a switch feeding a sampler)
    first, executed = run_twice({
        "1": N("EmptyImage", width=48, height=64, batch_size=1, color=0),
        "2": N("GetImageSize", image=["1", 0]),
        "3": N("BC_MathExpression", expression="b > a", a=["2", 0], b=["2", 1]),
        "4": N("BC_LogicBoolean", boolean=["3", 1]),
        "5": N("EmptyLatentImage", width=64, height=64, batch_size=["4", 2]),
        "6": N("BC_MathExpression", expression="a.width", a=["5", 0]),
    })
    # 'b > a' evaluates through Logic Boolean
    assert first.outputs["3"]["value"] == [1] and first.outputs["6"]["value"] == [64]
    # 'b > a' -> LogicBoolean -> consumer, all cached on the second queue
    assert executed == []


def test_randomint_reruns_itself_and_its_consumer(run_twice):
    _, executed = run_twice({"1": N("BC_MathExpression", expression="randomint(0, 10)"),
                             "2": N("PreviewAny", source=["1", 0])})
    assert executed == ["1", "2"]
