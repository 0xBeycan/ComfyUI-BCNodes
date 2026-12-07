"""Math Expression's IS_CHANGED, the value ComfyUI's cache keys the node by: the expression itself when it is
deterministic, NaN (never equal, so the node runs on every queue) when it reads a widget through a title (the prompt
is not available to IS_CHANGED) or draws a random value."""

import math


def test_is_changed_is_the_expression_when_deterministic(bcnodes):
    node = bcnodes["math_expression"].MathExpression
    assert node.IS_CHANGED(expression="b > a", a=None, b=None, c=None, prompt={}, extra_pnginfo=None) == "b > a"


def test_is_changed_is_nan_for_a_title_widget_reference(bcnodes):
    node = bcnodes["math_expression"].MathExpression
    assert math.isnan(node.IS_CHANGED(expression="Loader.width", prompt={}, extra_pnginfo=None))


def test_is_changed_is_nan_for_randomchoice(bcnodes):
    node = bcnodes["math_expression"].MathExpression
    assert math.isnan(node.IS_CHANGED(expression="randomchoice(1, 2)"))
