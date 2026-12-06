"""A widget's value in an executed prompt (ComfyUI's API prompt: plain dicts), a link followed through the nodes that
pass on one of their own widgets: Save Image's linked keys and job data, Emulate's linked widgets. Strings and dicts
only; nothing here imports ComfyUI."""


def is_link(value):
    """A link ([source node id, output slot]) in the prompt: a widget converted to an input and wired;
    comfy_execution.graph_utils.is_link, restated (libs import nothing from ComfyUI)."""
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], (int, float))


# Nodes whose output is one of their own widgets, unchanged: core's primitive nodes and the pack's Seed (its -1, a
# new seed each run, is drawn only when it runs). The frontend's Reroutes and widget primitives never reach the
# executed prompt (a link through them names the node behind them, a primitive's value is written into its
# targets) and a subgraph arrives flattened ("outer:inner" ids), so a link that reaches one of these holds its value.
VALUE_NODES = {"PrimitiveInt": "value", "PrimitiveFloat": "value", "PrimitiveString": "value",
               "PrimitiveStringMultiline": "value", "PrimitiveBoolean": "value", "BC_Seed": "seed"}
SEED_EACH_RUN = -1


def widget_value(value, prompt):
    """A widget's value in the executed `prompt` as the run gets it: (value, None), a link followed through the
    VALUE_NODES it comes from (a chain of them too) to the widget they pass on; or (None, where) for a value that
    exists only at run time, `where` naming the node the link stops at and why."""
    seen = set()
    while is_link(value):
        source = str(value[0])
        node = prompt.get(source)
        if not isinstance(node, dict):
            return None, f"node #{source}, which is not in the prompt"
        class_type = node.get("class_type")
        widget = VALUE_NODES.get(class_type)
        inputs = node.get("inputs") or {}
        if widget is None or widget not in inputs:
            return None, f"node #{source} ({class_type}), whose value exists only at run time"
        if source in seen:
            return None, f"node #{source} ({class_type}), a loop of links"
        seen.add(source)
        value = inputs[widget]
        if class_type == "BC_Seed" and value == SEED_EACH_RUN:
            return None, f"node #{source} (BC_Seed at -1: a new seed each run), whose value exists only at run time"
    return value, None
