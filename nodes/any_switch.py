"""BC_AnySwitch (Any Switch)

Any number of wildcard inputs (any_01, any_02, ... — the slots are added by
web/js/any_switch.js); the first one that is connected and not None comes
out. None of them holding a value (nothing connected, or each node connected
gave none, as a switch whose sources are muted) is a normal state in a chain:
the node gives None, with one console line naming it, so a following Any
Switch takes its next input, and a node that needs the value stops with its
own message (common.require_input).
"""

import logging
import re

from .common import ANY, FlexibleOptionalInputType, slot_index

_SLOT = re.compile(r"^any_(\d+)$")


class AnySwitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": FlexibleOptionalInputType(ANY),
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("*",)
    FUNCTION = "switch"
    CATEGORY = "BCNodes/logic"
    SEARCH_ALIASES = ['BCNodes', 'any switch', 'switch', 'fallback']

    def switch(self, unique_id=None, **kwargs):
        for name in sorted(kwargs, key=lambda name: slot_index(_SLOT, name)):
            if _SLOT.match(name) and kwargs[name] is not None:
                return (kwargs[name],)
        logging.info("[BCNodes] Any Switch (node %s): no input holds a value (nothing is connected, or every node "
                     "connected gave none): it gives none, and a following Any Switch takes its next input", unique_id)
        return (None,)


NODE_CLASS_MAPPINGS = {
    "BC_AnySwitch": AnySwitch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_AnySwitch": "Any Switch",
}
