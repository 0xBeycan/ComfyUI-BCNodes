"""Cond Pipe Pack -> Unpack through ComfyUI's executor in this process (comfy_runtime), with two test-only nodes: one
makes a CONDITIONING, an output node keeps the one it gets. Every slot reaches its keeper as the object its maker
returned: the pipe passes the conditionings on, never a copy."""

import torch
from _prompt import N

SLOTS = ("positive", "negative", "cn_positive", "cn_negative")


def test_every_slot_reaches_its_keeper_as_the_object_its_maker_returned(comfy_runtime, monkeypatch):
    import nodes

    made, kept = {}, {}

    class MakeCond:
        """A CONDITIONING whose tensor holds `tag`."""
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"tag": ("INT", {"default": 0})}}

        def make(self, tag):
            made[tag] = [[torch.full((1, 2, 4), float(tag)), {}]]
            return (made[tag],)

    class KeepCond:
        """An output node: keeps the CONDITIONING it gets under `name`."""
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"conditioning": ("CONDITIONING",), "name": ("STRING", {"default": ""})}}

        def keep(self, conditioning, name):
            kept[name] = conditioning
            return {}

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_MakeCond", MakeCond)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "BCTest_KeepCond", KeepCond)
    prompt = {"10": N("BC_CondPipePack", **{name: [str(i + 1), 0] for i, name in enumerate(SLOTS)}),
              "11": N("BC_CondPipeUnpack", pipe=["10", 0])}
    for i, name in enumerate(SLOTS):
        prompt[str(i + 1)] = N("BCTest_MakeCond", tag=i + 1)
        prompt[str(i + 21)] = N("BCTest_KeepCond", conditioning=["11", i], name=name)
    executor, valid = comfy_runtime.run(prompt)
    assert valid[0] and executor.success, valid[1]
    assert sorted(kept) == sorted(SLOTS)
    assert all(kept[name] is made[i + 1] for i, name in enumerate(SLOTS))
