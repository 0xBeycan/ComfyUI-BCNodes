"""The execution tests' own nodes, as ComfyUI's tests/execution/testing_nodes: loaded by the test server beside the
pack (tests/execution/conftest.py), never by a user's ComfyUI. A node here gives a prompt what no core node gives (a
value of a pack type, a probe of what the pack passes on)."""

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}


# --- tests-c: Cond Pipe's makers and keepers (tests/execution/test_cond_pipe.py) ---

class MakeCond:
    """A CONDITIONING whose tensor holds `tag`."""

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "make"
    CATEGORY = "testing"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"tag": ("INT", {"default": 0})}}

    def make(self, tag):
        import torch

        return ([[torch.full((1, 2, 4), float(tag)), {}]],)


class KeepCond:
    """An output node: shows `name` and the tag the CONDITIONING it gets holds."""

    RETURN_TYPES = ()
    FUNCTION = "keep"
    OUTPUT_NODE = True
    CATEGORY = "testing"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",), "name": ("STRING", {"default": ""})}}

    def keep(self, conditioning, name):
        return {"ui": {"text": [name, str(int(conditioning[0][0].flatten()[0]))]}}


NODE_CLASS_MAPPINGS.update({"BCTest_MakeCond": MakeCond, "BCTest_KeepCond": KeepCond})
