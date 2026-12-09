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


# --- tests-d: the tiny Krea 2, its VAE and seeded random inputs ---


def _tiny_krea2():
    """tests/_tiny_krea2.py (this pack is tests/execution/testing_nodes/bcnodes_testing), loaded by its path: the same
    tiny models the unit tests build."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "_tiny_krea2.py"
    spec = importlib.util.spec_from_file_location("bcnodes_testing_tiny_krea2", path)
    if spec is None or spec.loader is None:  # a .py path always gets a source loader; None means a broken checkout
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TinyKrea2:
    """The tiny Krea 2 of tests/_tiny_krea2.py, loaded by core's diffusion model loader from its state dict."""
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "testing"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def load(self):
        import comfy.sd

        return (comfy.sd.load_diffusion_model_state_dict(_tiny_krea2().krea2_state_dict()),)


class TinyWanVAE:
    """The tiny Wan 2.1 VAE of tests/_tiny_krea2.py, with the weights of `seed`."""
    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"
    CATEGORY = "testing"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"seed": ("INT", {"default": 3})}}

    def load(self, seed):
        import comfy.sd

        return (comfy.sd.VAE(sd=_tiny_krea2().wan_vae_state_dict(seed)),)


class RandomConditioning:
    """A conditioning of `tokens` x `width`, seeded random."""
    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "make"
    CATEGORY = "testing"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"tokens": ("INT", {"default": 8}), "width": ("INT", {"default": 80}),
                             "seed": ("INT", {"default": 0})}}

    def make(self, tokens, width, seed):
        import torch

        return ([[torch.randn(1, tokens, width, generator=torch.Generator().manual_seed(seed)), {}]],)


class RandomLatent:
    """A 5-D latent (one clip of `frames` frames) of `channels` x `height` x `width` cells, seeded random."""
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "make"
    CATEGORY = "testing"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"channels": ("INT", {"default": 16}), "frames": ("INT", {"default": 1}),
                             "height": ("INT", {"default": 12}), "width": ("INT", {"default": 16}),
                             "seed": ("INT", {"default": 0})}}

    def make(self, channels, frames, height, width, seed):
        import torch

        generator = torch.Generator().manual_seed(seed)
        return ({"samples": torch.randn(1, channels, frames, height, width, generator=generator)},)


NODE_CLASS_MAPPINGS.update({"BCTest_TinyKrea2": TinyKrea2, "BCTest_TinyWanVAE": TinyWanVAE,
                            "BCTest_RandomConditioning": RandomConditioning, "BCTest_RandomLatent": RandomLatent})
