"""SAM 3 for this pack's nodes (models/sam3/loader.py over models/shared/sam3.py and the model center): the sam3_model
widget lists every file in models/checkpoints, so a file that is not SAM 3 (an SDXL checkpoint, ...) or holds no text
encoder stops at the load with an error naming it, never held; a SAM 3 or SAM 3.1 checkpoint (core's SAM31 config
subclasses SAM3) is held and served again, one at a time, and the full clear's unload drops it. Core's checkpoint
load is a stand-in (no weights) that returns core's model configs.
"""

import sys
import types
import weakref

import pytest
import torch


class Base(torch.nn.Module):
    """Stands in for core's BaseModel (a ModelPatcher's .model): its model_config and one weight."""

    def __init__(self, config):
        super().__init__()
        self.model_config = config
        self.weight = torch.nn.Parameter(torch.zeros(10))


def config(name):
    """Core's model config `name` (comfy.supported_models) as a load returns it, made without its __init__ (which
    needs a unet config)."""
    import comfy.supported_models

    cls = getattr(comfy.supported_models, name)
    return cls.__new__(cls)


@pytest.fixture
def loads(bcnodes, monkeypatch):
    """The loader with core's checkpoint load stood in for: `loads.next` is (model config, clip) the next checkpoint
    load returns; `loads.files` the files loaded, `loads.loaded` a weak reference to the last model loaded."""
    import comfy.sd

    state = types.SimpleNamespace(files=[], next=None, loaded=None)

    def load_checkpoint_guess_config(path, output_vae=True, output_clip=True):
        state.files.append(path)
        config, clip = state.next
        model = types.SimpleNamespace(model=Base(config))
        state.loaded = weakref.ref(model.model)
        return model, clip, None, None

    monkeypatch.setattr(comfy.sd, "load_checkpoint_guess_config", load_checkpoint_guess_config)
    monkeypatch.setattr(bcnodes["models.sam3.loader"], "path", lambda name: f"/models/checkpoints/{name}")
    return state


def held(bcnodes):
    """The model center's entries: [(kind, real path)]."""
    registry = sys.modules.get(bcnodes["models.shared.center"].REGISTRY)
    return [key[1:] for key in (registry.entries if registry else {})]


def test_a_checkpoint_that_is_not_sam3_is_an_error_and_never_held(bcnodes, loads):
    loader = bcnodes["models.sam3.loader"]
    loads.next = (config("SDXL"), object())
    with pytest.raises(ValueError, match=r"^sdxl\.safetensors is not a SAM 3 checkpoint \(ComfyUI reads it as SDXL\): "
                                         r"pick sam3\.1_multiplex_fp16\.safetensors"):
        loader.load("sdxl.safetensors")
    assert held(bcnodes) == []
    assert loads.loaded() is None  # the error (its traceback held here) keeps no checkpoint loaded
    loads.next = (config("SAM3"), None)
    with pytest.raises(ValueError, match=r"^sam3_vision\.safetensors holds no SAM 3 text encoder"):
        loader.load("sam3_vision.safetensors")
    assert held(bcnodes) == []


def test_a_sam3_checkpoint_is_held_once_and_one_at_a_time(bcnodes, loads):
    loader = bcnodes["models.sam3.loader"]
    clip = types.SimpleNamespace(cond_stage_model=torch.nn.Linear(5, 1, bias=False))
    loads.next = (config("SAM31"), clip)
    model, got = loader.load("sam3.1.safetensors")
    assert got is clip and loader.load("sam3.1.safetensors") == (model, clip)
    assert loads.files == ["/models/checkpoints/sam3.1.safetensors"]
    first = weakref.ref(model.model)
    del model, got
    loads.next = (config("SAM3"), clip)
    loader.load("sam3.safetensors")
    assert first() is None  # another checkpoint drops the one held
    assert held(bcnodes) == [("sam3", "/models/checkpoints/sam3.safetensors")]
    assert loader.unload() == {"sam3.safetensors": 40 + 20}  # the model's 10 and the text encoder's 5 float32s
    assert held(bcnodes) == [] and loader.unload() == {}


def test_a_checkpoint_the_other_pack_holds_without_a_text_encoder_is_an_error_here(bcnodes, loads):
    """ComfyUI-BCVideoNodes' tracker loads a SAM 3 checkpoint without asking for its text encoder: the center holds
    it, and this pack's text prompts get the error instead of a None clip."""
    loads.next = (config("SAM3"), None)
    bcnodes["models.shared.sam3"].load("/models/checkpoints/sam3_vision.safetensors")
    with pytest.raises(ValueError, match=r"^sam3_vision\.safetensors holds no SAM 3 text encoder"):
        bcnodes["models.sam3.loader"].load("sam3_vision.safetensors")
    assert loads.files == ["/models/checkpoints/sam3_vision.safetensors"]  # served from the center, not loaded again
