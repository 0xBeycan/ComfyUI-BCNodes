"""The SAM 3 model cache (models/sam3/loader.py): the sam3_model widget lists every file in models/checkpoints, so a
file that is not SAM 3 (an SDXL checkpoint, ...) or holds no text encoder stops at the load with an error naming it,
never cached; a SAM 3 or SAM 3.1 checkpoint (core's SAM31 config subclasses SAM3) is cached and served again.
Core's checkpoint load is a stand-in (no weights) that returns core's model configs.
"""

import types
import weakref

import pytest
import torch


class Base(torch.nn.Module):
    """Stands in for core's BaseModel (a ModelPatcher's .model): its model_config, no weights."""

    def __init__(self, config):
        super().__init__()
        self.model_config = config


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
    loader = bcnodes["models.sam3.loader"]
    monkeypatch.setattr(loader, "path", lambda name: f"/models/checkpoints/{name}")
    loader.unload()
    yield state
    loader.unload()


def test_a_checkpoint_that_is_not_sam3_is_an_error_and_never_cached(bcnodes, loads):
    loader = bcnodes["models.sam3.loader"]
    loads.next = (config("SDXL"), object())
    with pytest.raises(ValueError, match=r"^sdxl\.safetensors is not a SAM 3 checkpoint \(ComfyUI reads it as SDXL\): "
                                         r"pick sam3\.1_multiplex_fp16\.safetensors"):
        loader.load("sdxl.safetensors")
    assert loader._Sam3.model is None and loader._Sam3.name is None
    assert loads.loaded() is None  # the error (its traceback held here) keeps no checkpoint loaded
    loads.next = (config("SAM3"), None)
    with pytest.raises(ValueError, match=r"^sam3_vision\.safetensors holds no SAM 3 text encoder"):
        loader.load("sam3_vision.safetensors")
    assert loader._Sam3.model is None


def test_a_sam3_checkpoint_is_cached(bcnodes, loads):
    loader = bcnodes["models.sam3.loader"]
    clip = object()
    loads.next = (config("SAM31"), clip)
    model, got = loader.load("sam3.1.safetensors")
    assert got is clip and loader.load("sam3.1.safetensors") == (model, clip)
    assert loads.files == ["/models/checkpoints/sam3.1.safetensors"]
