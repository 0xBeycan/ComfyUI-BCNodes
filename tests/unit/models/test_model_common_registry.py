"""models/common/registry.py: a family's names in registration order; a name registered twice is a
ValueError; get gives the entry, a KeyError for an unknown name and a TypeError naming the family and
the entry for one that is not of the family's class (a function family's class is the Protocol of its
call, which any callable passes); every entry the pack registers passes get; filling the registry
does not load models/common/dype.py.
"""

import functools
import os
import subprocess
import sys

import pytest

import _harness


@pytest.fixture
def registry(bcnodes, monkeypatch):
    registry = bcnodes["models.common.registry"]
    monkeypatch.setattr(registry, "_FAMILIES", {family: dict(members) for family, members in registry._FAMILIES.items()})
    return registry


def test_every_entry_the_pack_registers_passes_get(registry):
    families = (registry.MATTING, registry.POSE, registry.DEPTH, registry.LM_FAMILY, registry.LM_BACKEND, registry.VAE,
                registry.LATENT_UPSCALE, registry.DYPE)
    assert all(registry.names(family) for family in families)
    for family in families:
        for name in registry.names(family):
            registry.get(family, name)


def test_names_get_and_a_second_registration(registry):
    def load(path):
        return object(), ""

    registry.register(registry.VAE, "Test VAE", load)
    registry.register(registry.VAE, "Test VAE 2", functools.partial(load))
    assert registry.names(registry.VAE)[-2:] == ["Test VAE", "Test VAE 2"]
    assert registry.get(registry.VAE, "Test VAE") is load
    with pytest.raises(ValueError, match="vae model 'Test VAE' is already registered"):
        registry.register(registry.VAE, "Test VAE", load)
    with pytest.raises(KeyError, match="Missing"):
        registry.get(registry.VAE, "Missing")


@pytest.mark.parametrize("family, kind", [("VAE", "VAELoader"), ("DEPTH", "DepthLoader"),
                                          ("LATENT_UPSCALE", "LatentUpscaler"), ("LM_FAMILY", "LMFamily"),
                                          ("LM_BACKEND", "LMBackend"), ("DYPE", "Adapter")])
def test_an_entry_of_another_class_is_a_type_error(registry, family, kind):
    family = getattr(registry, family)
    registry._FAMILIES[family]["wrong"] = 3  # put in past register, which the type checker guards
    with pytest.raises(TypeError, match=f"the {family.key} entry 'wrong' is of type int, not {kind}$"):
        registry.get(family, "wrong")


def test_filling_the_registry_leaves_dype_unloaded():
    """models/__init__ (every model package registered) in a fresh process: models/common/dype.py is not loaded,
    the DyPE adapters import its ConfigValues for the type checker only; it loads at the first DyPE use."""
    code = (f"import importlib, sys\nsys.path.insert(0, {os.path.dirname(_harness.__file__)!r})\nimport _harness\n"
            "_harness.bind_package('bcnodes_fill')\nimportlib.import_module('bcnodes_fill.models')\n"
            "print('bcnodes_fill.models.common.dype' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"
