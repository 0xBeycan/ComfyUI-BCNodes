"""Shared test harness: the package binding, the same for every test.

load_package binds the repo as PKG_NAME and returns a ModuleMap: the eager node modules by short
name, plus any other pack module by its dotted path, imported on first access (m["libs.mask"]).
bind_package is the one place a test puts a module into sys.modules under a name it is given: the
pack itself, never a ComfyUI module (tests/unit/test_comfyui_stand_ins.py). Imports only the
standard library at module level.
"""

import importlib
import os
import sys
import types

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_NAME = "bcnodes_under_test"


class ModuleMap(dict):
    """Modules of one package binding. The eager entries are keyed by node module name
    (m["logic"]); any other key is a dotted path under the package, imported when first read
    (m["libs.mask"] -> <package>.libs.mask)."""

    def __init__(self, package, eager):
        super().__init__(eager)
        self.package = package

    def __missing__(self, key):
        return importlib.import_module(f"{self.package}.{key}")


NODE_MODULES = ("logic", "mask", "image_scale", "lists", "birefnet", "depth_anything", "kandinsky", "downloader",
                "math_expression", "prompt_list", "any_switch", "select_switch", "seed", "show_text", "lm", "claude",
                "image_comparer", "power_lora_loader", "lora_key_fix", "sage_attention", "detail_boost", "everywhere",
                "cond_pipe", "seedvr2", "postfx", "caption_audit", "social_media_export", "image_quality_gate",
                "save_image", "save_image_with_caption", "skin_texture", "frequency_merge", "preflight",
                "qwen_image_shift", "detailer", "vae_loader", "latent_upscale", "dype", "dual_sampler",
                "dual_sampling_shift", "krea2_shift", "krea2_projector", "krea2_stages", "krea2_edit", "krea2_control",
                "krea2_sampler", "vae_degrid", "krea2_identity_edit", "pose", "scheduled_lora",
                "camera")


def load_package():
    """Binds the repo as PKG_NAME (the root __init__ not executed) and imports every node module."""
    m = bind_package(PKG_NAME)
    m.update({name: importlib.import_module(f"{PKG_NAME}.nodes.{name}") for name in NODE_MODULES})
    return m


def bind_package(name):
    """Binds the repo directory as the package `name`, as load_package does (the root __init__
    is not executed), but imports no module: returns a ModuleMap with no eager entries."""
    pkg = types.ModuleType(name)
    pkg.__path__ = [PKG_DIR]
    sys.modules[name] = pkg
    return ModuleMap(name, {})
