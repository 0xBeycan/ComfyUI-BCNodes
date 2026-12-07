"""Shared test harness: the ComfyUI stubs and the package binding.

PKG_DIR, PKG_NAME, stub_comfy and load_package are tests/test_nodes.py's harness, moved here
verbatim so every test binds the pack the same way. load_package now returns a ModuleMap: the
same eager node modules by short name, plus any other pack module by its dotted path, imported
on first access (m["libs.mask"]), so a later move edits one access line instead of a module
list. Imports only the standard library at module level (stub_comfy imports torch when called).
"""

import importlib
import os
import sys
import types

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_NAME = "bcnodes_under_test"


def stub_comfy(tmp):
    fp = types.ModuleType("folder_paths")
    fp.models_dir = os.path.join(tmp, "models")
    fp.get_user_directory = lambda: os.path.join(tmp, "user")
    fp.folder_names_and_paths = {}

    def add_model_folder_path(name, path, is_default=False):
        paths = fp.folder_names_and_paths.setdefault(name, ([], set()))[0]
        if path not in paths:  # as core: a folder is kept once
            paths.append(path)

    def get_folder_paths(name):
        return list(fp.folder_names_and_paths[name][0])  # as core: a copy; KeyError for an unknown key

    def get_full_path(name, filename):
        for p in fp.folder_names_and_paths.get(name, ([], set()))[0]:
            f = os.path.join(p, filename)
            if os.path.isfile(f):
                return f
        return None

    fp.add_model_folder_path = add_model_folder_path
    fp.get_folder_paths = get_folder_paths
    fp.get_full_path = get_full_path
    fp.get_filename_list = lambda name: []
    fp.get_output_directory = lambda: os.path.join(tmp, "output")
    fp.get_temp_directory = lambda: os.path.join(tmp, "temp")

    def get_save_image_path(filename_prefix, output_dir, image_width=0, image_height=0):
        subfolder, filename = os.path.split(os.path.normpath(filename_prefix))
        full_output_folder = os.path.join(output_dir, subfolder)
        return full_output_folder, filename, 1, subfolder, filename_prefix

    fp.get_save_image_path = get_save_image_path
    sys.modules["folder_paths"] = fp

    comfy = types.ModuleType("comfy")
    cli_args = types.ModuleType("comfy.cli_args")
    cli_args.args = types.SimpleNamespace(disable_metadata=False)
    mm = types.ModuleType("comfy.model_management")
    cu = types.ModuleType("comfy.utils")
    import torch

    mm.get_torch_device = lambda: torch.device("cpu")
    mm.unet_offload_device = lambda: torch.device("cpu")
    mm.vae_device = lambda: torch.device("cpu")
    mm.soft_empty_cache = lambda: None
    mm.load_models_gpu = lambda models, **kw: None
    mm.get_free_memory = lambda device=None, torch_free_too=False: 2 ** 40
    mm.unload_all_models = lambda: None
    mm.get_total_memory = lambda dev=None, torch_total_too=False: 32 * 2 ** 30

    import contextlib
    mm.cuda_device_context = lambda device: contextlib.nullcontext()

    # comfy.ldm.seedvr: what the SeedVR2 decode / post-process nodes import lazily.
    ldm = types.ModuleType("comfy.ldm")
    seedvr = types.ModuleType("comfy.ldm.seedvr")
    constants = types.ModuleType("comfy.ldm.seedvr.constants")
    constants.BYTEDANCE_VAE_SCALING_FACTOR = 0.9152
    constants.BYTEDANCE_VAE_SHIFTING_FACTOR = 0.0
    # The VAE memory figures of ComfyUI 0.44's comfy/ldm/seedvr/constants.py.
    constants.SEEDVR2_ENCODE_FIXED_BYTES = 576 * 1024 ** 2
    constants.SEEDVR2_ENCODE_BYTES_PER_PIXEL = 2550
    constants.SEEDVR2_DECODE_FIXED_BYTES = 384 * 1024 ** 2
    constants.SEEDVR2_DECODE_BYTES_PER_FRAME_PIXEL = 3150
    constants.SEEDVR2_CACHE_BYTES_PER_FRAME_PIXEL = 6200
    constants.SEEDVR2_EAGER_ENCODE_FACTOR = 3
    constants.SEEDVR2_EAGER_DECODE_FACTOR = 5
    vae_mod = types.ModuleType("comfy.ldm.seedvr.vae")
    vae_mod._eager_factor = lambda dtype, factor: 1 if dtype == torch.float16 else factor * dtype.itemsize / 2  # vae.py

    class MemoryState:
        DISABLED, INITIALIZING, ACTIVE = 0, 1, 2

    class CausalMemoryCache(dict):
        """Core's causal cache of one sliced encode or decode; `made` holds every one a flow made."""

        made = []

        def __init__(self, offload=False):
            super().__init__()
            self.offload, self.freed = offload, False
            CausalMemoryCache.made.append(self)

        def free(self):
            self.clear()
            self.freed = True

    vae_mod.MemoryState = MemoryState
    vae_mod.CausalMemoryCache = CausalMemoryCache
    vae_mod._offload_caches_for = lambda frame_pixels: False
    color_fix = types.ModuleType("comfy.ldm.seedvr.color_fix")
    color_fix.lab_color_transfer = lambda content, style: content
    color_fix.wavelet_color_transfer = lambda content, style: content
    color_fix.adain_color_transfer = lambda content, style: style
    for name, mod in (("comfy.ldm", ldm), ("comfy.ldm.seedvr", seedvr), ("comfy.ldm.seedvr.constants", constants),
                      ("comfy.ldm.seedvr.vae", vae_mod), ("comfy.ldm.seedvr.color_fix", color_fix)):
        sys.modules[name] = mod

    class ProgressBar:
        def __init__(self, total):
            pass

        def update(self, n):
            pass

        def update_absolute(self, value, total=None, preview=None):
            pass

    cu.ProgressBar = ProgressBar
    # comfy.samplers: the sampler and scheduler lists a sampling node's INPUT_TYPES reads (the Detailers).
    samplers = types.ModuleType("comfy.samplers")
    samplers.KSampler = type("KSampler", (), {"SAMPLERS": ["euler"], "SCHEDULERS": ["simple"]})
    comfy.samplers = samplers
    sys.modules["comfy.samplers"] = samplers
    # comfy.model_patcher: what the pack's own model caches read of the ModelPatcher they keep their module in.
    model_patcher = types.ModuleType("comfy.model_patcher")

    class ModelPatcher:
        def __init__(self, model, load_device, offload_device, size=0, **kwargs):
            self.model, self.load_device, self.offload_device = model, load_device, offload_device

    model_patcher.ModelPatcher = model_patcher.CoreModelPatcher = ModelPatcher
    comfy.model_patcher = model_patcher
    sys.modules["comfy.model_patcher"] = model_patcher
    comfy.model_management = mm
    comfy.utils = cu
    comfy.cli_args = cli_args
    sys.modules["comfy"] = comfy
    sys.modules["comfy.cli_args"] = cli_args
    sys.modules["comfy.model_management"] = mm
    sys.modules["comfy.utils"] = cu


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
                "krea2_sampler", "vae_degrid", "krea2_identity_edit", "pose", "scheduled_lora")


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
