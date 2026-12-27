"""Import-time gate for ComfyUI-BCNodes.

Run from anywhere with a Python that has torch and numpy:

    python tests/test_import_time.py

Measures, with torch and numpy already loaded (ComfyUI has them loaded long
before custom nodes are imported):

  * the whole package, once, in this process — must stay under BUDGET_S and
    must not pull in any of the HEAVY modules;
  * each module of nodes/, pipelines/, models/ and libs/ on its own, cold, in a
    fresh subprocess whose sys.path does not hold the repo root
    (PYTHONSAFEPATH=1), as under ComfyUI: an absolute `import libs` fails here
    too instead of passing by accident;
  * each module of nodes/ loads no pack module outside nodes/ beyond its EAGER
    entry: a node module imports its pipeline, model and lib modules inside the
    methods that use them, so the package import reads and compiles only nodes/
    and what runs at registration (on a cold start, with no bytecode cached,
    every module read is compiled first);
  * the registered node keys, and the root docstring's node list against them.

Exits non-zero when the budget, the heavy-module rule, the eager-import rule,
the node keys or the docstring's node list is broken.
"""

import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import types

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_NAME = "bcnodes_under_test"
BUDGET_S = 0.1
LAYERS = ("nodes", "pipelines", "models", "libs")
# Node modules the walk must find (the registered nodes live in them).
NODE_MODULES = ["logic", "mask", "image_scale", "lists", "birefnet", "depth_anything", "kandinsky", "downloader", "math_expression", "prompt_list", "any_switch", "select_switch", "seed", "show_text",
                "lm", "claude", "image_comparer", "power_lora_loader", "lora_key_fix", "sage_attention", "detail_boost", "everywhere", "cond_pipe", "seedvr2",
                "postfx", "camera", "caption_audit", "social_media_export", "image_quality_gate", "save_image", "save_image_with_caption", "skin_texture",
                "frequency_merge", "preflight", "qwen_image_shift", "detailer", "vae_loader", "latent_upscale", "dype", "dual_sampler",
                "dual_sampling_shift", "krea2_shift", "krea2_projector", "krea2_stages", "krea2_edit", "krea2_control", "krea2_sampler", "vae_degrid",
                "krea2_identity_edit", "pose", "scheduled_lora"]
HEAVY = [
    "transformers", "timm", "scipy", "cv2", "PIL", "huggingface_hub",
    "safetensors", "kornia", "einops", "torchvision", "folder_paths",
    "yaml", "postfx", "caption_audit", "anthropic",
]
# The pack modules outside nodes/ a node module may load at import, with the reason. The Process
# Monitor registers its routes and the full-clear hook at import and starts there when it is on.
EAGER = {
    "nodes.process_monitor": {
        "libs", "libs.download", "libs.memory_sources", "libs.tensor_census",
        "pipelines", "pipelines.process_monitor", "pipelines.process_monitor.blackbox", "pipelines.process_monitor.clear",
        "pipelines.process_monitor.hook", "pipelines.process_monitor.monitor", "pipelines.process_monitor.settings",
    },
}


def bind_package(execute_init):
    """Registers the repo directory as a package under PKG_NAME, the way
    ComfyUI does for custom_nodes. With execute_init=False only the package
    object is created, so a single node module can be imported alone."""
    if execute_init:
        spec = importlib.util.spec_from_file_location(
            PKG_NAME, os.path.join(PKG_DIR, "__init__.py"), submodule_search_locations=[PKG_DIR]
        )
        # A .py path always gets a spec with a source loader, a missing file too (exec_module then raises
        # FileNotFoundError); None is the answer for a suffix no loader takes, which this path never has.
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {os.path.join(PKG_DIR, '__init__.py')}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[PKG_NAME] = module
        spec.loader.exec_module(module)
        return module
    module = types.ModuleType(PKG_NAME)
    module.__path__ = [PKG_DIR]
    sys.modules[PKG_NAME] = module
    return module


def layer_modules():
    """Every module of the four layers as a dotted path under the package, packages
    (their __init__.py) included, in walk order."""
    found = []
    for layer in LAYERS:
        for dirpath, dirnames, filenames in os.walk(os.path.join(PKG_DIR, layer)):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for f in sorted(filenames):
                if f.endswith(".py"):
                    parts = os.path.relpath(os.path.join(dirpath, f), PKG_DIR)[:-3].split(os.sep)
                    found.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return found


def time_module(module):
    code = (
        "import sys, time; import torch, numpy\n"
        f"sys.path.insert(0, {json.dumps(os.path.dirname(os.path.abspath(__file__)))})\n"
        "import test_import_time as t\n"
        "t.bind_package(execute_init=False)\n"
        "before = set(sys.modules)\n"
        "t0 = time.perf_counter()\n"
        f"import importlib; importlib.import_module(t.PKG_NAME + '.{module}')\n"
        "dt = time.perf_counter() - t0\n"
        "heavy = sorted(m for m in set(sys.modules) - before if m.split('.')[0] in t.HEAVY)\n"
        "pack = sorted(m[len(t.PKG_NAME) + 1:] for m in set(sys.modules) - before if m.startswith(t.PKG_NAME + '.'))\n"
        "print(__import__('json').dumps({'seconds': dt, 'heavy': heavy, 'pack': pack}))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PKG_DIR,
                         env={**os.environ, "PYTHONSAFEPATH": "1"})
    if out.returncode != 0:
        raise RuntimeError(f"{module} failed to import:\n{out.stderr}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    import numpy  # noqa: F401  (imported for its effect: the package is timed with numpy loaded, as under ComfyUI)
    import torch  # noqa: F401  (imported for its effect: the package is timed with torch loaded, as under ComfyUI)

    failures = []

    before = set(sys.modules)
    t0 = time.perf_counter()
    pkg = bind_package(execute_init=True)
    package_s = time.perf_counter() - t0
    heavy = sorted(m for m in set(sys.modules) - before if m.split(".")[0] in HEAVY)
    pack = [m for m in set(sys.modules) - before if m.startswith(PKG_NAME + ".")]

    print(f"package import loads {len(pack)} pack modules")
    print(f"{'module':<28}{'import (s)':>12}  heavy imports")
    print(f"{'package':<28}{package_s:>12.4f}  {', '.join(heavy) or '-'}")
    if package_s > BUDGET_S:
        failures.append(f"package import took {package_s:.3f}s (budget {BUDGET_S}s)")
    if heavy:
        failures.append(f"package import pulled in heavy modules: {', '.join(heavy)}")

    modules = layer_modules()
    missing = [name for name in NODE_MODULES if f"nodes.{name}" not in modules]
    if missing:
        failures.append(f"node modules not found under nodes/: {', '.join(missing)}")
    for module in modules:
        r = time_module(module)
        print(f"{module:<28}{r['seconds']:>12.4f}  {', '.join(r['heavy']) or '-'}")
        if r["heavy"]:
            failures.append(f"{module} pulled in heavy modules: {', '.join(r['heavy'])}")
        if module.startswith("nodes."):
            eager = sorted(m for m in r["pack"] if m != "nodes" and not m.startswith("nodes.") and m not in EAGER.get(module, set()))
            if eager:
                failures.append(f"{module} imports at module level what its methods should import: {', '.join(eager)}")

    expected = {
        "BC_LogicBoolean", "BC_IsMaskEmpty", "BC_MaskFillHoles", "BC_MaskGrow", "BC_DrawMaskOnImage", "BC_BlockifyMask",
        "BC_RepeatMaskBatch", "BC_SAM3Detect", "BC_ImageScaleByAspectRatio", "BC_ImageResize", "BC_VAEDeGrid",
        "BC_JoinImageLists", "BC_BiRefNetRemoveBackground", "BC_DepthAnythingV2", "BC_PoseConfig", "BC_PoseDetection", "BC_KandinskyImageUpscale", "BC_AutoModelDownloader",
        "BC_MathExpression", "BC_PromptList", "BC_AspectPromptList", "BC_AnySwitch", "BC_SelectSwitch", "BC_SamplerSelect", "BC_Seed", "BC_ShowText",
        "BC_QwenLM", "BC_LMConfig", "BC_LMLoader", "BC_Claude", "BC_ClaudeConfig",
        "BC_ImageComparer", "BC_PowerLoraLoader", "BC_UnmergedPowerLoraLoader", "BC_LoraLoaderKeyFix", "BC_UnmergedLoraLoader", "BC_ScheduledLoraLoader", "BC_ScheduledLoraStack", "BC_VAELoader", "BC_LatentUpscale", "BC_PatchSageAttention", "BC_DetailBoost", "BC_QwenImageShift", "BC_Krea2Shift", "BC_Krea2ProjectorScale", "BC_KreaDualResolutionSelector", "BC_KreaTwoStageSampler", "BC_KreaThreeStageSampler", "BC_TextEncodeKrea2OstrisEdit", "BC_Krea2OstrisEditModelPatch", "BC_Krea2EditModelPatch", "BC_Krea2EditGroundedEncode", "BC_Krea2ControlLoRALoader", "BC_Krea2ControlImageEncode", "BC_Krea2ControlApply", "BC_Krea2Control", "BC_Krea2Sampler", "BC_DualSamplingShift", "BC_DyPEPatcher", "BC_DyPEConfig", "BC_DualSampler", "BC_AnythingEverywhere", "BC_FastGroupsBypasser",
        "BC_CondPipePack", "BC_CondPipeUnpack",
        "BC_SeedVR2Resize", "BC_SeedVR2VAEEncode", "BC_SeedVR2VAEDecode", "BC_SeedVR2PostProcess",
        "BC_SeedVR2PreprocessCompact", "BC_SeedVR2PostProcessCompact", "BC_SeedVR2FramingDownscale", "BC_SeedVR2ChunkSize",
        "BC_SeedVR2TemporalSplit", "BC_SeedVR2TemporalMerge",
        "BC_PostFxApply", "BC_PostFxTheme", "BC_PostFxCustomLook", "BC_PostFxLut", "BC_PostFxSignatureSheet", "BC_CameraLook",
        "BC_CaptionAudit", "BC_SocialMediaExport", "BC_ImageQualityGate", "BC_SaveImage", "BC_SaveImageWithCaption", "BC_SkinTexture",
        "BC_FrequencyMerge", "BC_Detailer", "BC_FaceDetailer",
        "BC_PreFlightObserve", "BC_PreFlightReport", "BC_PreFlightOutcome", "BC_PreFlightCalibrate",
    }
    registered = set(pkg.NODE_CLASS_MAPPINGS)
    if registered != expected:
        failures.append(f"NODE_CLASS_MAPPINGS keys differ: missing={sorted(expected - registered)} extra={sorted(registered - expected)}")
    print(f"\nregistered: {', '.join(sorted(registered))}")
    # the root docstring's node list: one line per registered key, plus the frontend-only BC_AutoBypass
    listed = set(re.findall(r"^    (BC_\w+) ", pkg.__doc__ or "", re.MULTILINE)) - {"BC_AutoBypass"}
    if listed != registered:
        failures.append(f"the root __init__ docstring's node list differs: missing={sorted(registered - listed)} "
                        f"extra={sorted(listed - registered)}")

    if failures:
        print("\nFAIL")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("\nOK")


if __name__ == "__main__":
    main()
