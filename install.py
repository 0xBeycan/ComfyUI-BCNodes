"""Installs the prebuilt SageAttention 2.2 wheel for this environment, for Patch Sage Attention.

ComfyUI-Manager (and comfy-cli, which uses it) runs this file with ComfyUI's Python after installing or
updating the pack; it can also be run by hand: `<ComfyUI's python> install.py`.

The wheel is the one the manifest on Hugging Face lists for this platform, Python, torch minor release
and CUDA build (libs/sage_wheels.py); it is checked against its sha256 and installed with --no-deps, so
torch is never touched. Nothing is compiled here. A SageAttention 2.2 that passes a small test call is
left as it is; a 1.x (the plain PyPI package, which gives black images on Qwen-Image and Wan) is removed.
Without a matching wheel nothing is installed and Patch Sage Attention stops with the reason and the
build command (tools/install_sageattention.sh, never run from here). Every problem here is a warning:
the exit code is always 0, so the pack's install never fails because of SageAttention.
"""

import hashlib
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile

PREFIX = "[BCNodes] SageAttention:"
# One small call of the kernel Patch Sage Attention's auto mode runs, in a fresh interpreter (a broken
# extension can crash it); with no visible GPU (a container build) the import alone is checked.
CHECK = """
import torch, sageattention
if torch.cuda.is_available():
    q = torch.randn(1, 2, 256, 128, device="cuda", dtype=torch.bfloat16)
    assert torch.isfinite(sageattention.sageattn_qk_int8_pv_fp16_cuda(q, q, q, tensor_layout="HND")).all()
"""


def say(line):
    print(f"{PREFIX} {line}", flush=True)


def load_wheels():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libs", "sage_wheels.py")
    spec = importlib.util.spec_from_file_location("bcnodes_sage_wheels", path)
    # A .py path always gets a spec with a source loader, a missing file too (exec_module then raises
    # FileNotFoundError); None is the answer for a suffix no loader takes, which this path never has.
    if spec is None or spec.loader is None:
        raise ImportError(f"no source loader for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def installed():
    importlib.invalidate_caches()
    try:
        return importlib.metadata.version("sageattention")
    except importlib.metadata.PackageNotFoundError:
        return None


def works():
    return subprocess.run([sys.executable, "-c", CHECK], capture_output=True, timeout=600).returncode == 0


def package_commands():
    """-> (the uninstall command, the install command without its wheel) with pip of ComfyUI's Python,
    else with uv pointed at it (uv-made venvs have no pip); None without either."""
    if subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True).returncode == 0:
        pip = [sys.executable, "-m", "pip"]
        return pip + ["uninstall", "-y", "sageattention"], pip + ["install", "--no-deps"]
    uv = shutil.which("uv")
    if uv:
        return ([uv, "pip", "uninstall", "--python", sys.executable, "sageattention"],
                [uv, "pip", "install", "--python", sys.executable, "--no-deps"])
    return None


def run(command):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(command[:4])} ... failed: {(result.stderr or result.stdout).strip()[-800:]}")


def download(url, path):
    """-> the sha256 of the file written to `path`."""
    import urllib.request

    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, open(path, "wb") as f:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            f.write(chunk)
    return digest.hexdigest()


def torch_version():
    result = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return result.stdout.strip()


def main():
    wheels = load_wheels()
    try:
        importlib.import_module("torch")  # apart from environment(), which also queries the GPUs
    except Exception as e:
        say(f"WARNING: torch cannot be imported ({type(e).__name__}: {e}); no SageAttention wheel installed.")
        return
    try:
        env = wheels.environment()
    except Exception as e:  # a driver that does not match, a CUDA that does not start
        say(f"WARNING: torch imports, but reading its CUDA build or the GPUs failed ({type(e).__name__}: {e}); "
            "no SageAttention wheel installed.")
        return
    version = installed()
    if version and version.startswith("2.2.") and works():
        say(f"sageattention {version} works on this machine; left as it is.")
        return
    commands = package_commands()
    if commands is None:
        say(f"WARNING: neither pip nor uv is available for {sys.executable}; no SageAttention wheel installed.")
        return
    uninstall, install = commands
    if version and version.startswith("1."):
        run(uninstall)
        say(f"removed sageattention {version} (1.x gives black images on Qwen-Image and Wan).")
        version = None
    try:
        manifest = wheels.manifest_once()
    except Exception as e:
        say(f"WARNING: the list of prebuilt wheels could not be read ({wheels.MANIFEST_URL}: {type(e).__name__}: {e}); "
            "no SageAttention wheel installed.")
        return
    wheel = wheels.matching(manifest, env)
    if wheel is None:
        say(f"no prebuilt SageAttention 2.2 wheel for {wheels.describe(env)} (prebuilt: {wheels.supported(manifest)}). "
            "Patch Sage Attention says how to build it when it runs.")
        return
    uncovered = [c for c in env.capabilities if c not in wheel["archs"]]
    if uncovered:
        say(f"no prebuilt SageAttention 2.2 wheel has kernels for this GPU (sm_{uncovered[0].replace('.', '')}; "
            f"the wheels cover {', '.join(wheel['archs'])}). Patch Sage Attention says how to build it when it runs.")
        return
    before = env.torch_version
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, wheel["filename"])
        say(f"downloading {wheel['filename']}")
        if download(wheel["url"], path) != wheel["sha256"]:
            say(f"WARNING: {wheel['filename']} does not match its sha256; not installed.")
            return
        if version:
            run(uninstall)
        run(install + [path])
    after = torch_version()
    if after != before:
        say(f"WARNING: torch changed from {before} to {after}; this should not happen, please report it.")
    if works():
        say(f"installed sageattention {wheels.wheel_version(wheel)}; restart ComfyUI to use it.")
    else:
        say(f"WARNING: sageattention {wheels.wheel_version(wheel)} is installed but its test call failed on this machine; "
            "Patch Sage Attention says why when it runs.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # never fail the pack's install over SageAttention
        say(f"WARNING: {type(e).__name__}: {e}; the pack is installed without SageAttention.")
