"""Prebuilt SageAttention 2.2 wheels: the manifest on Hugging Face, this environment's key in it, and
the install advice Patch Sage Attention stops with when SageAttention cannot run here.

The manifest (`MANIFEST_URL`) lists one entry per wheel: filename, url, sha256, platform, python ("3.12"),
torch (the minor release, "2.10"), cuda (torch's CUDA build, "cu128"), archs (compute capabilities with
kernels, "8.9") and tested_gpus. A wheel is built against one torch minor release and one CUDA build,
so an environment matches only on all four of platform, python, torch and cuda.

The pack's install.py (run by ComfyUI-Manager with ComfyUI's Python, outside ComfyUI) loads this file by
path: only the standard library at module level, torch imported inside the functions that read it.
"""

import dataclasses
import importlib.metadata
import json
import os
import platform
import shlex
import sys
from typing import Optional

REPO_URL = "https://huggingface.co/beycanai/sageattention-wheels"
MANIFEST_URL = REPO_URL + "/resolve/main/manifest.json"
PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTALLER = os.path.join(PACK_DIR, "install.py")
BUILD_SCRIPT = os.path.join(PACK_DIR, "tools", "install_sageattention.sh")


@dataclasses.dataclass(frozen=True)
class Environment:
    """What a wheel has to match, read from the running Python and its torch."""
    platform: str                # the wheels' platform tag, "linux_x86_64"
    python: str                  # "3.12"
    torch: str                   # the minor release, "2.10"
    torch_version: str           # as torch reports it, "2.10.0+cu128"
    cuda: Optional[str]          # torch's CUDA build, "cu128"; None for a build without CUDA or without that tag
    capabilities: tuple = ()     # the visible GPUs' compute capabilities, "8.9"
    cuda_version: Optional[str] = None  # the CUDA torch was built with ("12.9"; torch.version.cuda), None without CUDA


def cuda_build(torch_version, cuda_version):
    """torch's CUDA build: the "+cuXYZ" of a download.pytorch.org build, else (PyPI's default build
    carries no local label) the CUDA version torch was built with; None for a CPU, ROCm or XPU build."""
    local = torch_version.partition("+")[2]
    if local:
        return local if local.startswith("cu") else None
    if not cuda_version:
        return None
    major, minor = cuda_version.split(".")[:2]
    return f"cu{major}{minor}"


def environment():
    import torch

    machine = platform.machine().lower()
    capabilities = ()
    if torch.cuda.is_available():
        capabilities = tuple(sorted({"{}.{}".format(*torch.cuda.get_device_capability(i))
                                     for i in range(torch.cuda.device_count())}))
    return Environment(platform=f"{sys.platform}_{machine}", python="{}.{}".format(*sys.version_info[:2]),
                       torch=".".join(torch.__version__.split("+")[0].split(".")[:2]),
                       torch_version=torch.__version__, cuda=cuda_build(torch.__version__, torch.version.cuda),
                       capabilities=capabilities, cuda_version=torch.version.cuda)


def describe(env):
    """The environment in one line; a CUDA build without the "+cuXYZ" tag (NVIDIA's NGC, a source build) is named
    as such: it matches no wheel, but it has CUDA."""
    if env.cuda:
        build = env.cuda
    elif env.cuda_version:
        build = f"CUDA {env.cuda_version}, a build without the cuXYZ tag the prebuilt wheels are made for"
    else:
        build = "no CUDA"
    return f"Python {env.python}, torch {env.torch_version} ({build}), {env.platform}"


def fetch_manifest(timeout=20):
    import urllib.request

    with urllib.request.urlopen(MANIFEST_URL, timeout=timeout) as response:
        return json.load(response)


_manifest = {}


def manifest_once():
    """The manifest, fetched once per session; a failed fetch raises the same error every time."""
    import urllib.error

    if "value" not in _manifest:
        try:
            _manifest["value"] = fetch_manifest()
        except Exception as e:  # no network, a proxy, a moved file: the caller reports it
            if isinstance(e, urllib.error.HTTPError):
                e.close()  # kept for the session: the server's response it holds is not
            _manifest["value"] = e
    if isinstance(_manifest["value"], Exception):
        raise _manifest["value"]
    return _manifest["value"]


def matching(manifest, env):
    """The manifest's wheel for this platform, Python, torch minor release and CUDA build, or None."""
    for wheel in manifest["wheels"]:
        if (wheel["platform"], wheel["python"], wheel["torch"], wheel["cuda"]) == (env.platform, env.python, env.torch, env.cuda):
            return wheel
    return None


def wheel_version(wheel):
    """The package version in a wheel's file name: "2.2.0+cu128torch2.10"."""
    return wheel["filename"].split("-")[1]


def supported(manifest):
    return ", ".join(f"Python {w['python']} + torch {w['torch']} {w['cuda']}" for w in manifest["wheels"])


def install_advice(capability):
    """Lines for an error message: this environment, the prebuilt wheels, and how to install
    SageAttention 2.2 here (`capability`: the model's GPU, "8.9", or None when it is not known)."""
    env = environment()
    gpu = f", GPU sm_{capability.replace('.', '')}" if capability else ""
    lines = [f"Environment: {describe(env)}{gpu}."]
    build = ["To install SageAttention 2.2, stop ComfyUI and run:",
             f"PY={shlex.quote(sys.executable)} bash {shlex.quote(BUILD_SCRIPT)}"]
    try:
        manifest = manifest_once()
    except Exception as e:
        return lines + [f"The list of prebuilt wheels could not be read ({MANIFEST_URL}: {type(e).__name__}: {e})."] + build
    lines.append(f"Prebuilt SageAttention 2.2 wheels ({REPO_URL}): {supported(manifest)}.")
    wheel = matching(manifest, env)
    if wheel is None or (capability and capability not in wheel["archs"]):
        return lines + ["No prebuilt wheel matches your environment."] + build
    try:
        installed = importlib.metadata.version("sageattention")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed == wheel_version(wheel):
        return lines + [f"The prebuilt wheel for your environment ({wheel['filename']}) is installed and fails here."] + build
    return lines + [f"A prebuilt wheel matches your environment ({wheel['filename']}). Install it with ComfyUI's Python, "
                    "then restart ComfyUI:", f"{shlex.quote(sys.executable)} {shlex.quote(INSTALLER)}"]
