"""libs/sage_wheels.py: torch's CUDA build from its version, the manifest match on platform, Python,
torch minor release and CUDA build, the committed list's URLs (a commit of the wheel repository) and
hashes, and the install advice for each case (no matching wheel, a GPU the wheel has no kernels for, the
matching wheel installed and failing, a matching wheel not installed). A CUDA build without the cuXYZ tag
(NGC) matches no wheel and is described as CUDA; install.py installs a wheel only when its sha256 matches,
and tells a GPU query that fails from a torch that does not import.
"""

import importlib.metadata
import re
import shlex
import sys
import urllib.parse

import pytest

WHEEL = {"filename": "sageattention-2.2.0+cu128torch2.10-cp312-cp312-linux_x86_64.whl",
         "url": "https://huggingface.co/x/resolve/main/wheels/w.whl", "sha256": "0" * 64, "platform": "linux_x86_64",
         "python": "3.12", "torch": "2.10", "cuda": "cu128", "archs": ["8.0", "8.6", "8.9", "12.0"],
         "tested_gpus": ["RTX 4090"]}
MANIFEST = {"wheels": [WHEEL, {**WHEEL, "filename": "sageattention-2.2.0+cu132torch2.15-cp312-cp312-linux_x86_64.whl",
                               "torch": "2.15", "cuda": "cu132"}]}


@pytest.fixture
def sw(bcnodes, monkeypatch):
    lib = bcnodes["libs.sage_wheels"]
    monkeypatch.setattr(lib, "manifest", lambda: MANIFEST)
    return lib


def env(sw, **changes):
    values = dict(platform="linux_x86_64", python="3.12", torch="2.10", torch_version="2.10.0+cu128", cuda="cu128",
                  capabilities=("8.9",))
    return sw.Environment(**{**values, **changes})


@pytest.mark.parametrize("torch_version, cuda_version, build", [
    ("2.10.0+cu128", "12.8", "cu128"),
    ("2.15.0", "13.2", "cu132"),        # PyPI's default build: no local label
    ("2.15.0+cpu", None, None),
    ("2.15.0+rocm7.0", None, None),
    ("2.15.0", None, None),
])
def test_cuda_build(sw, torch_version, cuda_version, build):
    assert sw.cuda_build(torch_version, cuda_version) == build


def test_a_cuda_build_without_a_cu_tag_is_described_as_cuda_and_matches_no_wheel(sw):
    """NVIDIA's NGC or a source build: CUDA, but no "+cuXYZ" the wheels are built for. No wheel matches (its torch is
    not the official build a wheel was compiled against), and the stop message says so instead of "no CUDA"."""
    ngc = env(sw, torch="2.8", torch_version="2.8.0a0+5228986c39.nv25.06", cuda=None, cuda_version="12.9")
    assert sw.cuda_build(ngc.torch_version, "12.9") is None and sw.matching(MANIFEST, ngc) is None
    assert sw.describe(ngc) == ("Python 3.12, torch 2.8.0a0+5228986c39.nv25.06 (CUDA 12.9, a build without the cuXYZ tag "
                                "the prebuilt wheels are made for), linux_x86_64")
    assert sw.describe(env(sw, torch_version="2.15.0+cpu", cuda=None)) == "Python 3.12, torch 2.15.0+cpu (no CUDA), linux_x86_64"


def test_matching_needs_platform_python_torch_and_cuda(sw):
    assert sw.matching(MANIFEST, env(sw)) is WHEEL
    for change in ({"platform": "win32_amd64"}, {"python": "3.13"}, {"torch": "2.11"}, {"cuda": "cu130"}, {"cuda": None}):
        assert sw.matching(MANIFEST, env(sw, **change)) is None
    assert sw.wheel_version(WHEEL) == "2.2.0+cu128torch2.10"
    assert sw.supported(MANIFEST) == "Python 3.12 + torch 2.10 cu128, Python 3.12 + torch 2.15 cu132"


def test_the_committed_wheels_are_pinned_to_a_commit_with_their_sha256(bcnodes):
    """What install.py installs changes only with a commit here: each URL names a commit of the wheel repository, never
    a branch, and its sha256 is beside it."""
    wheels = bcnodes["libs.sage_wheels"].manifest()["wheels"]
    assert wheels
    for wheel in wheels:
        folder, _, name = wheel["url"].rpartition("/")
        assert re.fullmatch(re.escape(bcnodes["libs.sage_wheels"].REPO_URL) + r"/resolve/[0-9a-f]{40}/cp\d+", folder)
        assert urllib.parse.unquote(name) == wheel["filename"] and re.fullmatch("[0-9a-f]{64}", wheel["sha256"])
    keys = [(w["platform"], w["python"], w["torch"], w["cuda"]) for w in wheels]
    assert len(set(keys)) == len(keys)


def advice(sw, monkeypatch, environment, capability="8.9", installed=None):
    monkeypatch.setattr(sw, "environment", lambda: environment)

    def version(name):
        if installed is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(importlib.metadata, "version", version)
    return sw.install_advice(capability)


def build_lines(sw):
    return ["To install SageAttention 2.2, stop ComfyUI and run:",
            f"PY={shlex.quote(sys.executable)} bash {shlex.quote(sw.BUILD_SCRIPT)}"]


def test_advice_a_matching_wheel_not_installed_is_installed_by_install_py(sw, monkeypatch):
    lines = advice(sw, monkeypatch, env(sw))
    assert lines[0] == "Environment: Python 3.12, torch 2.10.0+cu128 (cu128), linux_x86_64, GPU sm_89."
    assert lines[1].startswith(f"Prebuilt SageAttention 2.2 wheels ({sw.REPO_URL}): Python 3.12 + torch 2.10 cu128")
    assert lines[2:] == [f"A prebuilt wheel matches your environment ({WHEEL['filename']}). Install it with ComfyUI's "
                         "Python, then restart ComfyUI:", f"{shlex.quote(sys.executable)} {shlex.quote(sw.INSTALLER)}"]


def test_advice_without_a_matching_wheel_is_the_build_script(sw, monkeypatch):
    lines = advice(sw, monkeypatch, env(sw, torch="2.13", torch_version="2.13.0+cu129", cuda="cu129"))
    assert lines[2:] == ["No prebuilt wheel matches your environment."] + build_lines(sw)
    assert sw.BUILD_SCRIPT.endswith("tools/install_sageattention.sh") and sw.INSTALLER.endswith("install.py")


def test_advice_for_a_gpu_the_wheel_has_no_kernels_for_is_the_build_script(sw, monkeypatch):
    assert advice(sw, monkeypatch, env(sw), capability="9.0")[2:] == ["No prebuilt wheel matches your environment."] + build_lines(sw)


def test_advice_when_the_matching_wheel_is_installed_and_fails_is_the_build_script(sw, monkeypatch):
    lines = advice(sw, monkeypatch, env(sw), installed="2.2.0+cu128torch2.10")
    assert lines[2:] == [f"The prebuilt wheel for your environment ({WHEEL['filename']}) is installed and fails here."] + build_lines(sw)


def load_install():
    import importlib.util
    import os

    from _harness import PKG_DIR

    spec = importlib.util.spec_from_file_location("bcnodes_install", os.path.join(PKG_DIR, "install.py"))
    assert spec is not None and spec.loader is not None
    install = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(install)
    return install


@pytest.mark.parametrize("matches", [True, False])
def test_install_py_installs_a_wheel_only_when_its_sha256_matches(sw, monkeypatch, capsys, matches):
    install, ran, fetched = load_install(), [], []
    monkeypatch.setattr(sw, "environment", lambda: env(sw))
    monkeypatch.setattr(install, "load_wheels", lambda: sw)
    monkeypatch.setattr(install, "installed", lambda: None)
    monkeypatch.setattr(install, "package_commands", lambda: (["uninstall"], ["install"]))
    monkeypatch.setattr(install, "download", lambda url, path: fetched.append(url) or (WHEEL["sha256"] if matches else "f" * 64))
    monkeypatch.setattr(install, "run", ran.append)
    monkeypatch.setattr(install, "torch_version", lambda: "2.10.0+cu128")
    monkeypatch.setattr(install, "works", lambda: True)
    install.main()
    assert fetched == [WHEEL["url"]] and len(ran) == (1 if matches else 0)
    assert ("does not match its sha256; not installed" in capsys.readouterr().out) is not matches


def test_install_py_tells_a_gpu_query_failure_from_a_torch_that_does_not_import(monkeypatch, capsys):
    """install.py (which loads this module by path): torch imports, but reading the GPUs fails (a driver that does not
    match): the warning says that, not that torch cannot be imported. Nothing is installed either way."""
    import torch

    install = load_install()

    def capability(i):
        raise RuntimeError("CUDA driver initialization failed")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(install, "installed", lambda: pytest.fail("nothing past the environment runs"))
    install.main()
    out = capsys.readouterr().out
    assert "cannot be imported" not in out
    assert out == ("[BCNodes] SageAttention: WARNING: torch imports, but reading its CUDA build or the GPUs failed "
                   "(RuntimeError: CUDA driver initialization failed); no SageAttention wheel installed.\n")
