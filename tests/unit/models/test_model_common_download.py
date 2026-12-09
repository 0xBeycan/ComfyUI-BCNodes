"""models/common/download.py: a weight download the pack's nodes start (fetch_with_progress) stops on ComfyUI's Cancel:
the transport gets comfy.model_management's interrupt check, which it calls after each chunk. It
takes libs/download's one writer per file: a file the downloader's job is writing is waited for, not written twice.

model_file, on ComfyUI's own folder lists (moved into a temporary folder): a missing file is downloaded into the key's
first folder (an extra_model_paths entry marked is_default included), but for diffusion_models, where ComfyUI 0.47.0
lists its legacy models/unet first, into models/diffusion_models (Kandinsky Image Upscale's transformer); a file already
in models/unet is found there and not downloaded.
"""

import os
import threading

import pytest

URL = "https://huggingface.co/o/r/resolve/main/w.safetensors"


def test_fetch_with_progress_hands_the_transport_comfyuis_interrupt_check(bcnodes, monkeypatch, tmp_path):
    import comfy.model_management

    download = bcnodes["models.common.download"]
    calls = []
    monkeypatch.setattr(download, "download_file", lambda url, path, on_progress, interrupt=None:
                        calls.append((url, path, interrupt)))
    path = str(tmp_path / "w.safetensors")
    assert download.fetch_with_progress("https://huggingface.co/o/r/resolve/main/w.safetensors", path, "w") == path
    assert calls == [("https://huggingface.co/o/r/resolve/main/w.safetensors", path,
                      comfy.model_management.throw_exception_if_processing_interrupted)]


def test_fetch_with_progress_waits_for_the_downloaders_job_on_the_same_file(bcnodes, monkeypatch, tmp_path):
    download, lib = bcnodes["models.common.download"], bcnodes["libs.download"]
    gate, entered, calls = threading.Event(), threading.Event(), []

    def transport(url, path, on_progress=None, interrupt=None):  # libs/download._fetch, held until the gate opens
        calls.append(path)
        entered.set()
        assert gate.wait(10)
        with open(path, "wb") as f:
            f.write(b"weights")

    monkeypatch.setattr(lib, "_fetch", transport)
    url, path = "https://huggingface.co/o/r/resolve/main/w.safetensors", str(tmp_path / "w.safetensors")
    job = threading.Thread(target=lib.download_file, args=(url, path))  # the Download button's job
    job.start()
    assert entered.wait(10)
    out = []
    node = threading.Thread(target=lambda: out.append(download.fetch_with_progress(url, path, "w")))
    node.start()
    node.join(0.3)
    assert node.is_alive()  # waiting for the job
    gate.set()
    job.join(10)
    node.join(10)
    assert out == [path] and calls == [path] and os.path.isfile(path)


@pytest.fixture
def fetched(bcnodes, monkeypatch):
    """The paths model_file downloads to (fetch_with_progress recording them instead)."""
    paths = []
    monkeypatch.setattr(bcnodes["models.common.download"], "fetch_with_progress",
                        lambda url, path, label: paths.append(path) or path)
    return paths


def test_a_diffusion_model_is_downloaded_into_diffusion_models_not_cores_legacy_unet(bcnodes, comfy_folders, fetched):
    import folder_paths

    models = comfy_folders / "models"
    assert folder_paths.get_folder_paths("diffusion_models")[0] == str(models / "unet")  # core lists it first
    download = bcnodes["models.common.download"]
    assert download.model_file("diffusion_models", "w.safetensors", URL) == str(models / "diffusion_models" / "w.safetensors")
    assert download.model_file("vae", "v.safetensors", URL) == str(models / "vae" / "v.safetensors")
    assert fetched == [str(models / "diffusion_models" / "w.safetensors"), str(models / "vae" / "v.safetensors")]


def test_a_file_in_cores_legacy_unet_folder_is_found_not_downloaded(bcnodes, comfy_folders, fetched):
    (comfy_folders / "models" / "unet").mkdir(parents=True)
    (comfy_folders / "models" / "unet" / "w.safetensors").write_bytes(b"weights")
    assert bcnodes["models.common.download"].model_file("diffusion_models", "w.safetensors", URL) == str(
        comfy_folders / "models" / "unet" / "w.safetensors")
    assert fetched == []


def test_an_extra_folder_marked_is_default_takes_the_download(bcnodes, comfy_folders, fetched):
    import folder_paths

    extra = str(comfy_folders / "extra" / "unet")  # extra_model_paths.yaml: unet: ..., is_default: true
    folder_paths.add_model_folder_path("unet", extra, is_default=True)
    assert bcnodes["models.common.download"].model_file("diffusion_models", "w.safetensors", URL) == os.path.join(
        extra, "w.safetensors")
