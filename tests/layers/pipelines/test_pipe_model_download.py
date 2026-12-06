"""pipelines/model_download.py: a line's directory is a folder under models/. A file name alone (no folder before it)
is an error the user can act on, never a file in the models/ root, where no ComfyUI loader lists it, however the
line reaches the root; describe shows it as that line's error. An absolute folder is read under models/; `..` steps
out of models/ and a file name that is a link out of its folder are errors; a models/ folder linked to another volume
is followed (the downloader's final-path confinement).
"""

import os
import sys

import pytest

URL = "https://huggingface.co/o/r/resolve/main/flux1-dev.safetensors"


@pytest.fixture
def md(bcnodes, comfy_stubs, monkeypatch, tmp_path):
    monkeypatch.setattr(sys.modules["folder_paths"], "models_dir", str(tmp_path / "models"))
    return bcnodes["pipelines.model_download"]


def test_a_file_name_without_a_folder_is_an_error(md):
    # judged by the folder the line resolves to, not its text: ".", "./" and "loras/.." are the models/ root too
    for target in ("flux1-dev.safetensors", "/flux1-dev.safetensors", "renamed.safetensors", "./flux1-dev.safetensors",
                   ".", "loras/../flux1-dev.safetensors", "loras/.."):
        with pytest.raises(ValueError, match=r"folder under models/ is missing.*diffusion_models/"):
            md.resolve_entry({"url": URL, "dir": target})
    (item,) = md.describe([{"url": URL, "dir": "flux1-dev.safetensors"}])
    assert "folder under models/ is missing" in item["error"] and item["path"] == ""


def test_a_folder_with_a_file_name_still_renames(md, tmp_path):
    item = md.resolve_entry({"url": URL, "dir": "diffusion_models/renamed.safetensors"})
    assert (item["dir"], item["filename"]) == ("diffusion_models", "renamed.safetensors")
    assert item["path"] == str(tmp_path / "models" / "diffusion_models" / "renamed.safetensors")


@pytest.mark.parametrize("target", ["../elsewhere", "loras/../../elsewhere"])
def test_a_folder_out_of_models_is_an_error(md, target):
    with pytest.raises(ValueError, match="directory must stay under models/"):
        md.resolve_entry({"url": URL, "dir": target})


def test_an_absolute_folder_is_read_under_models(md, tmp_path):
    assert md.resolve_entry({"url": URL, "dir": "/elsewhere/x"})["path"] == str(tmp_path / "models" / "elsewhere" / "x" / "flux1-dev.safetensors")


def test_a_file_name_that_is_a_link_out_of_its_folder_is_an_error(md, tmp_path):
    folder = tmp_path / "models" / "loras"
    folder.mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    os.symlink(tmp_path / "elsewhere" / "flux1-dev.safetensors", folder / "flux1-dev.safetensors")
    with pytest.raises(ValueError, match="file must stay under models/loras"):
        md.resolve_entry({"url": URL, "dir": "loras"})


def test_a_models_folder_linked_to_another_volume_is_followed(md, tmp_path):
    """A models/ folder that is a link to another volume (common on pods) is kept: the file lands in its target."""
    (tmp_path / "models").mkdir()
    (tmp_path / "volume" / "loras").mkdir(parents=True)
    os.symlink(tmp_path / "volume" / "loras", tmp_path / "models" / "loras")
    assert md.resolve_entry({"url": URL, "dir": "loras"})["path"] == str(tmp_path / "models" / "loras" / "flux1-dev.safetensors")
