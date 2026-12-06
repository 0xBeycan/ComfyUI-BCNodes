"""pipelines/model_download.py: a line's directory is a folder under models/. A file name alone (no folder before it)
is an error the user can act on, never a file in the models/ root, where no ComfyUI loader lists it, however the
line reaches the root; describe shows it as that line's error.
"""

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
