"""pipelines/model_download.py: a line's directory is a folder under models/. A file name alone (no folder before it)
is an error the user can act on, never a file in the models/ root, where no ComfyUI loader lists it, however the
line reaches the root; describe shows it as that line's error. An absolute folder is read under models/; `..` steps
out of models/ and a file name that is a link out of its folder are errors; a models/ folder linked to another volume
is followed (the downloader's final-path confinement).

A URL that names no model file: one whose file ends otherwise (README.md, tokenizer.model, vocab.txt) is told it is not
a model file, with the endings the downloader saves, never advised to write a name after the directory (that would save
the file under a model's name; README.md written after the directory gets the same answer, never the advice again);
one whose last part has no ending (Civitai's download links, which carry no name, or a file such as LICENSE) is told
both: write the name after the directory when the link carries none, else link the model file itself.

An LM catalog (models.yaml, in any letter case), whose entries name files to download, is refused, by its URL's name or
the name written after the directory; another .yaml is a model's config and is saved.
"""

import os
import re

import pytest

URL = "https://huggingface.co/o/r/resolve/main/flux1-dev.safetensors"
ENDINGS = ".safetensors, .sft, .ckpt, .pt, .pth, .bin, .gguf, .onnx, .pkl, .msgpack, .yaml or .json"
CIVITAI = "https://civitai.com/api/download/models/12345"
REPO = "https://huggingface.co/o/r/resolve/main/"


def not_a_model(name, url):
    return (f"{name!r} ({url}) is not a model file: the downloader saves only names ending in {ENDINGS}. Link the model "
            "file itself, or put this file into models/ by hand")


def no_model_name(url, target):
    return (f"{url} names no model file: when the link carries no file name (Civitai's download links), write one after "
            f"the directory, ending in {ENDINGS}, e.g. {target}/model.safetensors; otherwise link the model file itself")


@pytest.fixture
def md(bcnodes, comfy_folders):
    """pipelines.model_download, ComfyUI's models folder under comfy_folders."""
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


@pytest.mark.parametrize("url, target, message", [
    (REPO + "README.md", "text_encoders", not_a_model("README.md", REPO + "README.md")),
    # the name written after the directory: the same answer, never the advice again
    (REPO + "README.md", "text_encoders/README.md", not_a_model("README.md", REPO + "README.md")),
    (REPO + "tokenizer.model", "text_encoders", not_a_model("tokenizer.model", REPO + "tokenizer.model")),
    (REPO + "vocab.txt", "text_encoders", not_a_model("vocab.txt", REPO + "vocab.txt")),
    (CIVITAI, "loras", no_model_name(CIVITAI, "loras")),
    (REPO, "loras", no_model_name(REPO, "loras")),
    (REPO + "LICENSE", "loras", no_model_name(REPO + "LICENSE", "loras")),
])
def test_a_url_that_names_no_model_file_says_what_to_do(md, url, target, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        md.resolve_entry({"url": url, "dir": target})
    (item,) = md.describe([{"url": url, "dir": target}])
    assert item["error"] == message


def test_a_name_written_after_the_directory_names_a_civitai_file(md, tmp_path):
    item = md.resolve_entry({"url": CIVITAI, "dir": "loras/style.safetensors"})
    assert item["path"] == str(tmp_path / "models" / "loras" / "style.safetensors")


@pytest.mark.parametrize("url, target", [
    (REPO + "models.yaml", "Qwen-LM"), (REPO + "Models.YAML", "Qwen-LM"), (REPO + "x.yaml", "Qwen-LM/models.yaml"),
    (REPO + "x.safetensors", "Qwen-LM/MODELS.yaml"),
])
def test_an_lm_catalog_is_refused(md, url, target):
    with pytest.raises(ValueError, match="never downloads"):
        md.resolve_entry({"url": url, "dir": target})


def test_a_models_config_is_saved(md):
    assert md.resolve_entry({"url": REPO + "v1-inference.yaml", "dir": "configs"})["filename"] == "v1-inference.yaml"
