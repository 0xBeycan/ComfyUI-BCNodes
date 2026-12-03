"""models/krea2/weights.py, Krea 2 Control's LoRA files, under the stub folder_paths with a temporary loras folder:

  - a file present at the pack's name is used (no download) and checked;
  - a missing file is downloaded by the pack's downloader (models/common/download.model_file, its
    fetch_with_progress mocked) from beycanai/image-models' loras/krea_2/<name> into <loras>/krea_2/<name>, then
    checked;
  - the kind check from the header, keyed as the official files are: depth needs first.weight (features, 128);
    pose and style take lora_A / lora_B keys only. A file of the other kind, a first of another width, a stray key or
    an unreadable file stops with an error naming the file and the node that asked (Krea 2 Control by default).
"""

import os
import sys

import pytest
import torch

REPO = "https://huggingface.co/beycanai/image-models/resolve/main/loras/krea_2"


def depth_file(path, width=128):
    """Patil's layout: blocks.N.<linear>.A / .B and the expanded first."""
    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({"blocks.0.attn.wq.A": torch.zeros(2, 8), "blocks.0.attn.wq.B": torch.zeros(8, 2),
               "first.weight": torch.zeros(8, width), "first.bias": torch.zeros(8)}, path)


def pose_file(path, extra=None):
    """thedeoxen's layout: ai-toolkit lora_A / lora_B keys under diffusion_model."""
    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({"diffusion_model.blocks.0.attn.wq.lora_A.weight": torch.zeros(2, 8),
               "diffusion_model.blocks.0.attn.wq.lora_B.weight": torch.zeros(8, 2),
               "diffusion_model.txtfusion.refiner_blocks.0.mlp.up.lora_A.weight": torch.zeros(2, 8),
               **(extra or {})}, path)


@pytest.fixture
def loras(bcnodes, monkeypatch, tmp_path):
    """A fresh loras folder as ComfyUI's first; downloads recorded and written as the given maker."""
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "folder_names_and_paths", {"loras": ([str(tmp_path / "loras")], set())})
    monkeypatch.setattr(fp, "models_dir", str(tmp_path / "models"))
    download = bcnodes["models.common.download"]
    fetched = []

    def fetch(url, path, label):
        fetched.append((url, path, label))
        (depth_file if "depth" in path else pose_file)(path)
        return path

    monkeypatch.setattr(download, "fetch_with_progress", fetch)
    return tmp_path / "loras", fetched, bcnodes["models.krea2.weights"]


NAMES = {"depth": "krea2_depth_controlnet.safetensors", "pose": "krea2_pose_controlnet.safetensors",
         "style": "krea2_style_reference.safetensors"}


@pytest.mark.parametrize("mode, make", [("depth", depth_file), ("pose", pose_file), ("style", pose_file)])
def test_a_present_file_is_used(loras, mode, make):
    root, fetched, weights = loras
    path = root / "krea_2" / NAMES[mode]
    make(str(path))
    assert weights.lora_path(mode) == str(path) and fetched == []


@pytest.mark.parametrize("mode", ["depth", "pose", "style"])
def test_a_missing_file_is_downloaded_to_the_packs_name(loras, mode):
    root, fetched, weights = loras
    name = NAMES[mode]
    path = str(root / "krea_2" / name)
    assert weights.lora_path(mode) == path
    assert fetched == [(f"{REPO}/{name}", path, f"krea_2/{name}")]
    assert weights.lora_path(mode) == path and len(fetched) == 1


@pytest.mark.parametrize("mode, make, message", [
    ("depth", pose_file, r"is not the depth control LoRA: it has no first\.weight"),
    ("depth", lambda p: depth_file(p, width=64), r"is not the depth control LoRA: it has first\.weight \(8, 64\)"),
    ("pose", depth_file, r"is not the pose LoRA: it has keys a plain LoRA does not: blocks\.0\.attn\.wq\.A, "
                         r"blocks\.0\.attn\.wq\.B, first\.bias, first\.weight"),
    ("pose", lambda p: pose_file(p, {"diffusion_model.first.weight": torch.zeros(8, 128)}),
     r"is not the pose LoRA: it has keys a plain LoRA does not: diffusion_model\.first\.weight"),
    ("style", depth_file, r"is not the style reference LoRA: it has keys a plain LoRA does not: blocks\.0\.attn\.wq\.A"),
])
def test_a_file_of_the_wrong_kind_stops(loras, mode, make, message):
    root, fetched, weights = loras
    path = root / "krea_2" / NAMES[mode]
    make(str(path))
    with pytest.raises(ValueError, match=f"Krea 2 Control: {path} {message}.* Delete it"):
        weights.lora_path(mode)
    assert fetched == []


def test_an_unreadable_file_stops(loras):
    root, _, weights = loras
    path = root / "krea_2" / "krea2_pose_controlnet.safetensors"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a safetensors file")
    with pytest.raises(ValueError, match=f"Krea 2 Control: {path} is not a readable safetensors file"):
        weights.lora_path("pose")


def test_the_node_that_asks_is_named(loras, caplog):
    root, _, weights = loras
    path = root / "krea_2" / NAMES["style"]
    depth_file(str(path))
    with pytest.raises(ValueError, match=f"Krea 2 Sampler: {path} is not the style reference LoRA"):
        weights.lora_path("style", "Krea 2 Sampler")
    pose_file(str(path))
    with caplog.at_level("INFO"):
        assert weights.lora_path("style", "Krea 2 Sampler") == str(path)
    assert f"[BCNodes] Krea 2 Sampler: style LoRA {path}" in caplog.text

