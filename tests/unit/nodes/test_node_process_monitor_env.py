"""The Process Monitor's ComfyEnv (nodes/process_monitor.py), ComfyUI's folders in tmp_path: Emulate reads the size
of the image or video a loader names (an input file, an annotated one, or a path, as a path loader takes it) from a
workflow the browser sends, so it reads only inside ComfyUI's folders, as the file system resolves the path: a path
elsewhere is an error naming it as given, which Emulate shows on the loader's row; a link in input/ that leads out is
refused by core's get_annotated_filepath, naming it as given too (never where the link leads)."""

import os
import re

import pytest
from PIL import Image


@pytest.fixture
def env(process_monitor, comfy_folders):
    return process_monitor.ComfyEnv()


def image(path, size=(6, 4)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size).save(path)
    return str(path)


def test_an_image_inside_comfyuis_folders_is_read(env, comfy_folders):
    image(os.path.join(comfy_folders, "input", "env_in.png"))
    assert env.image_size("env_in.png") == (6, 4)
    assert env.image_size(image(os.path.join(comfy_folders, "output", "env_abs.png"), (3, 5))) == (3, 5)
    assert env.image_size("env_missing.png") is None


def test_an_image_outside_them_is_never_opened(env, comfy_folders, tmp_path, monkeypatch):
    outside = image(tmp_path / "elsewhere" / "x.png")
    os.symlink(outside, os.path.join(comfy_folders, "input", "env_link_out.png"))
    opened = []
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: opened.append(args))
    for name in (outside, str(tmp_path / "elsewhere" / "missing.png")):
        with pytest.raises(ValueError, match="^" + re.escape(f"{name!r} is outside ComfyUI's folders (")) as refused:
            env.image_size(name)
        assert "Emulate reads only files inside them" in str(refused.value)
    # the link: core's get_annotated_filepath resolves it and refuses it, naming it as given
    with pytest.raises(ValueError, match="^" + re.escape("Invalid file path: 'env_link_out.png'")) as refused:
        env.image_size("env_link_out.png")
    assert "elsewhere" not in str(refused.value)  # the link's target is not told
    assert opened == []


def test_a_lora_is_a_file_in_comfyuis_lora_folders(env, comfy_folders):
    import folder_paths

    loras = folder_paths.get_folder_paths("loras")[0]
    assert env.is_lora(os.path.join(loras, "qwen", "edit.safetensors"))
    assert not env.is_lora(os.path.join(folder_paths.get_folder_paths("diffusion_models")[0], "unet.safetensors"))
    assert not env.is_lora(loras + "_old" + os.sep + "edit.safetensors")  # a folder whose name only starts the same


def test_pinned_is_comfyuis_own_counters(env, monkeypatch):
    import comfy.model_management as mm

    monkeypatch.setattr(mm, "TOTAL_PINNED_MEMORY", 7, raising=False)
    monkeypatch.setattr(mm, "MAX_PINNED_MEMORY", 9, raising=False)
    assert env.pinned() == (7, 9)
    monkeypatch.delattr(mm, "TOTAL_PINNED_MEMORY")  # an older ComfyUI
    assert env.pinned() == (None, 9)
