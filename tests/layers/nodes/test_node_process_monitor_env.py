"""The Process Monitor's ComfyEnv (nodes/process_monitor.py) on the stub folder_paths: Emulate reads the size of
the image or video a loader names (an input file, an annotated one, or a path, as a path loader takes it) from a
workflow the browser sends, so it reads only inside ComfyUI's folders, as the file system resolves the path: a path
elsewhere, or a link in input/ that leads out, is an error naming it as given (never where the link leads), which
Emulate shows on the loader's row."""

import os
import re
import sys

import pytest
from PIL import Image


@pytest.fixture
def env(bcnodes, comfy_stubs, monkeypatch):
    fp = sys.modules["folder_paths"]
    input_dir = os.path.join(comfy_stubs, "input")
    os.makedirs(input_dir, exist_ok=True)
    monkeypatch.setattr(fp, "get_input_directory", lambda: input_dir, raising=False)
    # core's get_annotated_filepath for a plain name: the file in input/ (its `..` check lets a link through)
    monkeypatch.setattr(fp, "get_annotated_filepath", lambda name: os.path.join(input_dir, name), raising=False)
    return bcnodes["nodes.process_monitor"].ComfyEnv()


def image(path, size=(6, 4)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size).save(path)
    return str(path)


def test_an_image_inside_comfyuis_folders_is_read(env, comfy_stubs):
    image(os.path.join(comfy_stubs, "input", "env_in.png"))
    assert env.image_size("env_in.png") == (6, 4)
    assert env.image_size(image(os.path.join(comfy_stubs, "output", "env_abs.png"), (3, 5))) == (3, 5)
    assert env.image_size("env_missing.png") is None


def test_an_image_outside_them_is_never_opened(env, comfy_stubs, tmp_path, monkeypatch):
    outside = image(tmp_path / "elsewhere" / "x.png")
    os.symlink(outside, os.path.join(comfy_stubs, "input", "env_link_out.png"))
    opened = []
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: opened.append(args))
    for name in (outside, "env_link_out.png", str(tmp_path / "elsewhere" / "missing.png")):
        with pytest.raises(ValueError, match="^" + re.escape(f"{name!r} is outside ComfyUI's folders (")) as refused:
            env.image_size(name)
        assert "Emulate reads only files inside them" in str(refused.value)
    assert "elsewhere" not in str(refused.value).replace(name, "")  # the link's target is not told
    assert opened == []
