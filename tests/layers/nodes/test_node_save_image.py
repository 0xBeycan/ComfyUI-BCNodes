"""Save Image (nodes/save_image.py; its flow in pipelines/save_image.py), through the node method under the
stub folder_paths:

- counter_digits 0 writes one fixed name: a batch of more than one image stops before anything is written,
  one image still writes (and replaces) the fixed name;
- ComfyUI's --disable-metadata leaves the prompt and workflow out, whatever save_metadata says, with a
  console line; without it save_metadata decides.

The name grammar, the counter and the job data are in tests/layers/pipelines/test_pipe_save_image.py and
tests/test_nodes.py.
"""

import logging
import os
import sys

import pytest
import torch
from PIL import Image

PROMPT = {"3": {"class_type": "KSampler", "inputs": {"seed": 5, "sampler_name": "euler"}}}


@pytest.fixture
def output(tmp_path, monkeypatch, comfy_stubs):
    out = tmp_path / "output"
    monkeypatch.setattr(sys.modules["folder_paths"], "get_output_directory", lambda: str(out))
    return out


def save(bcnodes, images, **changes):
    kwargs = dict(filename_prefix="shot", filename_keys="sampler_name", foldername_prefix="", foldername_keys="",
                  delimiter="-", save_job_data="disabled", job_data_per_image=False, job_custom_text="", save_metadata=True,
                  counter_digits=4, counter_position="last", one_counter_per_folder=True, image_preview=True,
                  output_ext=".png", quality=90, named_keys=False, prompt=PROMPT, extra_pnginfo={"workflow": {"nodes": []}})
    kwargs.update(changes)
    return bcnodes["save_image"].SaveImage().save_images(images, **kwargs)


def files(folder):
    return sorted(os.listdir(folder)) if os.path.isdir(folder) else []


def test_a_fixed_name_takes_one_image(bcnodes, output):
    with pytest.raises(ValueError, match="counter_digits"):
        save(bcnodes, torch.rand(3, 8, 8, 3), counter_digits=0)
    assert files(output) == []
    save(bcnodes, torch.rand(1, 8, 8, 3), counter_digits=0)
    save(bcnodes, torch.rand(1, 8, 8, 3), counter_digits=0)
    assert files(output) == ["shot-euler.png"]


def text_chunks(path):
    with Image.open(path) as im:
        return dict(im.text)


def test_disable_metadata_wins(bcnodes, output, monkeypatch, caplog):
    save(bcnodes, torch.rand(1, 8, 8, 3))
    assert "prompt" in text_chunks(output / "shot-euler-0001.png")
    monkeypatch.setattr(sys.modules["comfy.cli_args"].args, "disable_metadata", True)
    with caplog.at_level(logging.INFO):
        save(bcnodes, torch.rand(1, 8, 8, 3))
    assert text_chunks(output / "shot-euler-0002.png") == {}
    assert "--disable-metadata" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO):
        save(bcnodes, torch.rand(1, 8, 8, 3), save_metadata=False)
    assert "--disable-metadata" not in caplog.text  # nothing to override
