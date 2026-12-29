"""Save Image (nodes/save_image.py; its flow in pipelines/save_image.py), through the node method, ComfyUI's
folders in tmp_path:

- counter_digits 0 writes one fixed name: a batch of more than one image stops before anything is written,
  one image still writes (and replaces) the fixed name;
- ComfyUI's --disable-metadata leaves the prompt and workflow out, whatever save_metadata says, with a
  console line; without it save_metadata decides;
- the running prompt's performance (bc_performance_metadata on ComfyUI's server) beside the prompt, while it gives one
  and save_metadata is on.

The name grammar, the counter and the job data are in tests/unit/pipelines/test_pipe_save_image.py and
tests/unit/nodes/test_node_empty_inputs.py.
"""

import logging
import os

import pytest
import torch
from PIL import Image, PngImagePlugin

PROMPT = {"3": {"class_type": "KSampler", "inputs": {"seed": 5, "sampler_name": "euler"}}}


@pytest.fixture
def output(comfy_folders, monkeypatch):
    """ComfyUI's output directory, tmp_path/output, ComfyUI started without --disable-metadata."""
    import comfy.cli_args

    monkeypatch.setattr(comfy.cli_args.args, "disable_metadata", False)
    return comfy_folders / "output"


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
        assert isinstance(im, PngImagePlugin.PngImageFile)
        return dict(im.text)


def test_disable_metadata_wins(bcnodes, output, monkeypatch, caplog):
    save(bcnodes, torch.rand(1, 8, 8, 3))
    assert "prompt" in text_chunks(output / "shot-euler-0001.png")
    import comfy.cli_args

    monkeypatch.setattr(comfy.cli_args.args, "disable_metadata", True)
    with caplog.at_level(logging.INFO):
        save(bcnodes, torch.rand(1, 8, 8, 3))
    assert text_chunks(output / "shot-euler-0002.png") == {}
    assert "--disable-metadata" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO):
        save(bcnodes, torch.rand(1, 8, 8, 3), save_metadata=False)
    assert "--disable-metadata" not in caplog.text  # nothing to override


PERFORMANCE = {"elapsed_s": 12.5, "ram_peak_bytes": 3 << 30, "ram_limit_bytes": 16 << 30, "vram_device_peak_bytes": None,
               "vram_allocated_peak_bytes": 1 << 30, "source": "BCNodes Process Monitor",
               "nodes": [{"id": "3", "node": "3", "class_type": "KSampler", "title": "KSampler", "state": "executed",
                          "seconds": 4.2}]}


@pytest.mark.parametrize("ext", [".png", ".webp", ".jpg"])
def test_the_running_prompts_performance_is_written_beside_the_prompt(bcnodes, output, comfy_runtime, monkeypatch, ext):
    """bc_performance_metadata on ComfyUI's server (the Process Monitor's contract) gives the dict: a PNG text chunk, the
    EXIF DocumentName for the other formats, and <image>.performance.json beside each image of the batch; None (the
    monitor off) or save_metadata off: nothing."""
    import json

    shown = [PERFORMANCE]
    monkeypatch.setattr(comfy_runtime.server, "bc_performance_metadata", lambda: shown[0], raising=False)

    def written(name):
        if ext == ".png":
            return text_chunks(output / name).get("bc_performance")
        with Image.open(output / name) as im:
            return im.getexif().get(0x010D)

    save(bcnodes, torch.rand(2, 8, 8, 3), output_ext=ext)
    want = json.dumps(PERFORMANCE)
    assert written(f"shot-euler-0001{ext}") == (want if ext == ".png" else "bc_performance: " + want)
    for n in ("0001", "0002"):
        assert json.loads((output / f"shot-euler-{n}.performance.json").read_text()) == PERFORMANCE
    shown[0] = None
    save(bcnodes, torch.rand(1, 8, 8, 3), output_ext=ext)
    assert written(f"shot-euler-0003{ext}") is None
    shown[0] = PERFORMANCE
    save(bcnodes, torch.rand(1, 8, 8, 3), output_ext=ext, save_metadata=False)
    assert written(f"shot-euler-0004{ext}") is None
    assert sorted(f.name for f in output.glob("*.json")) == ["shot-euler-0001.performance.json",
                                                            "shot-euler-0002.performance.json"]
