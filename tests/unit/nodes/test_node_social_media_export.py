"""Social Media Export's node surface (nodes/social_media_export.py), ComfyUI's folders in tmp_path:

  - the platform checkboxes follow nodes/social_specs.json;
  - a specs file that cannot be read still lets the node load (no checkbox), with an error line naming the file
    and the reason; a run then stops with that reason;
  - a platform that fails its checks keeps its checkbox, with an error line naming it; only a run that ticks it
    stops, before any file is written;
  - every file is written inside ComfyUI's output directory: a filename_prefix that leads out (an absolute path,
    `..` steps, a folder link) stops the run, naming it; a file name that is a link out is passed over by core's
    counter, which continues after every name there, so the file is written inside.
The engine itself is tests/unit/pipelines/test_pipe_social_export.py.
"""

import json
import logging
import os

import pytest
import torch


@pytest.fixture
def sme(bcnodes):
    return bcnodes["social_media_export"]


def test_a_checkbox_per_platform_of_the_shipped_file(sme):
    required = sme.SocialMediaExport.INPUT_TYPES()["required"]
    assert required["instagram_feed"][0] == "BOOLEAN" and required["instagram_feed"][1]["default"] is True
    assert list(required)[0] == "images" and list(required)[-4:] == ["resize_mode", "quality", "allow_upscale",
                                                                    "filename_prefix"]


def test_a_broken_specs_file_is_logged_and_the_node_still_loads(sme, monkeypatch, tmp_path, caplog):
    path = tmp_path / "social_specs.json"
    path.write_text('{"feed": {"ar_min": 0.8, "ar_max": 1.91, "max_w": 1440, "max_h": 1800},}', encoding="utf-8")
    monkeypatch.setattr(sme, "_SPECS_PATH", str(path))
    reason = "line 1 column 71"   # the trailing comma
    with caplog.at_level(logging.ERROR):
        required = sme.SocialMediaExport.INPUT_TYPES()["required"]
    assert list(required) == ["images", "resize_mode", "quality", "allow_upscale", "filename_prefix"]
    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert str(path) in record.getMessage() and reason in record.getMessage()
    with pytest.raises(ValueError, match=reason):
        sme.SocialMediaExport().export(torch.rand(1, 8, 8, 3), "crop", 92, False, "social/export", feed=True)


def test_a_broken_platform_stops_only_the_runs_that_tick_it(sme, monkeypatch, tmp_path, caplog, comfy_folders):
    import folder_paths

    path = tmp_path / "social_specs.json"
    feed = {"ar_min": 0.8, "ar_max": 1.91, "max_w": 1440, "max_h": 1800}
    path.write_text(json.dumps({"feed": feed, "broken": {"ar_min": 0.8, "ar_max": 1.91, "max_w": 1440}}),
                    encoding="utf-8")
    monkeypatch.setattr(sme, "_SPECS_PATH", str(path))
    with caplog.at_level(logging.ERROR):
        required = sme.SocialMediaExport.INPUT_TYPES()["required"]
    # every platform keeps its checkbox, so a saved workflow's widget values stay in place
    assert list(required) == ["images", "feed", "broken", "resize_mode", "quality", "allow_upscale",
                              "filename_prefix"]
    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "broken.max_h is missing" in record.getMessage()
    assert "broken.max_h is missing" in required["broken"][1]["tooltip"]

    node = sme.SocialMediaExport()
    image = torch.rand(1, 8, 8, 3)
    report = node.export(image, "crop", 92, False, "social/one_bad", feed=True, broken=False)["result"][1]
    assert "feed" in report
    out = os.path.join(folder_paths.get_output_directory(), "social")
    before = sorted(os.listdir(out))
    with pytest.raises(ValueError, match="broken.max_h is missing"):
        node.export(image, "crop", 92, False, "social/one_bad", feed=True, broken=True)
    assert sorted(os.listdir(out)) == before   # stopped before any file was written


@pytest.fixture
def output(comfy_folders):
    return comfy_folders / "output"


@pytest.mark.parametrize("prefix", ["../escaped/x", "ABSOLUTE", "link/x", "link/deeper/x"])
def test_a_prefix_that_leads_out_of_the_output_directory_stops_before_any_write(sme, output, tmp_path, prefix):
    (tmp_path / "elsewhere").mkdir()
    os.symlink(tmp_path / "elsewhere", output / "link")
    prefix = str(tmp_path / "elsewhere" / "x") if prefix == "ABSOLUTE" else prefix
    with pytest.raises(ValueError, match="^Social Media Export: .* is outside ComfyUI's output directory"):
        sme.SocialMediaExport().export(torch.rand(1, 8, 8, 3), "crop", 92, False, prefix, instagram_feed=True)
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == []


def test_a_file_name_that_is_a_link_out_is_written_as_the_next_one_never_through_the_link(sme, output, tmp_path):
    (tmp_path / "elsewhere").mkdir()
    os.symlink(tmp_path / "elsewhere" / "planted.jpg", output / "x_instagram_feed_00001_.jpg")
    sme.SocialMediaExport().export(torch.rand(1, 8, 8, 3), "crop", 92, False, "x", instagram_feed=True)
    # core's get_save_image_path counts the link's name: the file is the next one, inside
    assert (output / "x_instagram_feed_00002_.jpg").is_file() and not (output / "x_instagram_feed_00002_.jpg").is_symlink()
    assert os.listdir(tmp_path / "elsewhere") == []
