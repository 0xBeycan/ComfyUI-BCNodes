"""pipelines/save_image.py, Save Image's flow:

- the job JSON's `loras`: every LoRA loader's name, shared across the prompt walk; only name widgets
  (lora_name, lora_N), never a strength; a Power Lora Loader row's LoRA only when the row applies (on,
  at a strength other than 0);
- a widget fed by a link ([node id, slot] in the prompt) is never a value: a name key falls back to
  its literal with a console line naming the link, `lora_path` does not crash, the job JSON leaves it
  (a LoRA name too) out with a console line, and another node's real value still wins; each key is looked
  up on its own, so `3.seed` never takes the value an earlier `seed` key found elsewhere;
- a key with several path steps keeps every step;
- jobs.json that is not valid JSON is kept under another name (a console line names it), one that holds
  other JSON (null too) stops the save naming the file, before any image is written; the file is replaced
  in one step;
- save_batch never writes over an existing image: a name that exists is passed over.
"""

import json
import logging
import os
from datetime import datetime

import pytest
from PIL import Image

TS = datetime(2024, 5, 22, 9, 13, 58)


@pytest.fixture
def si(bcnodes):
    return bcnodes["pipelines.save_image"]


def name(si, keys, prompt, delimiter="-"):
    return si.custom_name([k.strip() for k in keys.split(",")], "", delimiter, prompt, "512x768", TS, False)


# --- the job JSON's loras ---------------------------------------------------------------------


def test_every_lora_loader_is_listed(si):
    prompt = {"1": {"class_type": "LoraLoader", "inputs": {"lora_name": "a.safetensors", "strength_model": 1.0}},
              "2": {"class_type": "LoraLoader", "inputs": {"lora_name": "b.safetensors", "lora_strength": 0.5}}}
    assert si.find_parameter_values(["ckpt_name", "loras"], prompt)["loras"] == "a, b"


def test_power_lora_rows_only_when_on(si):
    prompt = {"5": {"class_type": "BC_PowerLoraLoader", "inputs": {
        "lora_1": {"on": False, "lora": "x.safetensors", "strength": 1.0},
        "lora_2": {"on": True, "lora": "y.safetensors", "strength": 0.8},
        "lora_3": {"on": True, "lora": "None", "strength": 1.0},
        "lora_4": {"on": True, "lora": "z.safetensors", "strength": 0.0}}}}  # skipped by the loader: not applied
    assert si.find_parameter_values(["ckpt_name", "loras"], prompt)["loras"] == "y"


def test_a_none_lora_slot_is_not_listed(si):
    prompt = {"5": {"class_type": "BC_ScheduledLoraStack", "inputs": {"lora_1": "c.safetensors", "lora_2": "None"}}}
    assert si.find_parameter_values(["ckpt_name", "loras"], prompt)["loras"] == "c"


# --- linked widgets ---------------------------------------------------------------------------


def linked_prompt():
    return {"3": {"class_type": "KSampler", "inputs": {"seed": ["9", 0], "steps": 20}},
            "7": {"class_type": "LoraLoader", "inputs": {"lora_name": ["8", 0]}}}


def test_a_linked_widget_is_not_a_name(si, caplog):
    with caplog.at_level(logging.WARNING):
        assert name(si, "seed, steps", linked_prompt()) == "seed-20"
    assert "`seed`" in caplog.text and "#9" in caplog.text


def test_a_linked_lora_name_gives_no_path(si, caplog):
    with caplog.at_level(logging.WARNING):
        assert name(si, "lora_path", linked_prompt()) == "lora_path"
    assert "#8" in caplog.text


def test_a_real_value_wins_over_a_link(si):
    prompt = linked_prompt()
    prompt["2"] = {"class_type": "KSampler", "inputs": {"seed": 5}}
    assert name(si, "seed", prompt) == "5"


def test_the_job_json_leaves_a_link_out(si, caplog):
    with caplog.at_level(logging.WARNING):
        values = si.find_parameter_values(["seed", "steps", "cfg"], linked_prompt())
    assert values == {"steps": 20} and "`seed`" in caplog.text


def test_the_job_json_names_a_linked_lora_it_leaves_out(si, caplog):
    with caplog.at_level(logging.WARNING):
        assert si.find_parameter_values(["ckpt_name", "loras"], linked_prompt()) == {}
    assert "`lora_name` is fed by a link (from node #8)" in caplog.text


def test_a_node_key_never_takes_what_an_earlier_key_found_elsewhere(si, caplog):
    prompt = linked_prompt()
    prompt["2"] = {"class_type": "KSampler", "inputs": {"seed": 5}}
    with caplog.at_level(logging.WARNING):
        assert name(si, "seed, 3.seed", prompt) == "5-seed"  # node 3's seed is linked: its literal, not node 2's 5
    assert "#9" in caplog.text


# --- path steps -------------------------------------------------------------------------------


@pytest.mark.parametrize("keys, expected", [
    ("/a/b", ["a", "b"]),
    ("sub/deeper", ["sub", "deeper"]),
    ("steps/x/seed", ["20", "x", "5"]),
    ("../up/steps", ["..", "up", "20"]),
    ("a/, steps", ["a-20"]),  # a trailing / is dropped, as before
])
def test_every_step_of_a_key_is_kept(si, keys, expected):
    prompt = {"3": {"class_type": "KSampler", "inputs": {"seed": 5, "steps": 20}}}
    assert name(si, keys, prompt) == os.sep.join(expected)


# --- jobs.json --------------------------------------------------------------------------------


def save_job(si, folder, filename="jobs.json"):
    si.save_job("basic, prompt", {}, "pre", None, None, "", "8x8", str(folder), filename, TS)


def test_a_broken_jobs_json_is_kept(si, tmp_path, caplog):
    (tmp_path / "jobs.json").write_text('{"old": {"resolution": "1x1"', encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        save_job(si, tmp_path)
    kept = [f for f in os.listdir(tmp_path) if f.startswith("jobs.json.bad-")]
    assert len(kept) == 1 and (tmp_path / kept[0]).read_text(encoding="utf-8") == '{"old": {"resolution": "1x1"'
    assert kept[0] in caplog.text
    assert list(json.loads((tmp_path / "jobs.json").read_text(encoding="utf-8")).values()) == [{"filename_prefix": "pre", "resolution": "8x8"}]


@pytest.mark.parametrize("text", ["[1, 2]", "null"])
def test_a_jobs_json_that_is_no_object_stops(si, tmp_path, text):
    (tmp_path / "jobs.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="jobs.json holds JSON that is not an object"):
        save_job(si, tmp_path)
    assert (tmp_path / "jobs.json").read_text(encoding="utf-8") == text and os.listdir(tmp_path) == ["jobs.json"]


def test_a_jobs_json_that_is_no_object_stops_before_any_image(si, tmp_path):
    folder = tmp_path / "out"
    folder.mkdir()
    (folder / "jobs.json").write_text("[1, 2]", encoding="utf-8")
    frames = (Image.new("RGB", (4, 4)) for _ in range(2))
    with pytest.raises(ValueError, match="jobs.json holds JSON that is not an object"):
        si.save_batch(frames, str(tmp_path), "4x4", TS, "img", "", "out", "", "-", "basic", False, "", False, 4, "last",
                      ".png", 90, False, None, None, {}, None)
    assert os.listdir(folder) == ["jobs.json"]


def test_jobs_json_is_replaced_in_one_step(si, tmp_path, monkeypatch):
    save_job(si, tmp_path)
    before = (tmp_path / "jobs.json").read_text(encoding="utf-8")

    def broken_dump(obj, fh, **kwargs):
        fh.write("{")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(si.json, "dump", broken_dump)
    with pytest.raises(RuntimeError):
        save_job(si, tmp_path)
    assert (tmp_path / "jobs.json").read_text(encoding="utf-8") == before
    assert sorted(os.listdir(tmp_path)) == ["jobs.json"]


# --- save_batch -------------------------------------------------------------------------------


def test_a_counter_that_collides_moves_on(si, tmp_path, monkeypatch):
    # a name read ambiguously (an empty delimiter beside a file name that starts with digits) can give a
    # counter whose name exists: it is passed over instead of written over
    folder = tmp_path / "out"
    folder.mkdir()
    (folder / "img-0001.png").write_bytes(b"old")
    monkeypatch.setattr(si, "latest_counter", lambda *args: 1)
    frames = (Image.new("RGB", (4, 4)) for _ in range(2))
    results = si.save_batch(frames, str(tmp_path), "4x4", TS, "img", "", "out", "", "-", "disabled", False, "",
                            False, 4, "last", ".png", 90, False, None, None, {}, None)
    assert [r["filename"] for r in results] == ["img-0002.png", "img-0003.png"]
    assert (folder / "img-0001.png").read_bytes() == b"old"
