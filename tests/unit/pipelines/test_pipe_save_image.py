"""pipelines/save_image.py, Save Image's flow:

- the job JSON's `loras`: every LoRA loader's name, shared across the prompt walk; only name widgets
  (lora_name, lora_N), never a strength; a Power Lora Loader row's LoRA only when the row applies (on,
  at a strength other than 0);
- a widget fed by a link ([node id, slot] in the prompt) takes the value the link brings when the prompt
  holds it: through core's primitive nodes and the pack's Seed, a chain of them, and a subgraph's flattened
  ids; the name, `lora_path` / `lora_name`, the job JSON (its LoRAs and prompt texts too) all read it. A
  value that exists only at run time (another node's output, Seed at -1, a cycle, a node not in the
  prompt) is never a value: a name key falls back to its literal with a console line naming the source
  node, the job JSON leaves it out with a console line, and another node's real value still wins; each key
  is looked up on its own, so `3.seed` never takes the value an earlier `seed` key found elsewhere;
- a key with several path steps keeps every step; `..` is no step of the grammar: a folder or image that
  ends up outside the output directory stops the save, naming it, before anything is written; read as the
  file system resolves it, so a link in the output directory that leads out (a folder, an image name, a
  job file) stops it too, jobs.json before it is read or any image written;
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


def test_a_link_to_a_node_not_in_the_prompt_is_not_a_name(si, caplog):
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
    assert "`lora_name` is fed by a link from node #8" in caplog.text


def test_a_node_key_never_takes_what_an_earlier_key_found_elsewhere(si, caplog):
    prompt = linked_prompt()
    prompt["2"] = {"class_type": "KSampler", "inputs": {"seed": 5}}
    with caplog.at_level(logging.WARNING):
        assert name(si, "seed, 3.seed", prompt) == "5-seed"  # node 3's seed is linked: its literal, not node 2's 5
    assert "#9" in caplog.text


@pytest.mark.parametrize("source", [
    {"class_type": "PrimitiveInt", "inputs": {"value": 77}},
    {"class_type": "BC_Seed", "inputs": {"seed": 77}},
    {"class_type": "PrimitiveInt", "inputs": {"value": ["10", 0]}},  # a chain: node 10 holds the value
])
def test_a_link_from_a_value_node_gives_its_value(si, caplog, source):
    prompt = linked_prompt()
    prompt["9"] = source
    prompt["10"] = {"class_type": "PrimitiveInt", "inputs": {"value": 77}}
    with caplog.at_level(logging.WARNING):
        assert name(si, "seed, 3.seed, steps", prompt) == "77-77-20"
        assert si.find_parameter_values(["seed", "steps"], prompt) == {"seed": 77, "steps": 20}
    assert caplog.text == ""


def test_a_subgraph_link_is_followed_by_its_flattened_id(si):
    prompt = {"5:3": {"class_type": "KSampler", "inputs": {"cfg": ["5:12", 0]}},
              "5:12": {"class_type": "PrimitiveFloat", "inputs": {"value": 4.5}}}
    assert name(si, "cfg", prompt) == "4.5"


@pytest.mark.parametrize("source, said", [
    ({"class_type": "BC_MathExpression", "inputs": {"expression": "a + 1", "a": 3}},
     "from node #9 (BC_MathExpression), whose value exists only at run time"),
    ({"class_type": "BC_Seed", "inputs": {"seed": -1}}, "from node #9 (BC_Seed at -1: a new seed each run), whose value"),
    ({"class_type": "PrimitiveInt", "inputs": {"value": ["9", 0]}}, "from node #9 (PrimitiveInt), a loop of links"),
])
def test_a_value_that_exists_only_at_run_time_stays_the_key(si, caplog, source, said):
    prompt = linked_prompt()
    prompt["9"] = source
    with caplog.at_level(logging.WARNING):
        assert name(si, "3.seed", prompt) == "seed"  # node 3's: BC_Seed has a `seed` widget of its own
        assert si.find_parameter_values(["steps"], prompt) == 20
        assert si.find_parameter_values(["sampler_seed"], {"3": {"inputs": {"sampler_seed": ["9", 0]}}, "9": source}) is None
    assert caplog.text.count(said) == 2


def test_a_linked_lora_name_from_a_primitive_gives_its_path_and_its_name(si):
    prompt = linked_prompt()
    prompt["8"] = {"class_type": "PrimitiveString", "inputs": {"value": "styles/ink.safetensors"}}
    assert name(si, "lora_path, lora_name", prompt) == "styles-ink"
    assert si.find_parameter_values(["ckpt_name", "loras"], prompt) == {"loras": "styles/ink"}  # as an unlinked name


def test_prompt_texts_follow_a_link(si, caplog):
    prompt = {"3": {"class_type": "KSampler", "inputs": {"positive": ["4", 0], "negative": ["5", 0]}},
              "4": {"class_type": "CLIPTextEncode", "inputs": {"text": ["6", 0]}},
              "5": {"class_type": "CLIPTextEncode", "inputs": {"text": ["7", 0]}},
              "6": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "a cat"}},
              "7": {"class_type": "BC_PromptList", "inputs": {"multiline_text": "x"}}}
    with caplog.at_level(logging.WARNING):
        assert si.prompt_texts(prompt) == {"positive_prompt": "a cat"}
    assert "negative" in caplog.text and "node #7 (BC_PromptList)" in caplog.text


# --- path steps -------------------------------------------------------------------------------


@pytest.mark.parametrize("keys, expected", [
    ("/a/b", ["a", "b"]),
    ("sub/deeper", ["sub", "deeper"]),
    ("steps/x/seed", ["20", "x", "5"]),
    ("./up/steps", [".", "up", "20"]),
    ("a/, steps", ["a-20"]),  # a trailing / is dropped, as before
])
def test_every_step_of_a_key_is_kept(si, keys, expected):
    prompt = {"3": {"class_type": "KSampler", "inputs": {"seed": 5, "steps": 20}}}
    assert name(si, keys, prompt) == os.sep.join(expected)


@pytest.mark.parametrize("changes", [
    dict(foldername_keys="../up"),  # `..` is no step of the grammar: it leads out
    dict(foldername_keys="text"),  # a widget value that leads out
    dict(filename_prefix="../../img"),
    dict(filename_prefix="/", filename_keys="", counter_digits=0),  # the fixed name of an empty file name
])
def test_a_folder_outside_the_output_directory_stops_before_anything_is_written(si, tmp_path, changes):
    output = tmp_path / "a" / "b" / "output"
    output.mkdir(parents=True)
    kw = dict(filename_prefix="img", filename_keys="", foldername_keys="", counter_digits=4)
    kw.update(changes)
    prompt = {"3": {"class_type": "StringConstant", "inputs": {"text": "../../escape"}}}
    with pytest.raises(ValueError, match="outside ComfyUI's output directory"):
        si.save_batch((Image.new("RGB", (4, 4)) for _ in range(1)), str(output), "4x4", TS, kw["filename_prefix"],
                      kw["filename_keys"], "", kw["foldername_keys"], "-", "disabled", False, "", False,
                      kw["counter_digits"], "last", ".png", 90, False, None, None, prompt, None)
    assert sorted(tmp_path.rglob("*")) == [tmp_path / "a", tmp_path / "a" / "b", output]


def test_a_folder_that_steps_back_inside_the_output_directory_is_written(si, tmp_path):
    results = si.save_batch((Image.new("RGB", (4, 4)) for _ in range(1)), str(tmp_path), "4x4", TS, "img", "", "",
                            "a/../b", "-", "disabled", False, "", False, 4, "last", ".png", 90, False, None, None, {}, None)
    assert results == [{"filename": "img-0001.png", "subfolder": "b", "type": "output"}]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b"]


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


# --- links that lead out of the output directory ------------------------------------------------


def save(si, output, foldername_keys="", filename_prefix="img", save_job_data="disabled", per_image=False, digits=4):
    return si.save_batch((Image.new("RGB", (4, 4)) for _ in range(1)), str(output), "4x4", TS, filename_prefix, "", "",
                         foldername_keys, "-", save_job_data, per_image, "", False, digits, "last", ".png", 90, False, None,
                         None, {}, None)


def test_a_folder_link_that_leads_out_stops_before_anything_is_written(si, tmp_path):
    output, elsewhere = tmp_path / "output", tmp_path / "elsewhere"
    output.mkdir()
    elsewhere.mkdir()
    os.symlink(elsewhere, output / "link")
    for keys in ("link", "link/deeper"):
        with pytest.raises(ValueError, match="outside ComfyUI's output directory"):
            save(si, output, foldername_keys=keys)
    assert list(elsewhere.iterdir()) == []


def test_an_image_name_that_is_a_link_out_is_passed_over_or_stops(si, tmp_path):
    output, elsewhere = tmp_path / "output", tmp_path / "elsewhere"
    output.mkdir()
    elsewhere.mkdir()
    os.symlink(elsewhere / "planted.png", output / "img-0001.png")  # a link to a file not there yet
    assert save(si, output)[0]["filename"] == "img-0002.png"  # the counter passes the name over
    os.symlink(elsewhere / "planted.png", output / "img.png")
    with pytest.raises(ValueError, match="outside ComfyUI's output directory"):  # the fixed name of counter_digits 0
        save(si, output, digits=0)
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("per_image, name", [(False, "jobs.json.tmp"), (True, "img-0001.json.tmp")])
def test_a_job_file_that_is_a_link_out_stops(si, tmp_path, per_image, name):
    output, elsewhere = tmp_path / "output", tmp_path / "elsewhere"
    output.mkdir()
    elsewhere.mkdir()
    os.symlink(elsewhere / "planted.json", output / name)
    with pytest.raises(ValueError, match=f"^Save Image: the job file .*{name} is a link that leads out of its folder"):
        save(si, output, save_job_data="basic, prompt", per_image=per_image)
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("text", ["not json", '{"secret": 1}'])
def test_a_jobs_json_that_is_a_link_out_stops_before_it_is_read_or_any_image_written(si, tmp_path, text):
    # save_batch reads jobs.json before the first image (a file it cannot add to stops the save there): through a link
    # that leads out it would read the file outside, and keep one that is not JSON by renaming the link
    output, elsewhere = tmp_path / "output", tmp_path / "elsewhere"
    output.mkdir()
    elsewhere.mkdir()
    (elsewhere / "secret.json").write_text(text, encoding="utf-8")
    os.symlink(elsewhere / "secret.json", output / "jobs.json")
    with pytest.raises(ValueError, match="^Save Image: the job file .*jobs.json is a link that leads out of its folder"):
        save(si, output, save_job_data="basic, prompt")
    assert os.listdir(output) == ["jobs.json"] and os.path.islink(output / "jobs.json")
    assert os.listdir(elsewhere) == ["secret.json"] and (elsewhere / "secret.json").read_text(encoding="utf-8") == text


def test_a_link_that_stays_inside_is_written_through(si, tmp_path):
    output = tmp_path / "output"
    (output / "real").mkdir(parents=True)
    os.symlink(output / "real", output / "link")
    assert save(si, output, foldername_keys="link") == [{"filename": "img-0001.png", "subfolder": "link", "type": "output"}]
    assert os.listdir(output / "real") == ["img-0001.png"]
