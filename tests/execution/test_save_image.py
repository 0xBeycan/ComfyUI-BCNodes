"""Save Image and Save Image With Caption on the real server: names from the prompt's own widgets, files under the
server's output/, ui.images only when image_preview is on, the counter continued from the folder, and a folder
outside the output directory refused."""

import os

from _prompt import N

SAVE = dict(filename_prefix="shot", filename_keys="width, 1.height", foldername_prefix="", foldername_keys="run",
            delimiter="-", save_job_data="basic, prompt", job_data_per_image=False, job_custom_text="",
            save_metadata=True, counter_digits=3, counter_position="last", one_counter_per_folder=True,
            image_preview=True, output_ext=".png", quality=90, named_keys=False)


def saved(width=40, **changes):
    return {"1": N("EmptyImage", width=width, height=24, batch_size=1, color=8355711),
            "2": N("BC_SaveImage", images=["1", 0], **dict(SAVE, **changes))}


def test_save_image_writes_lists_writes_jobs_json_is_cached_and_continues_the_counter(comfy_server, run_twice):
    output = comfy_server.base / "output"
    first, executed = run_twice(saved())
    # core adds a "metadata" entry (the file's kind and size) to each listed file (comfy_execution/media_enrichment.py)
    listed = [{k: v for k, v in e.items() if k != "metadata"} for e in first.outputs["2"]["images"]]
    # writes output/run/shot-40-24-001.png and lists it for the gallery
    assert (output / "run" / "shot-40-24-001.png").is_file()
    assert listed == [{"filename": "shot-40-24-001.png", "subfolder": "run", "type": "output"}]
    # jobs.json written
    assert (output / "run" / "jobs.json").is_file()
    # cached on the second queue
    assert executed == []
    # image_preview off -> counter continues to 002, nothing listed
    result = comfy_server.run(saved(image_preview=False))
    assert result.error is None, result.error
    assert (output / "run" / "shot-40-24-002.png").is_file() and result.outputs["2"]["images"] == []


def test_save_image_names_a_width_linked_from_primitive_int_by_its_value(comfy_server):
    # a widget fed by a link from a primitive node is named by that node's value, as the executed prompt holds it
    prompt = saved(width=["3", 0], foldername_keys="linked", save_job_data="disabled")
    prompt["3"] = N("PrimitiveInt", value=48)
    result = comfy_server.run(prompt)
    assert result.error is None, result.error
    assert (comfy_server.base / "output" / "linked" / "shot-48-24-001.png").is_file(), result.outputs["2"]["images"]


def test_save_image_to_a_folder_outside_the_output_directory_stops_the_run_writing_nothing(comfy_server):
    result = comfy_server.run(saved(foldername_keys="../escaped", save_job_data="disabled"))
    # validated (queued), then stopped
    assert result.prompt_id is not None and result.error is not None
    assert not (comfy_server.base / "escaped").exists()


def captioned(batch, folder="output"):
    """ComfyUI's get_save_image_path fills %width% / %height% and continues the counter from the folder; each image
    has the caption next to it under its name; Preview as Text shows the `filename` output."""
    return {
        "1": N("EmptyImage", width=40, height=24, batch_size=batch, color=8355711),
        "2": N("PrimitiveString", value="a photo of subject_a"),
        "3": N("BC_SaveImageWithCaption", images=["1", 0], filename_prefix="captioned/shot-%width%x%height%",
               output_folder=folder, caption_file_extension="caption", caption=["2", 0]),
        "4": N("PreviewAny", source=["3", 0]),
    }


def listing(folder):
    return sorted(os.listdir(folder)) if os.path.isdir(folder) else []


def test_save_image_with_caption_writes_each_image_with_its_caption_is_cached_and_continues_the_counter(comfy_server,
                                                                                                      run_twice):
    folder = comfy_server.base / "output" / "captioned"
    first, executed = run_twice(captioned(2))
    # output/captioned/shot-40x24_00001_.png + .caption, 00002 likewise, the caption as given
    assert listing(folder) == ["shot-40x24_00001_.caption", "shot-40x24_00001_.png", "shot-40x24_00002_.caption",
                               "shot-40x24_00002_.png"]
    assert (folder / "shot-40x24_00002_.caption").read_text(encoding="utf-8") == "a photo of subject_a"
    assert first.outputs["4"]["text"] == ["shot-40x24_00002_.png"]
    # cached on the second queue
    assert executed == []
    # the next prompt continues the counter to 00003
    result = comfy_server.run(captioned(1))
    assert result.error is None, result.error
    assert result.outputs["4"]["text"] == ["shot-40x24_00003_.png"] and len(listing(folder)) == 6, listing(folder)


def test_save_image_with_caption_to_an_absolute_folder_outside_the_output_directory_stops_naming_it(comfy_server,
                                                                                                    tmp_path):
    dataset = str(tmp_path / "bcnodes_dataset" / "set_a")
    result = comfy_server.run(captioned(1, dataset))
    assert result.error is not None
    # nothing written
    assert not os.path.exists(os.path.dirname(dataset))
    assert f"output_folder {dataset!r} is {dataset}, outside ComfyUI's output directory" in result.error[
        "exception_message"]


def test_save_image_with_caption_to_an_absolute_folder_inside_the_output_directory_uses_it(comfy_server):
    absolute = comfy_server.base / "output" / "captioned_set"
    result = comfy_server.run(captioned(1, str(absolute)))
    assert result.error is None, result.error
    # the prefix folder inside it
    assert listing(absolute / "captioned") == ["shot-40x24_00001_.caption", "shot-40x24_00001_.png"], listing(absolute)
