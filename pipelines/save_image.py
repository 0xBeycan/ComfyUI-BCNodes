"""Save Image flow: folder and file names built from the prompt's widget values (custom_name
and its key grammar; a linked widget's value followed through the prompt, libs/prompt_links), the job JSON
(save_job, prompt_texts, find_parameter_values) and the save loop (save_batch: target folder, kept
inside the output directory with links followed, counter, image names, one write_image per frame, job
data, gallery entries). Takes PIL frames and plain values; the node keeps folder_paths, the clock and the ui
payload.

Save Image With Caption's flow is at the end: its target folder (caption_folder, inside the output
directory), its caption extension check (caption_extension) and its save loop (save_with_captions: one
PNG per frame and the caption next to it under the same name, never over an existing file, each file
inside the output directory).
"""

import json
import logging
import os
import re
from pathlib import Path

from ..libs.files import check_in_folder, check_in_output, inside, latest_counter
from ..libs.image_write import write_image
from ..libs.prompt_links import widget_value

MODEL_EXTENSIONS = (".safetensors", ".ckpt", ".pt", ".bin", ".pth")

# `x_path` keys need the matching `x_name` widget: the path is its parent dir.
PATH_KEYS = {"ckpt_path": "ckpt_name", "control_net_path": "control_net_name", "lora_path": "lora_name"}
NAME_KEYS = {name: path for path, name in PATH_KEYS.items()}


def strip_model_extension(value):
    if isinstance(value, str):
        for ext in MODEL_EXTENSIONS:
            value = value.removesuffix(ext)
    return value


def find_keys(prompt, wanted, found, linked, root):
    """Walks `prompt` (a node, or the whole prompt `root`) and records the value of
    every widget named in `wanted` into `found`. Later matches overwrite
    earlier ones, so with the whole prompt the highest node id wins. `x_path`
    and `x_name` come from the same widget; `x_path` takes precedence. A
    widget fed by a link takes the value the link brings (widget_value); one
    that exists only at run time goes into `linked` (key -> where the link
    stops) instead."""
    for key, value in prompt.items():
        if key in wanted:
            if isinstance(value, dict):
                value = value.get("content", "")  # checkpoint-with-thumbnail widget form
            out_key = NAME_KEYS[key] if key in NAME_KEYS and NAME_KEYS[key] in wanted else key
            value, where = widget_value(value, root)
            if where is not None:
                linked[out_key] = where
            elif out_key != key:
                found[out_key] = strip_model_extension(str(Path(value).parent))
            elif key in NAME_KEYS:
                found[key] = strip_model_extension(Path(value).name)
            else:
                found[key] = strip_model_extension(value)
        elif isinstance(value, dict):
            find_keys(value, wanted, found, linked, root)


LORA_NAME_KEY = re.compile(r"lora(_name)?(_\d+)?")
NO_LORA = (None, "", "None")


def find_parameter_values(target_keys, prompt):
    """The job JSON's flat lookup: last occurrence of each target key anywhere
    in the prompt, plus the LoRA of every LoRA name widget (lora_name, lora_N;
    a Power Lora Loader row's when the row applies: on, at a strength other
    than 0) joined as `loras`. A widget fed by a link takes the value the link
    brings (widget_value); one that exists only at run time is left out, with a
    console line (a LoRA name's too)."""
    found, loras, linked = {}, [], {}
    _parameter_values(target_keys, prompt, found, loras, linked, prompt)
    if loras:
        found["loras"] = ", ".join(loras)
    for key, where in linked.items():
        if key not in found:
            logging.warning("[BCNodes] Save Image: job data: `%s` is fed by a link from %s; it is left out", key, where)
    if len(target_keys) == 1:
        return found.get(target_keys[0])
    return found


def _parameter_values(target_keys, prompt, found, loras, linked, root):
    for key, value in prompt.items():
        if "loras" in target_keys and LORA_NAME_KEY.fullmatch(key):
            if isinstance(value, dict) and "lora" in value:  # a Power Lora Loader row, as the loader applies it
                if value.get("on") and value["lora"] not in NO_LORA and float(value.get("strength", 1.0)) != 0:
                    loras.append(str(strip_model_extension(value["lora"])))
                continue
            name, where = widget_value(value, root)
            if where is not None:
                linked[key] = where
            elif isinstance(name, str) and name not in NO_LORA:
                loras.append(strip_model_extension(name))
        if isinstance(value, dict):
            _parameter_values(target_keys, value, found, loras, linked, root)
        if key in target_keys:
            value, where = widget_value(value, root)
            if where is not None:
                linked[key] = where
            else:
                found[key] = strip_model_extension(value)


def custom_name(keys, prefix, delimiter, prompt, resolution, timestamp, named_keys):
    """Builds a folder or file name from `keys`, each one of:

        %F %H-%M-%S     strftime format
        'fixed'         quoted fixed string
        /sub or ./sub   a subfolder step before the key (trailing / dropped)
        sub/deeper      one subfolder per step, each step a key of its own
        13.cfg          widget `cfg` of node 13 (falls back to any node)
        cfg             widget `cfg` of the highest-numbered node that has it (a widget fed
                        by a link: the value it brings, widget_value; one that exists only
                        at run time: the key literal, with a console line)
        resolution      WxH of the first image
        ckpt_path       parent folder of the checkpoint widget
        anything else   kept as a literal
    """
    parts = []
    if prefix:
        parts.append(timestamp.strftime(prefix) if "%" in prefix else prefix)

    if prompt is not None and keys != [""]:
        for key in (step for key in keys for step in key_steps(key)):
            if not key:
                continue
            found, linked = {}, {}  # each key on its own: "3.seed" never takes what "seed" found elsewhere
            value = None
            node_key = None

            if "%" in key:
                value = timestamp.strftime(key)

            if "/" in key:
                pieces = re.split("/+", key)
                if pieces[0] in ("", "."):
                    parts.append(pieces[0] + "/")
                    key = pieces[1]
                    if not key:
                        continue
                else:
                    key = pieces[0]

            if (key.startswith("'") and key.endswith("'")) or (key.startswith('"') and key.endswith('"')):
                value = key

            if value is None:
                split = key.split(".")
                if len(split) == 2:
                    if "" not in split:
                        if split[0].isdecimal():
                            node, node_key = split
                            scope = prompt[node] if node in prompt else prompt
                            if node not in prompt:
                                logging.warning("[BCNodes] Save Image: node #%s not in the prompt, looking for `%s` in "
                                                "every node", node, node_key)
                            find_keys(scope, wanted_keys(node_key), found, linked, prompt)
                        else:
                            value = strip_model_extension(key)  # string.string: a literal
                    else:
                        value = key  # ".string", "string." or "."
                else:
                    node_key = key
                    if node_key == "resolution":
                        value = resolution
                    else:
                        find_keys(prompt, wanted_keys(node_key), found, linked, prompt)

            if value is None and node_key is not None:
                if node_key in found:
                    value = f"{node_key}={found[node_key]}" if named_keys else found[node_key]
                else:
                    if node_key in linked:
                        logging.warning("[BCNodes] Save Image: `%s` is fed by a link from %s, so the name takes `%s` "
                                        "as it is", node_key, linked[node_key], node_key)
                    value = node_key

            if isinstance(value, str):
                if node_key not in PATH_KEYS:
                    value = strip_model_extension(value)
            elif isinstance(value, float):
                value = float(f"{value:.10g}")
            parts.append(str(value))

    parts = [p.strip() for p in parts if p]
    name = delimiter.join(parts).replace("/" + delimiter, "/").replace(delimiter + "/", "/").replace(delimiter + ".", ".")
    name = re.sub(r"\s+", " ", name).strip(delimiter).strip("/").strip(delimiter).rstrip(".")
    return re.sub(r'[*?:"<>|]', "", name).replace("/", os.sep)


def key_steps(key):
    """A key with several path steps as one key per step, each but the first starting with "/":
    "sub/deeper" -> ["sub", "/deeper"], "/a/b" -> ["/a", "/b"], "./x/y" -> ["./x", "/y"]. A leading
    "/" or "./" stays on the first step, a trailing "/" is dropped; a strftime key (with "%") is one
    step, its "/" its own. ".." is no step of its own: a literal, which leads out of the folder."""
    if "%" in key or "/" not in key:
        return [key]
    pieces = re.split("/+", key)
    lead = pieces[0] + "/" if pieces[0] in ("", ".") else None
    steps = [piece for piece in (pieces[1:] if lead is not None else pieces) if piece]
    if lead is not None:
        steps[:1] = [lead + (steps[0] if steps else "")]
    return [steps[0]] + ["/" + step for step in steps[1:]]


def wanted_keys(node_key):
    if node_key in PATH_KEYS:
        return [PATH_KEYS[node_key], node_key]
    return [node_key]


def prompt_texts(prompt):
    """positive / negative prompt text from the prompt when nothing was wired
    into the `*_text_opt` inputs: Efficiency Loader widgets, else the `text`
    widget behind a KSampler's positive / negative links."""
    texts = {}
    if prompt is None:
        return texts
    for nid, node in prompt.items():
        class_type = node.get("class_type")
        inputs = node.get("inputs", {})
        if class_type in ("Efficient Loader", "Eff. Loader SDXL"):
            if "positive" in inputs and "negative" in inputs:
                for side in ("positive", "negative"):
                    _prompt_text(texts, side, nid, inputs[side], prompt)
        elif class_type in ("KSampler", "KSamplerAdvanced", "UltimateSDUpscale"):
            for side in ("positive", "negative"):
                ref = inputs.get(side, [None])[0] if side in inputs else None
                text = prompt.get(str(ref), {}).get("inputs", {}).get("text")
                if text is not None:
                    _prompt_text(texts, side, ref, text, prompt)
    return texts


def _prompt_text(texts, side, nid, value, prompt):
    """texts[<side>_prompt] = the text `value` brings (widget_value); one that exists only at run time is left out,
    with a console line."""
    text, where = widget_value(value, prompt)
    if where is not None:
        logging.warning("[BCNodes] Save Image: job data: the %s prompt text of node #%s is fed by a link from %s; it is "
                        "left out", side, nid, where)
    else:
        texts[f"{side}_prompt"] = text


def save_job(save_job_data, prompt, filename_prefix, positive_text_opt, negative_text_opt, job_custom_text, resolution,
             folder, filename, timestamp):
    entry = {}
    if "basic" in save_job_data:
        if filename_prefix:
            entry["filename_prefix"] = filename_prefix
        entry["resolution"] = resolution
    if job_custom_text:
        entry["custom_text"] = job_custom_text
    if "models" in save_job_data:
        models = find_parameter_values(["ckpt_name", "loras", "vae_name", "model_name"], prompt or {})
        for out_key, key in (("checkpoint", "ckpt_name"), ("loras", "loras"), ("vae", "vae_name"), ("upscale_model", "model_name")):
            if models.get(key):
                entry[out_key] = models[key]
    if "sampler" in save_job_data:
        entry["sampler_parameters"] = find_parameter_values(["seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"], prompt or {})
    if "prompt" in save_job_data:
        if positive_text_opt is not None:
            entry["positive_prompt"] = positive_text_opt
        if negative_text_opt is not None:
            entry["negative_prompt"] = negative_text_opt
        if positive_text_opt is None and negative_text_opt is None:
            entry.update(prompt_texts(prompt))

    path, temp = job_file(folder, filename)
    existing = job_entries(path, timestamp)
    existing[timestamp.strftime("%c")] = entry
    write_json(path, temp, existing)


def job_file(folder, filename, what="Save Image: the job file"):
    """(the JSON file `filename` in `folder`, the temp file it is written through: beside it and moved over it in one
    step, so an interrupted write leaves the old file). A ValueError naming it (`what`), before either is read or
    written, when one is a link that leads out of the folder (save_batch: inside the output directory)."""
    path = os.path.join(folder, filename)
    temp = f"{path}.tmp"
    check_in_folder((path, temp), folder, what)
    return path, temp


def write_json(path, temp, data):
    """`data` into `path` through `temp` (job_file), in one step."""
    try:
        with open(temp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=4)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.remove(temp)


_NOT_JSON = object()


def job_entries(path, timestamp):
    """The entries of the job file at `path` ({} when there is none). One that is not valid JSON is kept under
    another name, with a console line, and {} comes back; one that holds other JSON than an object is a ValueError
    naming the file."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        try:
            existing = json.load(fh)
        except ValueError:  # not JSON, or not UTF-8 text
            existing = _NOT_JSON
    if existing is _NOT_JSON:  # kept under another name, never written over
        kept = f"{path}.bad-{timestamp.strftime('%Y%m%d-%H%M%S')}"
        os.replace(path, kept)
        logging.warning("[BCNodes] Save Image: %s is not valid JSON; it is kept as %s and a new one is started",
                        path, kept)
        return {}
    if not isinstance(existing, dict):
        raise ValueError(f"Save Image: {path} holds JSON that is not an object ({{...}}), so the job data cannot be "
                         "added to it; move or fix the file")
    return existing


def save_batch(frames, output_dir, resolution, timestamp, filename_prefix, filename_keys, foldername_prefix,
               foldername_keys, delimiter, save_job_data, job_data_per_image, job_custom_text, save_metadata,
               counter_digits, counter_position, output_ext, quality, named_keys, positive_text_opt, negative_text_opt,
               prompt, extra_pnginfo, performance=None):
    """Writes `frames` (PIL images) under output_dir/<folder name>/, the counter continued from
    the files already there (a name that exists is passed over; counter_digits 0 writes the one
    fixed name), plus the job JSON when asked; returns the gallery entries ({filename, subfolder,
    type}) in frame order. `performance`: written with the prompt (libs/image_write), and beside each image as
    <image name>.performance.json."""
    folder_name = custom_name([k.strip() for k in foldername_keys.split(",")], foldername_prefix, delimiter, prompt,
                              resolution, timestamp, named_keys)
    file_name = custom_name([k.strip() for k in filename_keys.split(",")], filename_prefix, delimiter, prompt,
                            resolution, timestamp, named_keys)
    output_dir = os.path.abspath(output_dir)
    target = os.path.abspath(os.path.join(output_dir, folder_name, file_name))  # ".." steps resolved: none is created
    folder, filename = (os.path.dirname(target), os.path.basename(target)) if file_name else (target, "")
    if not inside(folder, output_dir):
        raise ValueError(f"Save Image: the folder {folder} is outside ComfyUI's output directory ({output_dir}); a node "
                         "writes only inside it. A `..` step or a value with `..` in the folder or file keys or "
                         "prefixes leads out, and so does a link in the output directory to a folder outside it.")
    os.makedirs(folder, exist_ok=True)
    counter = latest_counter(folder, filename, counter_digits, counter_position, output_ext, delimiter)
    if save_job_data != "disabled" and not job_data_per_image:
        job_entries(job_file(folder, "jobs.json")[0], timestamp)  # a jobs.json it cannot add to stops before any image

    results = []
    for img in frames:
        if counter_digits > 0:
            while True:  # a name that exists is passed over, never written over
                if not filename:
                    image_name = f"{counter:0{counter_digits}}{output_ext}"
                elif counter_position == "last":
                    image_name = f"{filename}{delimiter}{counter:0{counter_digits}}{output_ext}"
                else:
                    image_name = f"{counter:0{counter_digits}}{delimiter}{filename}{output_ext}"
                if not os.path.exists(os.path.join(folder, image_name)):
                    break
                counter += 1
        else:
            image_name = f"{filename or filename_prefix}{output_ext}"
        image_path = os.path.join(folder, image_name)
        if not inside(image_path, output_dir):  # the fixed name of an empty file name is the raw prefix; a link
            raise ValueError(f"Save Image: the image {os.path.abspath(image_path)} is outside ComfyUI's output directory "
                             f"({output_dir}); a node writes only inside it. Change filename_prefix, or remove the "
                             "link of that name.")
        write_image(image_path, img, prompt, save_metadata, extra_pnginfo, quality, performance)
        if performance is not None:
            write_json(*job_file(folder, f"{image_name.removesuffix(output_ext)}.performance.json",
                                 "Save Image: the performance file"), performance)
        if save_job_data != "disabled" and job_data_per_image:
            save_job(save_job_data, prompt, filename_prefix, positive_text_opt, negative_text_opt, job_custom_text,
                     resolution, folder, f"{image_name.removesuffix(output_ext)}.json", timestamp)
        subfolder = os.path.relpath(folder, output_dir)
        results.append({"filename": image_name, "subfolder": "" if subfolder == "." else subfolder, "type": "output"})
        counter += 1

    if save_job_data != "disabled" and not job_data_per_image:
        save_job(save_job_data, prompt, filename_prefix, positive_text_opt, negative_text_opt, job_custom_text,
                 resolution, folder, "jobs.json", timestamp)
    return results


# --- Save Image With Caption -------------------------------------------------------------------

# the plain-text / data formats a caption file may take
CAPTION_EXTENSIONS = (".txt", ".caption", ".json", ".yaml", ".yml", ".md", ".csv", ".tsv", ".xml", ".log", ".ini", ".toml")
CAPTION_NODE = "Save Image With Caption"
OUTPUT_FOLDER = "output"  # an output_folder starting with it starts at ComfyUI's output directory
BATCH_NUM = "%batch_num%"  # in the file name: the frame's index in the batch
# write_image's PNG compression for quality 80-100: level 4, ComfyUI's own Save Image level
PNG_QUALITY = 100


def caption_folder(output_folder, output_dir):
    """The folder Save Image With Caption writes into, inside `output_dir` (ComfyUI's output
    directory): a relative `output_folder` inside it, a leading `output` naming output_dir itself
    ("output", "output/set" and "set" -> output_dir, output_dir/set, output_dir/set); an absolute
    one as it is. A folder outside output_dir (an absolute path elsewhere, `..` steps or a link that
    lead out) raises, naming it."""
    base = os.path.abspath(output_dir)
    if os.path.isabs(output_folder):
        folder = os.path.abspath(output_folder)
    else:
        parts = os.path.normpath(output_folder).split(os.sep)
        if parts[0] in (OUTPUT_FOLDER, "."):
            parts = parts[1:]
        folder = os.path.abspath(os.path.join(base, *parts))
    if not inside(folder, base):
        raise ValueError(f"{CAPTION_NODE}: output_folder {output_folder!r} is {folder}, outside ComfyUI's output "
                         f"directory ({base}); a node writes only inside it. Give a folder inside it: `output`, "
                         "`output/my_dataset` or `my_dataset`.")
    return folder


def caption_extension(value):
    """`value` as a caption file extension, its dot added when missing; anything that is not one
    of CAPTION_EXTENSIONS (a path, an executable, an empty value) raises."""
    extension = value if value.startswith(".") else "." + value
    if extension.lower() not in CAPTION_EXTENSIONS:
        raise ValueError(f"caption_file_extension {value!r} is not a plain-text format; use one of {', '.join(CAPTION_EXTENSIONS)}")
    return extension


def save_with_captions(frames, folder, filename, counter, caption, extension, prompt, save_metadata, extra_pnginfo,
                       output_dir):
    """Writes each PIL frame of `frames` into `folder` as <filename>_<counter, 5 digits>_.png
    (BATCH_NUM in `filename` is the frame's index) and, when `caption` is not None, `caption` next
    to it as <the same name><extension>. A name whose image or caption file exists already is
    passed over, the counter moving on, so no file is overwritten; each file is checked to lie
    inside `output_dir` (ComfyUI's output directory) before it is written. Returns the last image's
    file name ("" for no frames)."""
    file = ""
    for index, img in enumerate(frames):
        name = filename.replace(BATCH_NUM, str(index))
        while True:
            base = os.path.join(folder, f"{name}_{counter:05}_")
            if not os.path.exists(base + ".png") and (caption is None or not os.path.exists(base + extension)):
                break
            counter += 1
        check_in_output(base + ".png", output_dir, CAPTION_NODE)
        if caption is not None:
            check_in_output(base + extension, output_dir, CAPTION_NODE)
        write_image(base + ".png", img, prompt, save_metadata, extra_pnginfo, PNG_QUALITY)
        if caption is not None:
            with open(base + extension, "w", encoding="utf-8", newline="") as f:
                f.write(caption)
        file = os.path.basename(base) + ".png"
        counter += 1
    return file
