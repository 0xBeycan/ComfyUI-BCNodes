"""Save Image node.

    BC_SaveImage (Save Image)

Saves an image batch under ComfyUI/output with folder and file names built
from prompt widget values (`sampler_name`, `13.cfg`, `ckpt_path`, `%F`,
`'fixed'`, `/subfolder`; a linked widget's value followed through primitive
and Seed nodes), kept inside the output directory, a per-folder counter, an optional job JSON and the
prompt + workflow embedded per format (PNG text chunks; EXIF `Make` /
`ImageDescription` for WebP, AVIF, JXL, JPEG, TIFF; none for JPEG 2000,
GIF, BMP), and beside them the running prompt's performance while the
Process Monitor is on (`bc_performance`, also written as <image>.performance.json). With
`image_preview` on the images are listed in the queue / history gallery but
never drawn under the node (web/js/save_image.js), so the node keeps
whatever size it was given.

PIL and folder_paths are imported inside the methods; the optional AVIF and
JXL Pillow plugins are imported only when a file of that type is written.
"""

import logging
import sys
from datetime import datetime

from .common import require_input

JOB_DATA_OPTIONS = ["disabled", "prompt", "basic, prompt", "basic, sampler, prompt", "basic, models, sampler, prompt"]


class SaveImage:
    @classmethod
    def INPUT_TYPES(cls):
        from ..libs.files import COUNTER_POSITIONS
        from ..libs.image_write import DEFAULT_QUALITY, output_extensions

        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI", "multiline": False, "tooltip": "Fixed string the file name starts with"}),
                "filename_keys": ("STRING", {"default": "sampler_name, cfg, steps, %F %H-%M-%S", "multiline": True, "tooltip": (
                    "Comma separated keys appended to the file name, in this order. Any widget name of any node works "
                    "(`sampler_name, scheduler, cfg, denoise`, `ckpt_name`, `vae_name`, `model_name`); `13.cfg` picks node 13; "
                    "`resolution` is WxH; `%F %H-%M-%S` is a strftime format; `'text'` is a fixed string; `/sub` starts a subfolder. "
                    "A widget fed by a link from a primitive or Seed node takes that node's value.")}),
                "foldername_prefix": ("STRING", {"default": "", "multiline": False, "tooltip": "Fixed string the subfolder name starts with"}),
                "foldername_keys": ("STRING", {"default": "ckpt_name", "multiline": True, "tooltip": "Same rules as filename_keys; `/` makes nested subfolders. A folder outside ComfyUI's output directory is refused"}),
                "delimiter": ("STRING", {"default": "-", "multiline": False, "tooltip": "One character placed between the parts; `/` makes subfolders"}),
                "save_job_data": (JOB_DATA_OPTIONS, {"default": "disabled", "tooltip": "Append an entry per job to jobs.json in the subfolder: prompt texts, basic data, sampler settings, loaded models"}),
                "job_data_per_image": ("BOOLEAN", {"default": False, "tooltip": "One <image>.json per image instead of jobs.json"}),
                "job_custom_text": ("STRING", {"default": "", "multiline": False, "tooltip": "Free text saved with the job data"}),
                "save_metadata": ("BOOLEAN", {"default": True, "tooltip": "Embed prompt and workflow in the image, and the run's performance so far while the Process Monitor is on, its node times included, also written beside the image as <image>.performance.json (PNG text chunks; EXIF for WebP / AVIF / JXL / JPEG / TIFF, at most 64 KB in JPEG; none for JPEG 2000 / GIF / BMP). ComfyUI's --disable-metadata turns it off"}),
                "counter_digits": ("INT", {"default": 4, "min": 0, "max": 8, "step": 1, "display": "slider", "tooltip": (
                    "Digits of the image counter: 3 gives image_001.png. Continues from the highest counter in the subfolder and never "
                    "writes over a file; 0 disables it: one fixed name, replaced on every run, one image per batch")}),
                "counter_position": (COUNTER_POSITIONS, {"default": "last", "tooltip": "image_001.png or 001_image.png"}),
                "one_counter_per_folder": ("BOOLEAN", {"default": True, "tooltip": "Unused"}),
                "image_preview": ("BOOLEAN", {"default": True, "tooltip": "List the saved images in the queue / history gallery. They are never drawn under the node"}),
                "output_ext": (output_extensions(), {"default": ".webp", "tooltip": "File format; AVIF and JXL appear when their Pillow plugins are installed"}),
                "quality": ("INT", {"default": DEFAULT_QUALITY, "min": 0, "max": 100, "step": 1, "display": "slider", "tooltip": (
                    "Encoder quality for JPEG / JXL / WebP / AVIF (100 = lossless for WebP / JXL; AVIF has no lossless mode, 100 is its "
                    "highest quality, with 4:4:4 chroma). JPEG 2000: below 100 lossy at "
                    "Pillow's default rate (every value below 100 gives the same file), 100 lossless. PNG maps it to compression level 0-4 "
                    "in steps of 20 (1-19: 0, 20-39: 1, 40-59: 2, 60-79: 3, 80-100: 4; PNG is lossless at every level, a "
                    "lower one writes faster and larger). TIFF, GIF and BMP do not use it. 0 = the default 90")}),
                "named_keys": ("BOOLEAN", {"default": False, "tooltip": "Prefix each value with its key: prefix-seed=123456-cfg=5.0-0001.webp"}),
            },
            "optional": {
                "positive_text_opt": ("STRING", {"forceInput": True, "tooltip": "Saved as positive_prompt in the job data"}),
                "negative_text_opt": ("STRING", {"forceInput": True, "tooltip": "Saved as negative_prompt in the job data"}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "BCNodes/image"
    SEARCH_ALIASES = ["BCNodes", "save image", "save image extended", "webp", "avif"]
    DESCRIPTION = (
        "Saves images under ComfyUI/output with folder and file names built from prompt values.\n"
        "\n"
        "Keys: any widget name (`sampler_name`, `cfg`, `ckpt_name`; the highest-numbered node wins), "
        "`13.cfg` for node 13, `ckpt_path` / `lora_path` / `control_net_path` for the model's folder, "
        "`resolution`, strftime formats (`%F` = 2024-05-22, `%H-%M-%S`), `'fixed text'`, and `/sub` or "
        "`./sub` to step into a subfolder. A folder outside ComfyUI's output directory is refused.\n"
        "\n"
        "Prompt and workflow are embedded as PNG text chunks, and as EXIF `Make` (prompt) and "
        "`ImageDescription` (workflow) in WebP, AVIF, JXL, JPEG and TIFF; JPEG 2000, GIF and BMP get none. "
        "JPEG's EXIF holds at most 64 KB: a larger prompt + workflow stops the save (turn save_metadata off "
        "or save as PNG / WebP). ComfyUI loads PNG and WebP back."
    )

    def save_images(self, images, filename_prefix, filename_keys, foldername_prefix, foldername_keys, delimiter,
                    save_job_data, job_data_per_image, job_custom_text, save_metadata, counter_digits, counter_position,
                    one_counter_per_folder, image_preview, output_ext, quality, named_keys,
                    positive_text_opt=None, negative_text_opt=None, prompt=None, extra_pnginfo=None):
        import folder_paths
        from comfy.cli_args import args
        from PIL import Image  # noqa: F401 - unused here: a missing Pillow must fail before the empty-batch guard

        from ..libs.image import tensor_to_pil_u8
        from ..pipelines.save_image import save_batch

        if len(require_input(images, "Save Image", "images", "IMAGE")) == 0:
            return {"ui": {"images": []}}
        if counter_digits == 0 and len(images) > 1:
            raise ValueError(f"Save Image: counter_digits 0 writes one fixed name, so the {len(images)} images of this "
                             "batch would overwrite each other; set counter_digits to 1 or more")
        if save_metadata and args.disable_metadata:
            logging.info("[BCNodes] Save Image: ComfyUI runs with --disable-metadata, so the prompt and workflow are "
                         "not embedded (save_metadata is on)")
            save_metadata = False
        if delimiter:
            delimiter = delimiter[0]
        output_dir = folder_paths.get_output_directory()
        frames = (tensor_to_pil_u8(image) for image in images)  # each frame converted when it is written
        resolution = f"{images.shape[2]}x{images.shape[1]}"
        timestamp = datetime.now()

        results = save_batch(frames, output_dir, resolution, timestamp, filename_prefix, filename_keys, foldername_prefix,
                             foldername_keys, delimiter, save_job_data, job_data_per_image, job_custom_text, save_metadata,
                             counter_digits, counter_position, output_ext, quality, named_keys, positive_text_opt,
                             negative_text_opt, prompt, extra_pnginfo, performance() if save_metadata else None)
        return {"ui": {"images": results if image_preview else []}}


def performance():
    """The running prompt's performance from the Process Monitor (bc_performance_metadata on ComfyUI's server, the
    contract in nodes/process_monitor.py), or None: the monitor off, no prompt running, no server. The server is read
    from sys.modules, never imported (aiohttp would load with the node)."""
    server = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
    read = getattr(server, "bc_performance_metadata", None)
    return read() if callable(read) else None


NODE_CLASS_MAPPINGS = {"BC_SaveImage": SaveImage}
NODE_DISPLAY_NAME_MAPPINGS = {"BC_SaveImage": "Save Image"}
