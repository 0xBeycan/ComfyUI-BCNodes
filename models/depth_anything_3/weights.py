"""Where the Depth Anything 3 weights live and their download.

The files are ComfyUI's own repackage of the authors' checkpoints (Comfy-Org/Depth-Anything-3, the
layout core's loader reads) in float16, the dtype core runs them in on CUDA, downloaded from
beycanai/Depth-Anything (the float32 ones earlier versions downloaded are used where they are) and kept in
core's `geometry_estimation` folder, so core's Load Depth Anything 3 node and this pack share them. Only the four Apache-2.0 models are offered (DA3-Large,
DA3-Giant and DA3Nested are CC-BY-NC)."""

FOLDER_KEY = "geometry_estimation"
REPO = "beycanai/Depth-Anything"
FILES = {
    "v3-small": "depth_anything_3_small_fp16.safetensors",
    "v3-base": "depth_anything_3_base_fp16.safetensors",
    "v3-mono-large": "depth_anything_3_mono_large_fp16.safetensors",
    "v3-metric-large": "depth_anything_3_metric_large_fp16.safetensors",
}


def weights_path(name):
    """The file of model `name`, fetched into models/geometry_estimation when no folder of that
    key holds it."""
    from ..common.download import file_held, model_file

    filename = file_held(FOLDER_KEY, (FILES[name], FILES[name].replace("_fp16", "")))
    return model_file(FOLDER_KEY, filename, f"https://huggingface.co/{REPO}/resolve/main/{filename}")
