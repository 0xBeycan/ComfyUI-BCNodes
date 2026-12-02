"""The pose model files: ComfyUI-BCVideoNodes' own, at its paths, so a machine with both packs downloads each once.
Each is a file in ComfyUI's `detection` model folder, downloaded there when missing from the detection folder of
beycanai/utility-models (checkpoint.py reads the format)."""

FOLDER = "detection"
URL = "https://huggingface.co/beycanai/utility-models/resolve/main/detection/"
DETECTOR = "yolov10x_fp32.safetensors"
POSE = "vitpose_h_wholebody_fp16.safetensors"


def weights_path(filename):
    """The path of `filename` in ComfyUI's detection folders, downloaded into the first of them when missing."""
    from ..common.download import model_file

    return model_file(FOLDER, filename, URL + filename)
