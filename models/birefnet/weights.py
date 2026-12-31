"""Where the BiRefNet weights live (ComfyUI's background_removal folder) and their download from beycanai/BiRefNet:
every checkpoint in float16, the dtype CUDA runs it in (elsewhere the loader computes in float32): the authors' file
as <name>.safetensors, or, for a checkpoint they release in float32 (CAST), its float16 copy as
<name>_fp16.safetensors. A CAST checkpoint's float32 file, which earlier versions downloaded, is used where it is."""

FOLDER_KEY = "background_removal"
REPO = "beycanai/BiRefNet"
CAST = ("BiRefNet-portrait", "BiRefNet-matting", "BiRefNet_lite", "BiRefNet_lite-2K", "Lucida")


def weights_path(name):
    from ..common.download import file_held, model_file

    names = (f"{name}_fp16.safetensors", f"{name}.safetensors") if name in CAST else (f"{name}.safetensors",)
    filename = file_held(FOLDER_KEY, names)
    return model_file(FOLDER_KEY, filename, f"https://huggingface.co/{REPO}/resolve/main/{filename}")
