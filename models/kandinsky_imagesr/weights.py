"""The Kandinsky ImageSR 2.0 files: the defaults and where they are downloaded from (beycanai/image-models: the
official INT8 ConvRot export of the transformer and the official bundle's VAE, the FLUX.1 VAE in bfloat16, both
unchanged), the combo lists and the path of a picked file. A default is downloaded into its ComfyUI folder when
missing; any other file must be there. folder_paths is imported inside the functions."""

MODEL_FOLDER = "diffusion_models"
VAE_FOLDER = "vae"
DEFAULT_MODEL = "kandinsky_imagesr_2.0_int8_convrot.safetensors"
DEFAULT_VAE = "kandinsky_imagesr_2.0_vae.safetensors"
REPO = "https://huggingface.co/beycanai/image-models/resolve/main"
URLS = {
    (MODEL_FOLDER, DEFAULT_MODEL): f"{REPO}/diffusion_models/{DEFAULT_MODEL}",
    (VAE_FOLDER, DEFAULT_VAE): f"{REPO}/vae/{DEFAULT_VAE}",
}


def choices(folder_key, default):
    """The files of ComfyUI's `folder_key` folders, `default` first when it is not there yet."""
    import folder_paths

    names = list(folder_paths.get_filename_list(folder_key))
    if default not in names:
        names.insert(0, default)
    return names


def path(folder_key, name):
    """The path of `name` in ComfyUI's `folder_key` folders; a default is downloaded there when missing."""
    import folder_paths

    from ..common.download import model_file

    url = URLS.get((folder_key, name))
    if url is not None:
        return model_file(folder_key, name, url)
    return folder_paths.get_full_path_or_raise(folder_key, name)
