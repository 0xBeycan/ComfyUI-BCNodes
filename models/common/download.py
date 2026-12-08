"""Weight download with console progress, shared by the model packages. The transport
(resume, hosts, tokens) is libs/download.py."""

import logging
import os

from ...libs.download import download_file


def fetch_with_progress(url, path, label):
    """Download url to path, logging the start line and every 10% under `label`; returns path. It runs inside a node,
    so ComfyUI's Cancel stops it (the .part is kept: the next run resumes)."""
    import comfy.model_management

    state = {"step": -1}

    def on_progress(downloaded, total):
        step = int(10 * downloaded / total) if total else 0
        if step != state["step"]:
            state["step"] = step
            logging.info("[BCNodes] %s %d%% (%.0f/%.0f MB)", label, step * 10, downloaded / 1e6, total / 1e6)

    logging.info("[BCNodes] downloading %s -> %s", url, path)
    download_file(url, path, on_progress, interrupt=comfy.model_management.throw_exception_if_processing_interrupted)
    return path


def model_file(folder_key, filename, url):
    """The file `filename` in ComfyUI's `folder_key` folders (any of them: models/unet's too for diffusion_models);
    when none holds it, downloaded from `url` into the first of them (ComfyUI's default, or the one an
    extra_model_paths entry marks is_default), except where that is core's legacy folder for the key: ComfyUI 0.47.0
    lists models/unet before models/diffusion_models, the key's current name, so a download goes to
    models/<folder_key>. A key ComfyUI does not register is added as models/<folder_key> (background_removal and
    geometry_estimation on builds older than the ones that register them); for a key it has, add_model_folder_path
    is a no-op."""
    import folder_paths

    folder_paths.add_model_folder_path(folder_key, os.path.join(folder_paths.models_dir, folder_key))
    found = folder_paths.get_full_path(folder_key, filename)
    if found is not None:
        return found
    first = folder_paths.get_folder_paths(folder_key)[0]
    parent, name = os.path.split(first)
    if parent == folder_paths.models_dir and name != folder_key and folder_paths.map_legacy(name) == folder_key:
        first = os.path.join(folder_paths.models_dir, folder_key)
    return fetch_with_progress(url, os.path.join(first, filename), filename)
