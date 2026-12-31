"""Weight download with console progress, shared by the model packages. The transport
(resume, hosts, tokens) is libs/download.py."""

import logging
import os

from ...libs.download import ProgressLog, download_file


def fetch_with_progress(url, path, label):
    """Download url to path, logging the start line, the progress and the end under `label` (libs/download.ProgressLog);
    returns path. It runs inside a node, so ComfyUI's Cancel stops it (the .part is kept: the next run resumes)."""
    import comfy.model_management

    logging.info("[BCNodes] downloading %s -> %s", url, path)
    download_file(url, path, ProgressLog(label), interrupt=comfy.model_management.throw_exception_if_processing_interrupted)
    return path


def file_held(folder_key, names):
    """The file of `names` (one model's: the one downloaded, then its earlier, larger copies) to load from ComfyUI's
    `folder_key` folders: the first one there, so a copy already downloaded is not downloaded again; names[0] when
    none is."""
    import folder_paths

    folder_paths.add_model_folder_path(folder_key, os.path.join(folder_paths.models_dir, folder_key))
    return next((name for name in names if folder_paths.get_full_path(folder_key, name) is not None), names[0])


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
