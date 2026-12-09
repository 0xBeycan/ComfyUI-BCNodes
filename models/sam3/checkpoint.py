"""The SAM 3 checkpoint: the default file (models/shared/sam3.py, the one both packs download), the combo list,
and the path of a chosen file (the default is downloaded into models/checkpoints when missing). folder_paths is
imported inside the functions."""

from ..shared.sam3 import DEFAULT as DEFAULT_SAM3
from ..shared.sam3 import FOLDER, URL


def choices():
    import folder_paths

    names = list(folder_paths.get_filename_list(FOLDER))
    if DEFAULT_SAM3 not in names:
        names.insert(0, DEFAULT_SAM3)
    return names


def path(name):
    import folder_paths

    from ..common.download import model_file

    if name == DEFAULT_SAM3:
        return model_file(FOLDER, name, URL)
    found = folder_paths.get_full_path(FOLDER, name)
    if found is None:
        raise FileNotFoundError(f"SAM 3 checkpoint {name} is not in models/checkpoints")
    return found
