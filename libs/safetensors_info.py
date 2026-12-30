"""What a weights file holds, from its header only: no tensor is read, no model is built.

A .safetensors file starts with an 8-byte little-endian header length and a JSON header that lists
every tensor's dtype, shape and byte range. Other formats (.ckpt, .pt, .gguf, ...) give their file
size only, and say so.
"""

import json
import math
import os
import struct

# A safetensors file's extensions; the loaders that read only safetensors (Kandinsky ImageSR, VAE Loader) list and accept these.
EXTENSIONS = (".safetensors", ".sft")
# Header lengths above this are not a safetensors header (the format caps it at 100 MB).
_MAX_HEADER = 100 * 1024 * 1024


def is_safetensors(name):
    """Whether the file name `name` is a safetensors file's (EXTENSIONS)."""
    return name.lower().endswith(EXTENSIONS)


def safetensors_only(names):
    """The safetensors files of `names`, in their order: what a loader that reads only safetensors lists."""
    return [name for name in names if is_safetensors(name)]


def check_safetensors(path, what):
    """Raises ValueError naming `what` and the file when `path` is not a safetensors file, before anything opens it."""
    if not is_safetensors(path):
        raise ValueError(f"{what}: {path} is not a safetensors file; only .safetensors files are read.")


def weights_info(path):
    """{"bytes", "params", "dtypes": {dtype: bytes}, "source"}: "header" for a safetensors file,
    "file size" otherwise. Raises OSError when the file cannot be read and ValueError, naming the
    file, on anything else that is not a safetensors header (a cut file, a header that is not a
    JSON object, a tensor entry without dtype, shape and data_offsets)."""
    if not is_safetensors(path):
        return {"bytes": os.path.getsize(path), "params": None, "dtypes": {}, "source": "file size"}
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            raise ValueError(f"{path}: the file is shorter than a safetensors header ({len(head)} bytes)")
        (length,) = struct.unpack("<Q", head)
        if length > _MAX_HEADER:
            raise ValueError(f"{path}: header length {length} is not a safetensors header")
        raw = f.read(length)
    if len(raw) < length:
        raise ValueError(f"{path}: the file is shorter than its header ({len(raw)} of {length} bytes)")
    try:
        header = json.loads(raw)
    except ValueError as e:  # JSONDecodeError and UnicodeDecodeError
        raise ValueError(f"{path}: the header is not JSON ({e})") from e
    if not isinstance(header, dict):
        raise ValueError(f"{path}: the header is not a JSON object")
    total, params, dtypes = 0, 0, {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        try:
            start, end = entry["data_offsets"]
            total += end - start
            params += math.prod(entry["shape"])
            dtypes[entry["dtype"]] = dtypes.get(entry["dtype"], 0) + end - start
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"{path}: tensor {name!r} has no valid dtype, shape and data_offsets ({e!r})") from e
    return {"bytes": total, "params": params, "dtypes": dtypes, "source": "header"}
