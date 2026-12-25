"""Image file writing for Save Image: the format list (the AVIF and JXL Pillow plugins join it
when installed), the prompt / workflow metadata (PNG text chunks for PNG; EXIF `Make` /
`ImageDescription` for WebP, AVIF, JXL, JPEG and TIFF; Pillow's JPEG 2000, GIF and BMP writers
take neither), the running prompt's performance beside them (bc_performance),
and write_image, which turns the
quality into each format's encoder options. PIL is imported only inside png_info; a plugin
module is imported only when a file of its type is written.
"""

import importlib.util
import json
from pathlib import Path

BASE_EXTENSIONS = [".webp", ".png", ".jpg", ".jpeg", ".j2k", ".jp2", ".gif", ".tiff", ".bmp"]
DEFAULT_QUALITY = 90
# jpeg / webp / avif / jxl / tiff only; PNG is left out because Pillow then
# compresses at level 9 regardless of compress_level.
OPTIMIZE = True
# PNG is lossless at every level: the level trades file size for time. Above 4 zlib buys well under 1% of
# size for many times the time (a 3328x4992 Krea 2 image, RTX 5090 pod: level 4 1.5 s for 21.7 MiB, level 6
# 3.9 s for 21.6 MiB, level 9 6.6 s for 21.4 MiB). Level 4 is also ComfyUI's own Save Image level.
PNG_MAX_COMPRESS_LEVEL = 4
PLUGINS = {".avif": "pillow_avif", ".jxl": "pillow_jxl"}


def output_extensions():
    exts = list(BASE_EXTENSIONS)
    for ext, module in PLUGINS.items():
        if importlib.util.find_spec(module) is not None:
            exts.insert(0, ext)
    return exts


PERFORMANCE_KEY = "bc_performance"  # the running prompt's performance (the Process Monitor's), a JSON string


def png_info(prompt, extra_pnginfo, performance=None):
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    if prompt is not None:
        info.add_text("prompt", json.dumps(prompt))
    if extra_pnginfo is not None:
        for key, value in extra_pnginfo.items():
            info.add_text(key, json.dumps(value))
    if performance is not None:
        info.add_text(PERFORMANCE_KEY, json.dumps(performance))
    return info


def exif_bytes(img, prompt, extra_pnginfo, performance=None):
    """Prompt in `Make` (0x010f), workflow in `ImageDescription` (0x010e):
    two IFD0 tags close together, which is what ComfyUI's pnginfo reader
    parses back on load for WebP. The performance, when given, in the tag
    below them, `DocumentName` (0x010d), as `bc_performance: <JSON>`, the
    form ComfyUI's own savers give every further key."""
    exif = img.getexif()
    exif[0x010F] = "Prompt: " + json.dumps(prompt if prompt is not None else {})
    exif[0x010E] = "Workflow: " + json.dumps((extra_pnginfo or {}).get("workflow", {}))
    if performance is not None:
        exif[0x010D] = f"{PERFORMANCE_KEY}: " + json.dumps(performance)
    return exif.tobytes()


def write_image(path, img, prompt, save_metadata, extra_pnginfo, quality, performance=None):
    """`performance`: the running prompt's performance (a JSON-serialisable dict, or None), written with the prompt
    when save_metadata is on."""
    ext = Path(path).suffix
    if ext in PLUGINS:
        importlib.import_module(PLUGINS[ext])  # registers the Pillow codec
    if quality == 0:  # 0 = the default: PNG level 0 takes a quality of 1-5
        quality = DEFAULT_QUALITY
    kwargs = {}
    if ext in (".avif", ".webp", ".jxl"):
        if save_metadata:
            kwargs["exif"] = exif_bytes(img, prompt, extra_pnginfo, performance)
        if quality == 100 and ext != ".avif":
            kwargs["lossless"] = True
        else:  # the AVIF writers (pillow_avif's, Pillow's own) have no lossless option: 100 is quality 100
            kwargs["quality"] = quality
            if ext == ".avif" and quality == 100:
                kwargs["subsampling"] = "4:4:4"  # full-resolution chroma, the closest to lossless either writer has
        kwargs["optimize"] = OPTIMIZE
    elif ext in (".j2k", ".jp2", ".jpc", ".jpf", ".jpx", ".j2c"):
        # Pillow's JPEG 2000 writer reads neither `exif` nor `quality`: below 100 the irreversible (lossy)
        # wavelet at Pillow's default rate (one full-quality layer), the same file for every value; 100 the
        # reversible wavelet, lossless
        if save_metadata:
            kwargs["exif"] = exif_bytes(img, prompt, extra_pnginfo, performance)
        if quality < 100:
            kwargs["irreversible"] = True
        else:
            kwargs["quality"] = quality
    elif ext in (".jpg", ".jpeg"):
        if save_metadata:
            kwargs["exif"] = exif_bytes(img, prompt, extra_pnginfo, performance)
        kwargs["subsampling"] = 0
        kwargs["quality"] = quality
        kwargs["optimize"] = OPTIMIZE
    elif ext == ".tiff":
        if save_metadata:
            kwargs["exif"] = exif_bytes(img, prompt, extra_pnginfo, performance)
        kwargs["optimize"] = OPTIMIZE
    elif ext in (".png", ".gif"):
        if save_metadata:
            kwargs["pnginfo"] = png_info(prompt, extra_pnginfo, performance)
        # quality in steps of 20: 1-19 -> compress_level 0, 20-39 -> 1, 40-59 -> 2, 60-79 -> 3, 80-100 -> 4
        kwargs["compress_level"] = min(quality // 20, PNG_MAX_COMPRESS_LEVEL)
    img.save(path, **kwargs)
