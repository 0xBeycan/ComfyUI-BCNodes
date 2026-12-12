"""The device's file: a JPEG round trip at the device's quality and chroma subsampling. uint8 (H, W, 3) arrays in and
out; PIL imported inside."""

import io

SUBSAMPLING = {"4:4:4": 0, "4:2:2": 1, "4:2:0": 2}


def jpeg_roundtrip(rgb_u8, quality, subsampling):
    """The decoded uint8 array of a baseline JPEG at `quality` (1-100) and `subsampling`."""
    import numpy as np
    from PIL import Image

    if subsampling not in SUBSAMPLING:
        raise ValueError(f"encode.subsampling {subsampling!r} is not one of {', '.join(SUBSAMPLING)}")
    if not 1 <= int(quality) <= 100:
        raise ValueError(f"encode.quality {quality} is outside 1-100")
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="JPEG", quality=int(quality), subsampling=SUBSAMPLING[subsampling])
    return np.array(Image.open(buf).convert("RGB"))
