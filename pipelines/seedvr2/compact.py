"""Compact — the SeedVR2 upscale chain in two nodes, with no clip-sized link between them.

Today's chain (Resize -> VAE Encode -> sampler -> VAE Decode -> PostProcess) leaves four
clip-sized tensors in ComfyUI's output cache until the prompt ends: Resize's padded `image` and
its `reference`, VAE Decode's frames and PostProcess's result. The compact pair leaves one, the
result:

  - Preprocess = Resize (`image` only) + VAE Encode: the padded frames exist inside the node while
    they are encoded and go when it returns. It returns the latent and the plan (SEEDVR2_PLAN, a
    few numbers): what PostProcess needs to rebuild the colour reference and to cut the padding;
  - PostProcess = VAE Decode + PostProcess: the decode stores only the frames, rows and columns
    the output keeps (decode `keep`), and each frame is colour-corrected in place in that buffer.
    Its reference is rebuilt from the original frames by the code Resize builds `reference` with,
    in the same four-frame chunks, so it is the same reference; each chunk is built on a worker
    thread while the frames before it are decoded or colour-corrected.

Both run the four nodes' flows, so the output equals today's chain bit for bit. With a
downscale_factor below 1 the lanczos downscale runs twice per frame (once in each node) instead of
once; the worker thread takes the second pass off the critical path.

Before any of that, Preprocess estimates the RAM the chain will hold for the clip and stops (or, with ram_check off,
warns) when it is above what the process can use (ram_estimate, check_ram).
"""

import logging
from typing import NamedTuple, TypedDict

import torch

from ...models.seedvr2.frames import frames_to_4n1
from ...models.seedvr2.vae import LATENT_CHANNELS, vae_model
from . import FRAMES_PER_CHUNK, require_image_batch
from . import decode as decode_flow, encode as encode_flow, resize as resize_flow
from .postprocess import blended, check_blend, color_transfer, corrected

PREPROCESS = "BC_SeedVR2PreprocessCompact"
POSTPROCESS = "BC_SeedVR2PostProcessCompact"
GIB = 2 ** 30
# ComfyUI, the DiT staged in RAM and the VAE: the measured 1.5x line's value at 0 frames (docs/guide/seedvr2.md, RAM
# check: RTX 5090, ComfyUI 0.48.2, 7B int8, 720p -> 1.5x, the decode's caches compiled on the GPU)
RAM_FIXED_GIB = 13.3
# Clip latents counted at the end, beside the original frames and the output. ComfyUI's cache can hold more (the encoded
# latent, the Split's chunks, their conditioning, the sampled chunks, the merged latent: over five copies), but the
# measured lines hold far less (docs/guide/seedvr2.md, RAM check): 3 is the fewest whole copies that keeps the 1.5x
# estimate at or above its line (23.9 MiB a frame against 23.6); 4 put 2x 3.2 MiB a frame above its line, 3 puts it 2.3.
LATENT_COPIES = 3
RAM_WARN = 0.85  # an estimate above this share of the usable RAM warns
# The decode's causal caches in host RAM, per pixel of the decode tile: measured, 17.3 GiB at 1440x2560 (the 2x
# line's value at 0 frames, 30.6 GiB, less the 1.5x line's 13.3, on the same card; the 2x decode logged "tail a frame
# at a time, caches in host memory"). ComfyUI's own figure, SEEDVR2_CACHE_BYTES_PER_FRAME_PIXEL (6200), counts parked
# frames too and asks 21.3 GiB there, 4 GiB above what the run held.
HOST_CACHE_BYTES_PER_PIXEL = 17.3 * GIB / (1440 * 2560)


class RamEstimate(NamedTuple):
    """Preprocess (Compact)'s RAM estimate, in bytes."""

    total: int
    per_frame: float  # the clip-sized part per original frame
    host_caches: int  # the decode's causal caches in host RAM, 0 when they stay on the device


class SeedVR2Plan(TypedDict):
    """SEEDVR2_PLAN: Preprocess (Compact) -> PostProcess (Compact)."""

    frames: int  # the original frames' count, height and width: PostProcess checks its `image` against them
    height: int
    width: int
    downscale_factor: float  # Resize's step 1
    resolution: int  # step 2, from the original frames' shortest edge and upscale_factor
    max_resolution: int  # step 3's cap
    out_height: int  # the colour reference's size (resized, cropped to even): the most the output keeps
    out_width: int


def ram_estimate(image, vae, upscale_factor, downscale_factor, max_resolution, tile_size, overlap):
    """-> RamEstimate: what the compact chain holds in RAM at its peak for this clip, before anything runs.

    The fixed part (RAM_FIXED_GIB), the decode's causal caches when its plan puts them in host RAM (the decode's own
    tiling and planner, decode.host_cache_pixels, for the output size on this card; tile_size and overlap are this
    node's, standing in for PostProcess (Compact)'s, which share their defaults), and the larger of the two clip-sized
    peaks, from the real tensor sizes: inside Preprocess the original frames, the padded clip (float16) and the latent;
    at the end the original frames, PostProcess's float16 output and LATENT_COPIES clip latents, which ComfyUI's output
    cache keeps until the prompt ends. The sizes come from Resize's own steps run on no frame."""
    image = image[..., :3]
    frames = image.shape[0]
    resolution = resize_flow.target_resolution(image, upscale_factor)
    empty = resize_flow._downscaled(image[:0], downscale_factor)
    padded = resize_flow._encoded(empty, torch.device("cpu"), torch.float32, resolution, max_resolution).shape[1:3]
    output = resize_flow._reference(empty, resolution, max_resolution).shape[1:3]
    t_padded = frames + frames_to_4n1(frames)
    t_latent = (t_padded - 1) // 4 + 1
    latent = t_latent * LATENT_CHANNELS * (padded[0] // 8) * (padded[1] // 8) * 4  # float32
    original = frames * image[0].numel() * image.element_size()
    inside = original + t_padded * padded[0] * padded[1] * 3 * 2 + latent
    end = original + frames * output[0] * output[1] * 3 * 2 + LATENT_COPIES * latent
    caches = int(HOST_CACHE_BYTES_PER_PIXEL * decode_flow.host_cache_pixels(vae, t_latent, padded[0] // 8, padded[1] // 8,
                                                                             tile_size, overlap))
    return RamEstimate(int(RAM_FIXED_GIB * GIB) + caches + max(inside, end), max(inside, end) / frames, caches)


def check_ram(image, vae, upscale_factor, downscale_factor, max_resolution, tile_size, overlap, ram_check):
    """Stops (ram_check on) when the estimate is above the RAM this process can use, warns above RAM_WARN of it."""
    from ...libs import memory_sources

    estimate = ram_estimate(image, vae, upscale_factor, downscale_factor, max_resolution, tile_size, overlap)
    source = memory_sources.ram_source()
    limit = source.limit
    caches = f" + {estimate.host_caches / GIB:.1f} GiB decode caches in RAM" if estimate.host_caches else ""
    text = (f"RAM estimate {estimate.total / GIB:.1f} GiB ({RAM_FIXED_GIB} GiB fixed{caches} + {image.shape[0]} frames x "
            f"{estimate.per_frame / 2 ** 20:.1f} MiB) against {limit / GIB:.1f} GiB usable ({source.describe()})")
    if estimate.total > limit:
        advice = "split the clip into parts or use a machine with more RAM"
        if ram_check:
            raise ValueError(f"{PREPROCESS}: {text}: the run would most likely run out of RAM; {advice}, or turn "
                              "ram_check off to run anyway")
        logging.warning("%s: %s: the run may run out of RAM (ram_check off); %s", PREPROCESS, text, advice)
    elif estimate.total > RAM_WARN * limit:
        logging.warning("%s: %s: above %d%% of it, the run may run out of RAM", PREPROCESS, text, round(RAM_WARN * 100))
    else:
        logging.info("%s: %s", PREPROCESS, text)


def preprocess(image, vae, upscale_factor, downscale_factor, max_resolution, emulate_bf16, tile_size, overlap, ram_check=True):
    """-> (latent, plan): SeedVR2 Resize's `image` encoded by SeedVR2 VAE Encode, and the plan; the RAM checked first."""
    vae_model(vae)  # a VAE that is not SeedVR2's stops here, not after the whole resize
    require_image_batch(image, f"{PREPROCESS}: connect an image batch (B, H, W, C)")
    check_ram(image, vae, upscale_factor, downscale_factor, max_resolution, tile_size, overlap, ram_check)
    pixels, reference = resize_flow.resize(image, upscale_factor, downscale_factor, max_resolution, emulate_bf16, want_reference=False)
    latent = encode_flow.encode(pixels, vae, tile_size, overlap)[0]
    del pixels  # the padded clip: the only clip-sized tensor here, gone before the node returns
    plan = SeedVR2Plan(frames=image.shape[0], height=image.shape[1], width=image.shape[2], downscale_factor=downscale_factor,
                       resolution=resize_flow.target_resolution(image, upscale_factor), max_resolution=max_resolution,
                       out_height=reference.shape[1], out_width=reference.shape[2])  # `reference` has 0 frames: its size only
    return (latent, plan)


def postprocess(samples, vae, image, plan, tile_size, overlap, color_correction_method, blend=0.0):
    """-> (images,): SeedVR2 VAE Decode then SeedVR2 PostProcess, in one float16 buffer; with `blend` above 0 each
    frame is then mixed with its reference frame in place (postprocess.blended), so the reference is built for `none`
    too."""
    import comfy.model_management as mm
    from comfy.utils import ProgressBar

    transfer = color_transfer(color_correction_method, POSTPROCESS)
    check_blend(blend, POSTPROCESS)
    require_image_batch(image, f"{POSTPROCESS}: connect the original frames (B, H, W, C), the batch SeedVR2 Preprocess (Compact) got")
    planned = (plan["frames"], plan["height"], plan["width"])
    if tuple(image.shape[:3]) != planned:
        raise ValueError(f"{POSTPROCESS}: image is {tuple(image.shape[:3])} (frames, height, width), the plan was made from "
                         f"{planned}: connect the frames that went into SeedVR2 Preprocess (Compact)")
    z = samples["samples"]
    if z.ndim == 5 and z.shape[0] != 1:
        raise ValueError(f"{POSTPROCESS}: samples holds {z.shape[0]} videos; connect the latent of one video "
                         "(the sampler's output for SeedVR2 Preprocess (Compact)'s latent)")
    keep = (plan["frames"], plan["out_height"], plan["out_width"])
    if transfer is None and not blend:
        return decode_flow.decode(samples, vae, tile_size, overlap, keep=keep)
    from concurrent.futures import ThreadPoolExecutor

    image = image[..., :3]

    def references(start):
        """Resize's `reference` for frames [start, start + FRAMES_PER_CHUNK): its chunk, its code, float16 (B, H, W, C)."""
        chunk = resize_flow._downscaled(image[start:start + FRAMES_PER_CHUNK], plan["downscale_factor"])
        return resize_flow._reference(chunk, plan["resolution"], plan["max_resolution"])

    # The references are CPU work (lanczos, bicubic): each chunk's is built on a worker thread while the decode (the
    # first chunk's) or the colour transfer of the chunk before runs, so the second lanczos pass costs no wall time.
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(references, 0)
        out = decode_flow.decode(samples, vae, tile_size, overlap, keep=keep)[0]
        device = mm.vae_device()
        progress = ProgressBar(out.shape[0])
        for start in range(0, out.shape[0], FRAMES_PER_CHUNK):
            chunk = pending.result()
            if start + FRAMES_PER_CHUNK < out.shape[0]:
                pending = worker.submit(references, start + FRAMES_PER_CHUNK)
            for i in range(start, min(start + FRAMES_PER_CHUNK, out.shape[0])):
                ref = chunk[i - start].contiguous()  # contiguous, as a frame of Resize's `reference` output is
                frame = out[i] if transfer is None else corrected(out[i], ref, transfer, device)
                if blend:
                    frame = blended(frame, ref, blend, device)
                out[i] = frame.to(device="cpu", dtype=torch.float16)
                progress.update(1)
    return (out,)
