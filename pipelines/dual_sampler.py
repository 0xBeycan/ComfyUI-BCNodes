"""Dual Sampler's flow: a first pass, the latent upscaled, a second pass with DyPE, as the chain of core nodes it
replaces runs it. Any model: DyPE takes the models of its registered adapters (Z-Image, Qwen-Image); with its mode
at disable the second pass runs model_2 as it is.

- DyPE first: models/common/dype.patch puts it on a clone of model_2 for the second pass (with DyPE Config's
  values), before any sampling, so a model DyPE does not take (or a DyPE Config of another model) stops the run
  before the first pass. auto is enable when scale_by is over dype_auto_scale, disable otherwise. Its start sigma is
  the sigma of the second pass's first model call, read by DyPE in the run: the schedule as the run gets it, after
  a shift the model's wrappers apply per run (Qwen Image Shift's dynamic one, from that pass's latent size), and
  after the start-sigma cut below. Not in denoise mode at denoise 0: no second pass runs.
- First pass: core's KSampler (libs/sampling.ksampler) with model_1 at denoise 1.0.
- Upscale to the first latent's size times scale_by, each side rounded to the nearest multiple of 16 px, at least one
  latent cell (the VAE's px per cell from vae.spacial_compression_encode()). Two ways, mixed by blend_factor (the
  pixel way's weight): the latent way is core's Upscale Latent By (comfy.utils.common_upscale, upscale_method, no
  crop); the pixel way decodes the first latent (core's VAE Decode), resizes the image (libs/resize.resize_image:
  lanczos through PIL on 8 bits as core's, or bicubic) and encodes it (core's VAE Encode). They are mixed as core's
  Latent Blend mixes samples1 (pixel) and samples2 (latent): pixel * blend_factor + latent * (1 - blend_factor). At 0
  the pixel way does not run (the first pass's latent goes only through core's Upscale Latent By); at 1 the latent
  way does not. A 5-D latent (Qwen-Image's, a frame axis before height and width) is upscaled and mixed as it is; its
  pixel way encodes each image of the batch on its own (core's VAE Encode would take the batch for one video's frames).
- Second pass: core's KSampler with model_2 (DyPE's clone), the seed itself or the next one. Where it starts
  (start_mode):
  - denoise: at second.denoise, as core's KSampler.
  - sigma: at start_sigma; auto: at the sigma libs/start_sigma.auto_sigma gives for the upscale's round-trip error
    on the first latent (libs/start_sigma.roundtrip_error_density in the model's own latent space,
    process_latent_in; the round trip is this node's own upscale, the pixel way's decode -> resize -> encode
    included). Flow models only (model_sampling CONST). The pass runs on a schedule of FINE_STEPS steps from the
    scheduler (core's calculate_sigmas on the model's model_sampling), its leading sigmas at full noise left out
    (at or above the midpoint of model_sampling's two highest sigmas, Dual Sampling Shift's rule), so the run
    starts below full noise and a shift wrapper's refine rule (Qwen Image Shift, Dual Sampling Shift) takes it as a
    refine pass. libs/start_sigma.StartAt, added last on the second pass's clone (DyPE's, or one clone of model_2)
    and so the innermost OUTER_SAMPLE wrapper, cuts the schedule those wrappers hand on at the start sigma:
    second.steps steps, or with auto_steps first.steps x the share of the schedule left below the start sigma.
- Images: core's VAE Decode of each pass's latent, only for the outputs wanted. A pixel way's decode of the first
  latent is the first image too, never decoded twice. With no pixel way both decodes run after the second pass.
"""

from dataclasses import dataclass
from typing import Optional

import torch

PIXEL_MULTIPLE = 16  # px: the upscaled latent's sides (8 px VAE cells x Z-Image's and Qwen-Image's 2x2 patches)
SEED_SPAN = 0xFFFFFFFFFFFFFFFF + 1  # KSampler's seed range: the next seed after the last is 0
START_MODES = ("auto", "sigma", "denoise")
FINE_STEPS = 256  # the schedule a start-sigma second pass is cut from
START_KEY = "bcnodes_start_sigma"


@dataclass(frozen=True)
class Pass:
    steps: int
    cfg: float
    sampler_name: str
    scheduler: str
    denoise: float


@dataclass(frozen=True)
class Settings:
    seed: int
    first: Pass
    second: Pass
    upscale_method: str         # core's Upscale Latent By methods
    scale_by: float
    blend_factor: float         # the pixel way's weight, 0 to 1
    pixel_upscale_method: str   # lanczos or bicubic
    second_seed: str            # fixed or increment
    dype: str                   # auto, or one of models/common/dype.MODES (enable, disable)
    dype_auto_scale: float      # auto: DyPE when scale_by is over it
    dype_config: Optional[dict]  # models/common/dype.Config, or None
    start_mode: str = "denoise"  # START_MODES: auto, sigma (start_sigma) or denoise (second.denoise)
    start_sigma: float = 0.4     # sigma: the second pass's start sigma
    strength: float = 1.0        # auto: r = strength x sqrt(the round-trip error)
    auto_min: float = 0.15       # auto: the start sigma's bounds
    auto_max: float = 0.75
    auto_steps: bool = True      # auto and sigma: first.steps x the share of the schedule left (off: second.steps)


def upscaled_size(height, width, scale_by, cell):
    """(height, width) in latent cells: each side times scale_by, rounded to the nearest multiple of PIXEL_MULTIPLE
    px (half to even; of one cell for a VAE whose cell is larger), at least one multiple. `cell`: px per latent
    cell."""
    step = max(1, PIXEL_MULTIPLE // cell)
    return tuple(max(step, round(side * scale_by / step) * step) for side in (height, width))


def decode(vae, latent):
    """core's VAE Decode of a LATENT dict: (B, H, W, C), a video VAE's frames joined into the batch."""
    samples = latent["samples"]
    if samples.is_nested:
        samples = samples.unbind()[0]
    images = vae.decode(samples)
    if len(images.shape) == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


def undecoded(vae, latent):
    """The 0-frame IMAGE a decode of `latent` would fill: its size, channels and dtype, for an output not wanted."""
    ratio = vae.spacial_compression_decode()
    height, width = latent["samples"].shape[-2:]
    return torch.empty((0, height * ratio, width * ratio, vae.output_channels), dtype=vae.vae_output_dtype())


def pixel_way(vae, image, height, width, method, frames):
    """The first image resized to height x width px and encoded: (B, C, h, w), or (B, C, 1, h, w) for a latent with a
    frame axis (`frames`). There each image is encoded on its own, a one-frame clip, into a preallocated latent: core's
    VAE Encode with a video VAE (Qwen-Image's Wan 2.1 VAE) takes an image batch for the frames of one video."""
    from ..libs.resize import resize_image

    resized = resize_image(image, None, width, height, method, "stretch", "0", "center", 0, torch.device("cpu"),
                           want_mask=False)[0]
    if not frames or resized.shape[0] == 1:
        return vae.encode(resized)
    out = None
    for i in range(resized.shape[0]):
        one = vae.encode(resized[i:i + 1])
        if out is None:
            out = one.new_empty((resized.shape[0], *one.shape[1:]))
        out[i:i + 1] = one
    return out


def upscale(vae, samples, height, width, s, image=None):
    """The node's upscale of the latent tensor `samples` to height x width cells, by s.blend_factor: core's Upscale
    Latent By, the pixel way (decode -> resize -> encode; `image`: the decode of samples, when the caller has it), or
    core's Latent Blend of the two."""
    import comfy.utils

    if s.blend_factor > 0:
        if image is None:
            image = decode(vae, {"samples": samples})
        cell = vae.spacial_compression_encode()
        pixel = pixel_way(vae, image, height * cell, width * cell, s.pixel_upscale_method, samples.ndim == 5)
        expected = (*samples.shape[:-2], height, width)
        if tuple(pixel.shape) != expected:
            raise ValueError(f"Dual Sampler: the VAE encodes the upscaled images to a latent of {tuple(pixel.shape)} "
                             f"(batch, channels, ..., height, width), the model's latent is {expected}. Connect the "
                             "model's own VAE.")
        if s.blend_factor == 1:
            return pixel.to(samples)
    latent_way = comfy.utils.common_upscale(samples, width, height, s.upscale_method, "disabled")
    if s.blend_factor == 0:
        return latent_way
    return pixel.to(latent_way) * s.blend_factor + latent_way * (1 - s.blend_factor)


def run(model_1, model_2, positive, negative, latent, vae, s, want_first=True, want_second=True):
    """-> (first image, second image, the second pass's LATENT dict). An image not wanted is a 0-frame tensor."""
    from ..libs.sampling import ksampler
    from ..models.common import dype

    if s.start_mode not in START_MODES:
        raise ValueError(f"Dual Sampler: unknown start_mode {s.start_mode!r}; the modes are {', '.join(START_MODES)}")
    by_sigma = s.start_mode != "denoise"
    if by_sigma:
        from comfy.model_sampling import CONST

        if not isinstance(model_2.get_model_object("model_sampling"), CONST):
            raise ValueError(f"Dual Sampler: start_mode {s.start_mode} starts the second pass at a flow model's sigma "
                             "(Z-Image, Qwen-Image, Flux, SD3, Wan); the second pass's model is no flow model. Set "
                             "start_mode to denoise.")
        if s.start_mode == "auto" and s.auto_min > s.auto_max:
            raise ValueError(f"Dual Sampler: auto_min ({s.auto_min:g}) is above auto_max ({s.auto_max:g}). Set "
                             "auto_min at or below auto_max.")
    second_model = model_2
    if by_sigma or s.second.denoise > 0:
        mode = s.dype
        if mode == "auto":
            mode = "enable" if s.scale_by > s.dype_auto_scale else "disable"
        second_model = dype.patch(model_2, mode, None, s.dype_config)  # start sigma: the second pass's first

    first = ksampler(model_1, s.seed, s.first.steps, s.first.cfg, s.first.sampler_name, s.first.scheduler, positive,
                     negative, latent, 1.0)
    height, width = upscaled_size(*first["samples"].shape[-2:], s.scale_by, vae.spacial_compression_encode())
    first_image = decode(vae, first) if s.blend_factor > 0 else None
    upscaled = first.copy()  # as core's Upscale Latent By: the other fields as they are
    upscaled["samples"] = upscale(vae, first["samples"], height, width, s, first_image)

    seed = s.seed if s.second_seed == "fixed" else (s.seed + 1) % SEED_SPAN
    if not by_sigma:
        second = ksampler(second_model, seed, s.second.steps, s.second.cfg, s.second.sampler_name, s.second.scheduler,
                          positive, negative, upscaled, s.second.denoise)
    else:
        import comfy.samplers
        from comfy.patcher_extension import WrappersMP

        from ..libs.start_sigma import StartAt, auto_sigma, roundtrip_error_density

        if s.start_mode == "sigma":
            start, note = s.start_sigma, f"Dual Sampler sigma: start_sigma {s.start_sigma:g}"
        else:
            samples = first["samples"].unbind()[0] if first["samples"].is_nested else first["samples"]
            inner = model_2.model
            factor = (height / samples.shape[-2], width / samples.shape[-1])
            lam = roundtrip_error_density(inner.process_latent_in(samples), factor, lambda x, h, w:
                                          inner.process_latent_in(upscale(vae, inner.process_latent_out(x), h, w, s)))
            start = auto_sigma(lam, s.strength, s.auto_min, s.auto_max)
            note = (f"Dual Sampler auto: the upscale's round-trip error {lam:.4f} x unit noise at {factor[0]:.3g} x "
                    f"{factor[1]:.3g}, strength {s.strength:g}, auto_min {s.auto_min:g}, auto_max {s.auto_max:g}")
        sampling = model_2.get_model_object("model_sampling")
        full = comfy.samplers.calculate_sigmas(sampling, s.second.scheduler, FINE_STEPS)
        full_noise = (float(sampling.sigmas[-1]) + float(sampling.sigmas[-2])) / 2
        table = full[int((full >= full_noise).sum()):]
        if second_model is model_2:
            second_model = model_2.clone()
        second_model.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, START_KEY, StartAt(
            start, None if s.auto_steps else s.second.steps, s.first.steps, len(full) - 1,
            s.second.sampler_name in comfy.samplers.KSampler.DISCARD_PENULTIMATE_SIGMA_SAMPLERS, note))
        second = ksampler(second_model, seed, s.second.steps, s.second.cfg, s.second.sampler_name, s.second.scheduler,
                          positive, negative, upscaled, sigmas=table)

    if first_image is None:
        first_image = decode(vae, first) if want_first else undecoded(vae, first)
    second_image = decode(vae, second) if want_second else undecoded(vae, second)
    return first_image, second_image, second
