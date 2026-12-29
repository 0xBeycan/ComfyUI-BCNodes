"""The Krea stage samplers (Krea 2 Two-Stage Sampler, Krea 2 Three-Stage Sampler) and Krea 2 Dual Resolution Selector's
sizes. Derived from Auryg/Krea-2-Two-Stage-Sampler, Copyright (c) 2026 Auryg, MIT License (the license text is in
THIRD_PARTY_NOTICES).

Two-stage: stage 1 (stage1_model, its own steps / cfg / sampler / scheduler) samples the first handoff_percent of its
schedule; stage 2 (stage2_model) continues from the step of its own schedule nearest the sigma stage 1 stopped at. 0%
runs stage 2 alone, 100% stage 1 alone (at the latent's size: a resize final_width / final_height ask for is not
applied, with a console warning). When final_width / final_height ask for another size, stage 1 denoises to 0 in
its last step (its last sigma replaced by 0), the latent is resized (upscale_method) and stage 2 adds new noise at the
handoff sigma (fresh_high_res); otherwise stage 2 continues stage 1's leftover noise without adding any
(carry_leftover). Stage 2's negative is zeroed (core's ConditioningZeroOut) at cfg 1. Three-stage: stage 1 to
handoff_percent, stage 2 to stage3_handoff_percent of stage 1's schedule, then stage 1's model and settings finish stage
1's schedule from there on stage 2's latent (no new noise).

Each schedule is the model's own (core's KSampler at denoise 1) and the handoffs are taken on the sigmas the runs use.
A model with Krea 2 Shift (models/krea2/shift.py) gets its shift per run, inside the run: a schedule planned outside
it is the scheduler's plain grid. So each stage's schedule is planned at the mu its own run will take (its cfg and
latent size, run_mu), the handoffs are found on those sigmas as the original finds them, and each run is handed the
grid its wrapper shifts back to its planned sigmas (unshift): stage 2 starts at the sigma stage 1 stopped at, whatever
mu each run takes. A model without the wrapper runs its schedule as it is, as the original does.

The sesquilsr_wan21 method runs SesquiLSR's upscaler when that custom node is installed (models/sesqui_lsr, kept
loaded between runs).

Images (a VAE given, Images): stage 1's image is the decode of stage 1's denoised estimate at its (first) handoff, at
stage 1's size: fresh_high_res, the latent stage 1 denoised to 0, before the resize; carry_leftover, the x0 prediction
at the handoff sigma (stage_x0: one euler run of stage 1's model, cfg and conditioning from that sigma to 0 without new
noise, a model call of its own, made only when the image is wanted); stage 1 alone (100%), its output. A stage 1 that
does not run (0%) gives an empty image. The final image is the decode of the output latent. Each is decoded after the
sampling, only when wanted (a 0-frame IMAGE of its size otherwise), and once when the two are the same latent.

Reuse (Reuse, kept by each sampler node): stage 1's run, its denoised estimate and its image's decode are reused while
what decides them is unchanged: stage 1's model, the conditioning, the latent, the seed, stage 1's cfg, sampler and
scheduler and the sigmas it runs (its steps, handoff_percent, whether a resize makes it denoise to 0), and the VAE for
the decode. A stage 2 or stage 3 setting, the final size (while the resize stays on or off), upscale_method or stage 2's
conditioning samples no stage 1 again.
"""

import logging
import math
import random
from dataclasses import dataclass

import torch

from ..libs.sampling import zero_out

FIXED_ASPECT_RATIOS = {
    "1:1": (1.0, 1.0),
    "4:5": (4.0, 5.0),
    "5:4": (5.0, 4.0),
    "2:3": (2.0, 3.0),
    "3:2": (3.0, 2.0),
    "3:4": (3.0, 4.0),
    "4:3": (4.0, 3.0),
    "9:16": (9.0, 16.0),
    "16:9": (16.0, 9.0),
    "2.35:1": (2.35, 1.0),
    "21:9": (21.0, 9.0),
}
RANDOM_ASPECT_RATIOS = {
    "Random": tuple(FIXED_ASPECT_RATIOS),
    "Random Vertical": tuple(name for name, (w, h) in FIXED_ASPECT_RATIOS.items() if h > w),
    "Random Horizontal": tuple(name for name, (w, h) in FIXED_ASPECT_RATIOS.items() if w > h),
    "Random Constrained": ("1:1", "4:5", "5:4", "2:3", "3:2", "3:4", "4:3"),
}
ASPECT_RATIOS = (*RANDOM_ASPECT_RATIOS, *FIXED_ASPECT_RATIOS)
UPSCALE_METHODS = ("nearest-exact", "bilinear", "area", "bicubic", "bislerp", "sesquilsr_wan21")
TWO_NAME, THREE_NAME = "Krea 2 Two-Stage Sampler", "Krea 2 Three-Stage Sampler"
TWO = f"[BCNodes] {TWO_NAME}:"
THREE = f"[BCNodes] {THREE_NAME}:"


@dataclass
class Images:
    """The decodes a sampler gives: `vae`, and whether stage 1's image and the final image are wanted."""
    vae: object
    stage1: bool
    final: bool


@dataclass
class Reuse:
    """A sampler's nodes/common.LastResult of stage 1's run, of its denoised estimate (stage_x0) and of its image's
    decode; None: that step runs."""
    stage1: object = None
    x0: object = None
    decode: object = None


@dataclass
class Stage:
    """One stage's model and sampler settings."""
    model: object
    steps: int
    cfg: float
    sampler: str
    scheduler: str


def dimensions(aspect_ratio, megapixels, multiple, random_seed=0):
    """(width, height) of `megapixels` x 1024^2 pixels at the aspect ratio, each side rounded to `multiple` (at least
    `multiple`). A Random mode picks its ratio with random.Random(random_seed)."""
    if aspect_ratio in RANDOM_ASPECT_RATIOS:
        names = RANDOM_ASPECT_RATIOS[aspect_ratio]
        aspect_ratio = names[random.Random(random_seed).randrange(len(names))]
    ratio_w, ratio_h = FIXED_ASPECT_RATIOS[aspect_ratio]
    scale = math.sqrt(megapixels * 1024 * 1024 / (ratio_w * ratio_h))

    def side(value):
        return max(multiple, int(round(value)) if multiple <= 1 else int(round(value / multiple) * multiple))

    return side(ratio_w * scale), side(ratio_h * scale)


def _device(model):
    import comfy.model_management

    return getattr(model, "load_device", comfy.model_management.get_torch_device())


def _shift_mu(model, cfg, shape):
    """The mu Krea 2 Shift gives `model`'s run at `cfg` on a latent of `shape`, or None without the wrapper."""
    from ..models.krea2.shift import on_model, run_mu

    shift = on_model(model)
    return None if shift is None else run_mu(shift.mode, shift.manual, cfg, *shape[-2:])[0]


def schedule(stage, shape):
    """The sigmas a full run of `stage` on a latent of `shape` samples at: core's KSampler at denoise 1, shifted as
    the model's Krea 2 Shift will shift that run. On the CPU."""
    import comfy.samplers
    from comfy.model_sampling import time_snr_shift

    sigmas = comfy.samplers.KSampler(stage.model, steps=stage.steps, device=_device(stage.model), sampler=stage.sampler,
                                     scheduler=stage.scheduler, denoise=1.0,
                                     model_options=stage.model.model_options).sigmas.detach().cpu()
    mu = _shift_mu(stage.model, stage.cfg, shape)
    return sigmas if mu is None else time_snr_shift(math.exp(mu), sigmas)


def run(stage, seed, positive, negative, latent, sigmas, disable_noise):
    """One sampler run of `stage` at `sigmas` (the planned ones; the grid its Krea 2 Shift turns back into them)."""
    from ..libs.sampling import ksampler
    from ..models.krea2.shift import unshift

    mu = _shift_mu(stage.model, stage.cfg, latent["samples"].shape)
    if mu is not None:
        sigmas = unshift(mu, sigmas)
    return ksampler(stage.model, seed, max(1, len(sigmas) - 1), stage.cfg, stage.sampler, stage.scheduler, positive,
                    negative, latent, sigmas=sigmas.to(_device(stage.model)), disable_noise=disable_noise)


def stage_x0(stage, seed, positive, negative, latent, sigmas):
    """`stage`'s denoised estimate of `latent`, the output of its run on `sigmas`: the latent itself when the run
    ended at 0 (fresh_high_res); otherwise (carry_leftover) the x0 prediction at the last sigma, one euler run from
    that sigma to 0 adding no noise, with the stage's model, cfg and conditioning. Euler's step to 0 is the model's
    denoised output (x + (x - x0) / sigma x (0 - sigma) = x0), so the run returns it."""
    if float(sigmas[-1]) == 0.0:
        return latent
    to_zero = torch.cat((sigmas[-1:], sigmas.new_zeros(1)))
    euler = Stage(stage.model, 1, stage.cfg, "euler", stage.scheduler)
    return run(euler, seed, positive, negative, latent, to_zero, True)


def _stage1(stage, seed, positive, negative, latent, sigmas, reuse, name):
    """Stage 1's run on `sigmas` (run), kept in `reuse`: decided by its model, the conditioning, the latent, the seed,
    its cfg, sampler and scheduler and the sigmas themselves (its steps, the handoff, whether it denoises to 0)."""
    from ..libs.reuse import step

    return step(reuse.stage1, (stage.model, positive, negative, latent),
                (seed, stage.cfg, stage.sampler, stage.scheduler, tuple(sigmas.tolist())),
                lambda: run(stage, seed, positive, negative, latent, sigmas, False), f"{name}: stage 1 reused (inputs unchanged)")


def _stage1_x0(stage, seed, positive, negative, first, sigmas, reuse, name):
    """stage_x0 of stage 1's output `first`, kept in `reuse` on what _stage1 keys on and `first` itself."""
    from ..libs.reuse import step

    return step(reuse.x0, (stage.model, positive, negative, first),
                (seed, stage.cfg, stage.scheduler, tuple(sigmas.tolist())),
                lambda: stage_x0(stage, seed, positive, negative, first, sigmas),
                f"{name}: stage 1's denoised estimate reused (inputs unchanged)")


def _decode(images, latent, first, out, reuse=None, name=""):
    """(stage 1's image, the final image): core's VAE Decode of `first` (stage 1's denoised latent, None when there is
    none) and of `out`, each when wanted, once when they are the same latent; a 0-frame IMAGE of its size otherwise
    (stage 1's at `latent`'s size). Both None without `images`. Stage 1's own decode is kept in reuse.decode."""
    from ..libs.reuse import step
    from ..libs.sampling import decode, undecoded

    if images is None:
        return None, None
    vae = images.vae
    final = decode(vae, out) if images.final else None
    if images.stage1 and first is not None:
        stage1 = final if first is out and final is not None else step(
            None if reuse is None else reuse.decode, (vae, first), (), lambda: decode(vae, first),
            f"{name}: stage 1's image decode reused (inputs unchanged)")
    else:
        stage1 = undecoded(vae, latent if first is None else first)
    return stage1, undecoded(vae, out) if final is None else final


def _not_run(prefix, x0, why):
    if x0:
        logging.info("%s stage1_image: stage 1 does not run (%s), an empty image", prefix, why)
    return None


def percent_index(steps, sigmas, handoff_percent, name):
    """The step index handoff_percent of `steps` in, clamped to [1, the last non-terminal one]."""
    last = len(sigmas) - 2
    if last < 1:
        raise ValueError(f"{name} must produce at least one non-terminal handoff sigma.")
    return max(1, min(last, round(steps * handoff_percent / 100.0)))


def nearest_index(sigmas, boundary, first, name):
    """The step index from `first` on whose sigma is nearest `boundary`, among those whose previous sigma is above
    it."""
    last = len(sigmas) - 2
    if last < first:
        raise ValueError(f"{name} does not have enough non-terminal sigmas for this handoff.")
    boundary = float(boundary)
    if boundary <= 0.0:
        raise ValueError("The handoff sigma must be greater than zero.")
    if boundary >= float(sigmas[0]):
        raise ValueError(f"The handoff sigma is outside the {name} schedule. Use compatible model sampling settings or "
                         "move the handoff later.")
    candidates = [i for i in range(first, last + 1) if float(sigmas[i - 1]) > boundary]
    if not candidates:
        raise ValueError(f"Could not find a valid {name} handoff step. Use compatible model sampling settings or move "
                         "the handoffs farther apart.")
    return min(candidates, key=lambda i: abs(float(sigmas[i]) - boundary))


def sigma_pair(full_1, full_2, steps_1, handoff_percent):
    """(stage 1's sigmas, stage 2's, stage 1's end index, stage 2's start index, the handoff sigma): stage 1's
    schedule to handoff_percent, stage 2's from its step nearest that sigma, its first sigma that one."""
    end = percent_index(steps_1, full_1, handoff_percent, "stage 1")
    boundary = full_1[end].clone()
    start = nearest_index(full_2, boundary, 1, "stage 2")
    second = full_2[start:].clone()
    second[0] = boundary
    return full_1[:end + 1].clone(), second, end, start, float(boundary)


def sigma_triplet(full_1, full_2, steps_1, handoff_percent, stage3_handoff_percent):
    """Three stages' sigmas: stage 1's schedule to handoff_percent (None at 0%: stage 2 starts at its own start), stage
    2's from its step nearest that sigma to its step nearest stage 1's schedule at stage3_handoff_percent, stage 3
    stage 1's schedule from there. -> (sigmas 1, 2, 3, stage 1's end, stage 2's start and end, stage 3's start,
    the two handoff sigmas)."""
    start_3 = percent_index(steps_1, full_1, stage3_handoff_percent, "stage 1")
    end_sigma_2 = full_1[start_3].clone()
    first = end_1 = end_sigma_1 = None
    if handoff_percent <= 0.0:
        start_2 = 0
    else:
        end_1 = percent_index(steps_1, full_1, handoff_percent, "stage 1")
        end_sigma_1 = full_1[end_1].clone()
        first = full_1[:end_1 + 1].clone()
        start_2 = nearest_index(full_2, end_sigma_1, 1, "stage 2")
        if float(end_sigma_2) >= float(end_sigma_1):
            raise ValueError("stage3_handoff_percent must produce a later denoising sigma than handoff_percent. Move the "
                             "handoffs farther apart or use compatible model sampling settings.")
    end_2 = nearest_index(full_2, end_sigma_2, start_2 + 1, "stage 2")
    second = torch.cat((full_2[start_2:end_2], end_sigma_2.reshape(1)))
    if end_sigma_1 is not None:
        second[0] = end_sigma_1
    third = full_1[start_3:].clone()
    third[0] = end_sigma_2
    return (first, second, third, end_1, start_2, end_2, start_3,
            None if end_sigma_1 is None else float(end_sigma_1), float(end_sigma_2))


def target_size(latent, model, final_width, final_height):
    """(latent width, latent height) for final_width x final_height pixels; a 0 side follows the latent's aspect, and
    each side is at least 64 px."""
    downscale = getattr(model.get_model_object("latent_format"), "spacial_downscale_ratio", 8)
    samples = latent["samples"]
    width, height = samples.shape[-1] * downscale, samples.shape[-2] * downscale
    if final_width == 0:
        final_width = max(64, round(width * final_height / height))
    elif final_height == 0:
        final_height = max(64, round(height * final_width / width))
    return (max(1, round(max(64, int(final_width)) / downscale)),
            max(1, round(max(64, int(final_height)) / downscale)))


def resized_shape(latent, model, final_width, final_height):
    """The latent's shape after the resize final_width / final_height ask for (its own when both are 0)."""
    shape = tuple(latent["samples"].shape)
    if final_width == 0 and final_height == 0:
        return shape
    width, height = target_size(latent, model, final_width, final_height)
    return (*shape[:-2], height, width)


def upscale(latent, model, final_width, final_height, method):
    """(the latent at final_width x final_height, whether it was resized); unchanged when both are 0 or the size is
    already its own."""
    samples = latent["samples"]
    shape = resized_shape(latent, model, final_width, final_height)
    if shape == tuple(samples.shape):
        return latent, False
    height, width = shape[-2:]
    out = latent.copy()
    if method == "sesquilsr_wan21":
        import comfy.latent_formats

        from ..models.sesqui_lsr.inference import upscale as sesqui

        if not isinstance(model.get_model_object("latent_format"), comfy.latent_formats.Wan21):
            raise ValueError("sesquilsr_wan21 requires a Wan 2.1 VAE latent format, such as Krea 2.")
        out["samples"] = sesqui(samples, height, width)
    else:
        import comfy.utils

        out["samples"] = comfy.utils.common_upscale(samples, width, height, method, "disabled")
    return out, True


def _name(prefix):
    return TWO_NAME if prefix == TWO else THREE_NAME


def _negative_2(stage_2, negative):
    return zero_out(negative) if math.isclose(stage_2.cfg, 1.0, rel_tol=0.0, abs_tol=1e-6) else negative


def two_stage(stage_1, stage_2, positive, negative, latent, seed, handoff_percent, final_width, final_height, method,
              positive_2=None, negative_2=None, images=None, reuse=None):
    """Krea 2 Two-Stage Sampler's flow -> (the final LATENT, stage 1's image, the final image); the images None without
    `images`. `reuse`: the node's Reuse, its steps kept and reused while what decides them is unchanged."""
    reuse = reuse or Reuse()
    out, first = _two_stage(stage_1, stage_2, positive, negative, latent, seed, handoff_percent, final_width,
                            final_height, method, positive_2, negative_2, images is not None and images.stage1, TWO, reuse)
    return (out, *_decode(images, latent, first, out, reuse, TWO_NAME))


def _two_stage(stage_1, stage_2, positive, negative, latent, seed, handoff_percent, final_width, final_height, method,
               positive_2, negative_2, x0, prefix, reuse):
    """-> (the final LATENT, stage 1's denoised LATENT when `x0` and stage 1 runs, else None). `prefix` starts its
    console lines: TWO, or THREE when Three-Stage runs it (stage3_handoff_percent 100)."""
    positive_2 = positive if positive_2 is None else positive_2
    negative_2 = _negative_2(stage_2, negative if negative_2 is None else negative_2)
    shape_2 = resized_shape(latent, stage_2.model, final_width, final_height)
    if handoff_percent <= 0.0:
        sigmas = schedule(stage_2, shape_2)
        latent, resized = upscale(latent, stage_2.model, final_width, final_height, method)
        logging.info("%s stage2_only=true, stage2_steps=%d, resized_input=%s", prefix, len(sigmas) - 1,
                     str(resized).lower())
        return run(stage_2, seed, positive_2, negative_2, latent, sigmas, False), _not_run(prefix, x0, "handoff_percent 0")
    if handoff_percent >= 100.0:
        shape = tuple(latent["samples"].shape)
        if shape_2 != shape:  # stage 1 alone never resizes: what final_width / final_height ask for is not applied
            down = getattr(stage_2.model.get_model_object("latent_format"), "spacial_downscale_ratio", 8)
            logging.warning("%s handoff_percent 100 runs stage 1 alone, which does not resize: the output stays %d x %d px, "
                            "final_width / final_height ask for %d x %d px. Lower handoff_percent to resize.", prefix,
                            shape[-1] * down, shape[-2] * down, shape_2[-1] * down, shape_2[-2] * down)
        sigmas = schedule(stage_1, shape)
        logging.info("%s stage1_only=true, stage1_steps=%d", prefix, len(sigmas) - 1)
        out = _stage1(stage_1, seed, positive, negative, latent, sigmas, reuse, _name(prefix))
        return out, out if x0 else None
    sigmas_1, sigmas_2, end, start, boundary = sigma_pair(schedule(stage_1, latent["samples"].shape),
                                                          schedule(stage_2, shape_2), stage_1.steps, handoff_percent)
    fresh = shape_2 != tuple(latent["samples"].shape)
    if fresh:
        sigmas_1[-1] = 0.0
    logging.info("%s stage1_end=%d, stage2_start=%d, boundary_sigma=%.8f, noise_mode=%s", prefix, end, start, boundary,
                 "fresh_high_res" if fresh else "carry_leftover")
    first = _stage1(stage_1, seed, positive, negative, latent, sigmas_1, reuse, _name(prefix))
    denoised = _stage1_x0(stage_1, seed, positive, negative, first, sigmas_1, reuse, _name(prefix)) if x0 else None
    first, resized = upscale(first, stage_2.model, final_width, final_height, method)
    return run(stage_2, seed, positive_2, negative_2, first, sigmas_2, not resized), denoised


def three_stage(stage_1, stage_2, positive, negative, latent, seed, handoff_percent, stage3_handoff_percent,
                final_width, final_height, method, positive_2=None, negative_2=None, images=None, reuse=None):
    """Krea 2 Three-Stage Sampler's flow -> (the final LATENT, stage 1's image at the first handoff, the final image);
    the images None without `images`. Stage 3 is stage 1's model and settings. `reuse`: as two_stage's."""
    reuse = reuse or Reuse()
    if stage3_handoff_percent < handoff_percent:
        raise ValueError("stage3_handoff_percent must be greater than or equal to handoff_percent.")
    x0 = images is not None and images.stage1
    if stage3_handoff_percent >= 100.0:
        out, first = _two_stage(stage_1, stage_2, positive, negative, latent, seed, handoff_percent, final_width,
                                final_height, method, positive_2, negative_2, x0, THREE, reuse)
    else:
        out, first = _three_stage(stage_1, stage_2, positive, negative, latent, seed, handoff_percent,
                                  stage3_handoff_percent, final_width, final_height, method, positive_2, negative_2, x0,
                                  reuse)
    return (out, *_decode(images, latent, first, out, reuse, THREE_NAME))


def _three_stage(stage_1, stage_2, positive, negative, latent, seed, handoff_percent, stage3_handoff_percent,
                 final_width, final_height, method, positive_2, negative_2, x0, reuse):
    """-> (the final LATENT, stage 1's denoised LATENT at the first handoff when `x0` and stage 1 runs, else None)."""
    shape = tuple(latent["samples"].shape)
    if math.isclose(stage3_handoff_percent, handoff_percent, rel_tol=0.0, abs_tol=1e-9):
        shape_3 = resized_shape(latent, stage_1.model, final_width, final_height)
        if stage3_handoff_percent <= 0.0:
            sigmas = schedule(stage_1, shape_3)
            latent, resized = upscale(latent, stage_1.model, final_width, final_height, method)
            logging.info("%s stage3_only=true, stage3_steps=%d, resized_input=%s", THREE, len(sigmas) - 1,
                         str(resized).lower())
            return (run(stage_1, seed, positive, negative, latent, sigmas, False),
                    _not_run(THREE, x0, "both handoffs 0"))
        full = schedule(stage_1, shape)
        start = percent_index(stage_1.steps, full, stage3_handoff_percent, "stage 1")
        sigmas_1, sigmas_3 = full[:start + 1].clone(), full[start:].clone()
        fresh = shape_3 != shape
        if fresh:
            sigmas_1[-1] = 0.0
        logging.info("%s stage2_skipped=true, stage1_end=%d, stage3_start=%d, boundary_sigma=%.8f, noise_mode=%s", THREE,
                     start, start, float(full[start]), "fresh_high_res" if fresh else "carry_leftover")
        first = _stage1(stage_1, seed, positive, negative, latent, sigmas_1, reuse, THREE_NAME)
        denoised = _stage1_x0(stage_1, seed, positive, negative, first, sigmas_1, reuse, THREE_NAME) if x0 else None
        first, resized = upscale(first, stage_1.model, final_width, final_height, method)
        return run(stage_1, seed, positive, negative, first, sigmas_3, not resized), denoised
    shape_2 = resized_shape(latent, stage_2.model, final_width, final_height)
    (sigmas_1, sigmas_2, sigmas_3, end_1, start_2, end_2, start_3, boundary_1,
     boundary_2) = sigma_triplet(schedule(stage_1, shape), schedule(stage_2, shape_2), stage_1.steps, handoff_percent,
                                 stage3_handoff_percent)
    if sigmas_1 is None:
        second_in, resized = upscale(latent, stage_2.model, final_width, final_height, method)
        noise_2, stage_1_log = True, "stage1_skipped=true"
        denoised = _not_run(THREE, x0, "handoff_percent 0")
    else:
        if shape_2 != shape:
            sigmas_1[-1] = 0.0
        first = _stage1(stage_1, seed, positive, negative, latent, sigmas_1, reuse, THREE_NAME)
        denoised = _stage1_x0(stage_1, seed, positive, negative, first, sigmas_1, reuse, THREE_NAME) if x0 else None
        second_in, resized = upscale(first, stage_2.model, final_width, final_height, method)
        noise_2, stage_1_log = resized, f"stage1_end={end_1}, stage1_boundary_sigma={boundary_1:.8f}"
    positive_2 = positive if positive_2 is None else positive_2
    negative_2 = _negative_2(stage_2, negative if negative_2 is None else negative_2)
    logging.info("%s %s, stage2_start=%d, stage2_end=%d, stage3_start=%d, stage2_boundary_sigma=%.8f, noise_mode=%s",
                 THREE, stage_1_log, start_2, end_2, start_3, boundary_2,
                 "fresh_high_res" if noise_2 else "carry_leftover")
    second = run(stage_2, seed, positive_2, negative_2, second_in, sigmas_2, not noise_2)
    return run(stage_1, seed, positive, negative, second, sigmas_3, True), denoised
