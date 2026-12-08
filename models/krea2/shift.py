"""Krea 2's sampling shift, from the official code (krea-ai/krea-2, sampling.py `timesteps`): a uniform 1 -> 0 grid
t shifted by mu, e^mu / (e^mu + 1/t - 1), which is time_snr_shift(e^mu, t). The distilled checkpoint (Turbo) was
trained at a fixed mu of 1.15; Raw puts mu on the line through (256 tokens, 0.5) and (6400 tokens, 1.15), not clamped,
the tokens the image's in 16 px patches ((minres 256 / 16)^2 and (maxres 1280 / 16)^2), the latent's in 2x2 patches.

Core loads Krea 2 with ModelSamplingFlux at shift 1.15, and ModelSamplingFlux's shift is mu (flux_time_shift), so the
loader's model is Turbo's schedule at every size: a flow shift of e^1.15 = 3.16, where ModelSamplingAuraFlow's 1.15
is a far weaker one. Core's ModelSamplingFlux node puts its line's second point at 4096 tokens, not Krea 2's 6400.

Shift is the OUTER_SAMPLE wrapper Krea 2 Shift puts on its clone: the clone's model_sampling (ModelSamplingFlux +
CONST, core's class for Krea 2) is held at mu 0 outside a run, so a scheduler gives its plain grid t, and each run
gets time_snr_shift(e^mu, t) with its own mu, model_sampling at that mu for the run (percent_to_sigma: ControlNet and
conditioning ranges) and back at 0 after it, also when the run fails. A sampler that plans its runs' sigmas ahead (the
Krea stage samplers) finds the wrapper (on_model), takes each run's mu as it will (run_mu) and hands the run the grid
that shifts to its plan (unshift).
"""

import math

WRAPPER_KEY = "bcnodes_krea2_shift"
PREFIX = "[BCNodes] Krea 2 Shift:"
MODES = ("auto", "turbo", "raw", "manual")
TURBO_MU = 1.15
RAW_LINE = (256, 6400, 0.5, 1.15)  # tokens, tokens, mu, mu: the official timesteps' (x1, x2, y1, y2)
AUTO_CFG = 2.0  # auto: a guider's cfg below it is Turbo's (cfg 1), at or above it Raw's (cfg 3.5 to 4.5)


def raw_mu(height: int, width: int) -> float:
    """Raw's mu for a latent `height` x `width`: the official line at its tokens."""
    from ...libs.flow_shift import image_seq_len, mu

    return mu(image_seq_len(height, width), *RAW_LINE)


def run_mu(mode: str, manual: float, cfg, height: int, width: int):
    """(mu, the side it was taken from: turbo, raw or manual) for one run. auto: turbo below AUTO_CFG and for a
    guider without a cfg (None), raw at or above it."""
    side = ("turbo" if cfg is None or cfg < AUTO_CFG else "raw") if mode == "auto" else mode
    if side == "turbo":
        return TURBO_MU, side
    if side == "raw":
        return raw_mu(height, width), side
    return manual, side


def on_model(model):
    """The Krea 2 Shift wrapper on `model` (a ModelPatcher), or None."""
    from comfy.patcher_extension import WrappersMP

    found = model.get_wrappers(WrappersMP.OUTER_SAMPLE, WRAPPER_KEY)
    return found[-1] if found else None


def unshift(mu: float, sigmas):
    """The grid t whose shift by mu is `sigmas`: the inverse of time_snr_shift(e^mu, t), t = s / (S - (S - 1) s) with
    S = e^mu, so a schedule handed to a run through Shift runs at `sigmas`."""
    scale = math.exp(mu)
    return sigmas / (scale - (scale - 1) * sigmas)


def flux_sampling(model, mu: float):
    """A new model_sampling of core's ModelSamplingFlux + CONST (Krea 2's own classes) on the model's config, at `mu`;
    the noise_scale of the model's model_sampling kept when it has one."""
    from comfy.model_sampling import CONST, ModelSamplingFlux

    class ModelSamplingAdvanced(ModelSamplingFlux, CONST):
        pass

    original = model.get_model_object("model_sampling")
    sampling = ModelSamplingAdvanced(model.model.model_config)
    sampling.set_parameters(shift=mu)
    if hasattr(original, "noise_scale"):
        sampling.noise_scale = original.noise_scale
    return sampling


def put_on(patcher, mode: str, manual: float):
    """Krea 2 Shift on `patcher`, a clone the node made, in place: a Krea 2 Shift already on it removed, model_sampling
    a flux_sampling at mu 0, the Shift wrapper in `mode` (`manual`: manual mode's mu)."""
    from comfy.patcher_extension import WrappersMP

    patcher.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, WRAPPER_KEY)
    sampling = flux_sampling(patcher, 0.0)
    patcher.add_object_patch("model_sampling", sampling)
    patcher.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, WRAPPER_KEY, Shift(sampling, mode, manual))


class Shift:
    """The OUTER_SAMPLE wrapper: (executor, noise, latent_image, sampler, sigmas, denoise_mask, callback,
    disable_pbar, seed, latent_shapes=...), as CFGGuider.outer_sample. `sampling`: the clone's model_sampling;
    `mode` one of MODES; `manual` the mu of manual mode."""

    def __init__(self, sampling, mode, manual):
        self.sampling = sampling
        self.mode = mode
        self.manual = manual

    def __call__(self, executor, *args, **kwargs):
        from comfy.model_sampling import time_snr_shift

        from ...libs.flow_shift import check_model_sampling, image_seq_len, run_at_shift
        from ...libs.run_log import info_once_per_prompt

        check_model_sampling(executor, self.sampling, PREFIX)
        cfg = getattr(executor.class_obj, "cfg", None)
        height, width = kwargs["latent_shapes"][0][-2:]
        mu, side = run_mu(self.mode, self.manual, cfg, height, width)
        if self.mode == "auto" and cfg is None:
            how = f"auto -> turbo (the guider {type(executor.class_obj).__name__} has no cfg)"
        elif self.mode == "auto":
            how = f"auto -> {side} (cfg {cfg:g})"
        else:
            how = side
        info_once_per_prompt(f"{PREFIX} {how}, latent {width}x{height}, tokens {image_seq_len(height, width)}, "
                             f"mu {mu:.4f}, e^mu {math.exp(mu):.4f}")
        args = list(args)
        args[3] = time_snr_shift(math.exp(mu), args[3])
        return run_at_shift(self.sampling, mu, 0.0, None, executor, args, kwargs)
