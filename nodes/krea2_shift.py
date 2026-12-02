"""BC_Krea2Shift (Krea 2 Shift)

MODEL -> a clone with Krea 2's official sampling shift, chosen per sampler run (models/krea2/shift.py has the
formulas and the wrapper): turbo mu 1.15, raw mu from the run's latent size on the official line, manual the `mu`
input, auto turbo below cfg 2 and raw at or above it. The clone's model_sampling is core's ModelSamplingFlux + CONST
held at mu 0 outside a run; the OUTER_SAMPLE wrapper shifts each run's schedule. Use it in place of
ModelSamplingAuraFlow, whose shift is not mu. A Krea 2 Shift already on the model is replaced.
"""


class Krea2Shift:
    @classmethod
    def INPUT_TYPES(cls):
        from ..models.krea2.shift import MODES, TURBO_MU

        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The Krea 2 model (Raw or Turbo). The input model is not changed; the "
                                    "output is a patched clone. Use it in place of ModelSamplingAuraFlow."}),
                "mode": (list(MODES), {"default": "auto", "tooltip":
                         "auto: turbo for a sampler run with cfg below 2, raw at 2 or above (a guider without a cfg: "
                         "turbo). turbo: mu 1.15 at every size (the distilled checkpoint's). raw: the official "
                         "resolution line, mu 0.5 at 256 tokens to 1.15 at 6400 (1280 x 1280), from each run's "
                         "latent, not clamped. manual: the mu input."}),
                "mu": ("FLOAT", {"default": TURBO_MU, "min": 0.0, "max": 5.0, "step": 0.01, "tooltip":
                       "manual mode only: the shift exponent; the schedule is shifted by e^mu (1.15: 3.16)."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "BCNodes/model"
    SEARCH_ALIASES = ["BCNodes", "krea 2 shift", "krea2", "shift", "model sampling", "mu", "sigma"]
    DESCRIPTION = ("Krea 2's official sampling shift, for the stock KSampler and schedulers, in place of "
                   "ModelSamplingAuraFlow. turbo: mu 1.15 at every size (Turbo's). raw: mu on the official line from "
                   "each sampler run's latent size (0.5 at 256 tokens, 1.15 at 6400). auto: turbo below cfg 2, raw "
                   "at or above it. manual: the mu input. The schedule is shifted by e^mu: core's loader default "
                   "of 1.15 is mu, a flow shift of 3.16, not ModelSamplingAuraFlow's 1.15.")

    def patch(self, model, mode, mu):
        # as the pack's other MODEL nodes: nothing to patch
        if model is None:
            return (model,)
        from comfy.patcher_extension import WrappersMP

        from ..models.krea2.shift import WRAPPER_KEY, Shift, flux_sampling

        patched = model.clone()
        patched.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, WRAPPER_KEY)
        sampling = flux_sampling(model, 0.0)
        patched.add_object_patch("model_sampling", sampling)
        patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, WRAPPER_KEY, Shift(sampling, mode, mu))
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "BC_Krea2Shift": Krea2Shift,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_Krea2Shift": "Krea 2 Shift",
}
