"""BC_KreaDualResolutionSelector, BC_KreaTwoStageSampler, BC_KreaThreeStageSampler (Krea 2 Dual Resolution Selector,
Krea 2 Two-Stage Sampler, Krea 2 Three-Stage Sampler)

Derived from Auryg/Krea-2-Two-Stage-Sampler, Copyright (c) 2026 Auryg, MIT License (the license text is in
THIRD_PARTY_NOTICES). The input names and defaults are the original's. The flows are pipelines/krea2_stages.py; Krea 2's
shift is Krea 2 Shift's (nodes/krea2_shift.py), which the samplers follow per stage.

The samplers' optional vae and their stage1_image / final_image outputs (after latent) are the pack's own: heavy
outputs, decoded only when linked; an image output linked without a vae stops the node.
"""

from .common import LINK_INPUTS, LastResult, drop_unwanted, heavy_wanted, linked_heavy, wants

MAX_RESOLUTION = 16384  # ComfyUI core's nodes.MAX_RESOLUTION


def _images(cls, name, vae, prompt_graph, unique_id):
    """(the heavy outputs wanted, the decodes the flow gives: pipelines/krea2_stages.Images, None without a vae). An
    image output linked without a vae stops the node."""
    from ..pipelines.krea2_stages import Images

    wanted = heavy_wanted(cls, prompt_graph, unique_id)
    if vae is None:
        linked = sorted(linked_heavy(cls, prompt_graph, unique_id))
        if linked:
            raise ValueError(f"{name}: {' and '.join(linked)} {'is' if len(linked) == 1 else 'are'} linked but vae is "
                             "not: connect the VAE that decodes the latent (Krea 2's), or unlink the image outputs.")
        return wanted, None
    return wanted, Images(vae, wants(wanted, "stage1_image"), wants(wanted, "final_image"))


def _stage_inputs(n, sampler_names, schedulers, steps, cfg):
    which = "first" if n == 1 else "second"
    return {
        f"stage{n}_steps": ("INT", {"default": steps, "min": 2, "max": 10000, "tooltip":
                            f"Steps of stage {n}'s whole schedule; the stage runs its part of it."}),
        f"stage{n}_cfg": ("FLOAT", {"default": cfg, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip":
                          f"CFG of the {which} stage (Krea 2 Shift auto: below 2 Turbo's shift, at 2 or above Raw's)."}),
        f"stage{n}_sampler_name": (sampler_names, {"tooltip": f"Sampler of stage {n}."}),
        f"stage{n}_scheduler": (schedulers, {"tooltip": f"Scheduler of stage {n}."}),
    }


class KreaDualResolutionSelector:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.krea2_stages import ASPECT_RATIOS

        return {
            "required": {
                "aspect_ratio": (list(ASPECT_RATIOS), {"default": "1:1", "tooltip":
                                 "The image's aspect ratio. The Random modes pick one with random_seed: any, the "
                                 "vertical ones, the horizontal ones, or 1:1 to 3:2 and their flips (Constrained)."}),
                "base_megapixels": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 16.0, "step": 0.1, "tooltip":
                                    "The first stage's size, in megapixels (x 1024 x 1024 pixels)."}),
                "final_megapixels": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 16.0, "step": 0.1, "tooltip":
                                     "The final size, in megapixels."}),
                "multiple": ("INT", {"default": 16, "min": 8, "max": 128, "step": 8, "tooltip":
                             "Each side is rounded to a multiple of this."}),
                "random_seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True,
                                "advanced": True, "tooltip": "Picks the ratio of a Random mode; passed on as `seed`."}),
            }
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("base_width", "base_height", "final_width", "final_height", "seed")
    FUNCTION = "execute"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea", "resolution", "aspect ratio", "megapixels"]
    DESCRIPTION = ("Two sizes of one aspect ratio: the first stage's (base_megapixels) and the final one "
                   "(final_megapixels), each side a multiple of `multiple`, for the Krea stage samplers' empty latent "
                   "and final_width / final_height.")

    def execute(self, aspect_ratio, base_megapixels, final_megapixels, multiple, random_seed=0):
        from ..pipelines.krea2_stages import dimensions

        base = dimensions(aspect_ratio, base_megapixels, multiple, random_seed)
        final = dimensions(aspect_ratio, final_megapixels, multiple, random_seed)
        return (*base, *final, random_seed)


class KreaTwoStageSampler:
    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers

        from ..pipelines.krea2_stages import UPSCALE_METHODS

        names, schedulers = comfy.samplers.KSampler.SAMPLERS, comfy.samplers.KSampler.SCHEDULERS
        return {
            "required": {
                "stage1_model": ("MODEL", {"tooltip": "Stage 1's model (e.g. Krea 2 Raw)."}),
                "stage2_model": ("MODEL", {"tooltip": "Stage 2's model (e.g. Krea 2 Turbo)."}),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT", {"tooltip": "Stage 1's latent (an empty latent at the base size)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True,
                                 "tooltip": "The noise seed of every stage."}),
                "handoff_percent": ("FLOAT", {"default": 16.67, "min": 0.0, "max": 100.0, "step": 0.01, "round": 0.01,
                                    "tooltip": "Point in the denoising process where stage 1 hands off to stage 2. 0% "
                                    "uses only stage 2; 100% uses only stage 1."}),
                **_stage_inputs(1, names, schedulers, 52, 4.0),
                **_stage_inputs(2, names, schedulers, 12, 1.0),
                "final_width": ("INT", {"default": 0, "min": 0, "max": MAX_RESOLUTION, "step": 8, "tooltip":
                                "Stage 2's width in pixels; 0 follows the latent's aspect (both 0: no resize). A resize "
                                "makes stage 1 denoise to the end and stage 2 add new noise at the handoff sigma."}),
                "final_height": ("INT", {"default": 0, "min": 0, "max": MAX_RESOLUTION, "step": 8, "tooltip":
                                 "Stage 2's height in pixels; 0 follows the latent's aspect."}),
                "upscale_method": (list(UPSCALE_METHODS), {"default": "bislerp", "advanced": True, "tooltip":
                                   "The latent resize: core's latent upscale methods, or sesquilsr_wan21 (needs the "
                                   "SesquiLSR custom node; Wan 2.1 latents such as Krea 2's)."}),
            },
            "optional": {
                "stage2_positive_optional": ("CONDITIONING", {"tooltip": "Stage 2 positive conditioning. Uses positive "
                                             "when unconnected."}),
                "stage2_negative_optional": ("CONDITIONING", {"tooltip": "Stage 2 negative conditioning. Uses negative "
                                             "when unconnected; zeroed at stage 2 CFG 1."}),
                # added after the node's release, optional so a saved workflow without it loads and runs
                "vae": ("VAE", {"tooltip": "Decodes stage1_image and final_image (Krea 2's VAE). Needed only when an "
                                "image output is linked; an image output nothing links is not decoded."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("LATENT", "IMAGE", "IMAGE")
    RETURN_NAMES = ("latent", "stage1_image", "final_image")
    # nodes/common.py: an image nothing links is not decoded (stage 1's x0 step not run)
    HEAVY_OUTPUTS = ("stage1_image", "final_image")
    FUNCTION = "sample"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea", "two stage", "raw turbo", "hires", "handoff"]
    DESCRIPTION = ("Two models on one schedule: stage 1 (e.g. Krea 2 Raw at cfg 4) samples to handoff_percent, stage 2 "
                   "(e.g. Turbo at cfg 1) continues from the sigma it stopped at, on its own schedule. final_width / "
                   "final_height resize the latent between the stages (stage 2 then adds new noise at that sigma). "
                   "With Krea 2 Shift on a model, each stage's schedule is planned at its own run's shift. With a "
                   "vae: stage1_image (stage 1's denoised estimate at the handoff) and final_image, each decoded only "
                   "when linked.")

    def sample(self, stage1_model, stage2_model, positive, negative, latent_image, seed, handoff_percent, stage1_steps,
               stage1_cfg, stage1_sampler_name, stage1_scheduler, stage2_steps, stage2_cfg, stage2_sampler_name,
               stage2_scheduler, final_width, final_height, upscale_method="bislerp", stage2_positive_optional=None,
               stage2_negative_optional=None, vae=None, prompt_graph=None, unique_id=None):
        from ..pipelines.krea2_stages import Reuse, Stage, two_stage

        wanted, images = _images(type(self), "Krea 2 Two-Stage Sampler", vae, prompt_graph, unique_id)
        return drop_unwanted(type(self), two_stage(
            Stage(stage1_model, stage1_steps, stage1_cfg, stage1_sampler_name, stage1_scheduler),
            Stage(stage2_model, stage2_steps, stage2_cfg, stage2_sampler_name, stage2_scheduler), positive, negative,
            latent_image, seed, handoff_percent, final_width, final_height, upscale_method, stage2_positive_optional,
            stage2_negative_optional, images, reuse=Reuse(*_LAST_TWO)), wanted)


class KreaThreeStageSampler:
    @classmethod
    def INPUT_TYPES(cls):
        inputs = KreaTwoStageSampler.INPUT_TYPES()
        required = {}
        for name, spec in inputs["required"].items():
            required[name] = spec
            if name == "handoff_percent":
                required["stage3_handoff_percent"] = ("FLOAT", {
                    "default": 83.33, "min": 0.0, "max": 100.0, "step": 0.01, "round": 0.01, "tooltip":
                    "Point in the denoising process where stage 2 hands off to stage 3. Stage 3 reuses all stage 1 "
                    "settings. This must be greater than or equal to handoff_percent."})
        inputs["required"] = required
        return inputs

    RETURN_TYPES = ("LATENT", "IMAGE", "IMAGE")
    RETURN_NAMES = ("latent", "stage1_image", "final_image")
    HEAVY_OUTPUTS = ("stage1_image", "final_image")
    FUNCTION = "sample"
    CATEGORY = "BCNodes/krea2"
    SEARCH_ALIASES = ["BCNodes", "krea", "three stage", "raw turbo", "hires", "handoff"]
    DESCRIPTION = ("Stage 1 to handoff_percent, stage 2 (stage2_model, resized by final_width / final_height) to "
                   "stage3_handoff_percent of stage 1's schedule, then stage 1's model and settings finish that "
                   "schedule on stage 2's latent. With Krea 2 Shift on a model, each stage's schedule is planned at "
                   "its own run's shift. With a vae: stage1_image (stage 1's denoised estimate at the first handoff) "
                   "and final_image, each decoded only when linked.")

    def sample(self, stage1_model, stage2_model, positive, negative, latent_image, seed, handoff_percent,
               stage3_handoff_percent, stage1_steps, stage1_cfg, stage1_sampler_name, stage1_scheduler, stage2_steps,
               stage2_cfg, stage2_sampler_name, stage2_scheduler, final_width, final_height, upscale_method="bislerp",
               stage2_positive_optional=None, stage2_negative_optional=None, vae=None, prompt_graph=None,
               unique_id=None):
        from ..pipelines.krea2_stages import Reuse, Stage, three_stage

        wanted, images = _images(type(self), "Krea 2 Three-Stage Sampler", vae, prompt_graph, unique_id)
        return drop_unwanted(type(self), three_stage(
            Stage(stage1_model, stage1_steps, stage1_cfg, stage1_sampler_name, stage1_scheduler),
            Stage(stage2_model, stage2_steps, stage2_cfg, stage2_sampler_name, stage2_scheduler), positive, negative,
            latent_image, seed, handoff_percent, stage3_handoff_percent, final_width, final_height, upscale_method,
            stage2_positive_optional, stage2_negative_optional, images, reuse=Reuse(*_LAST_THREE)), wanted)


# Each sampler's last stage 1 run, its denoised estimate and its image's decode: a later stage's widget, the final
# size, upscale_method or stage 2's conditioning re-runs the node and they are reused (pipelines/krea2_stages.py, Reuse).
_LAST_TWO = (LastResult(), LastResult(), LastResult())
_LAST_THREE = (LastResult(), LastResult(), LastResult())


NODE_CLASS_MAPPINGS = {
    "BC_KreaDualResolutionSelector": KreaDualResolutionSelector,
    "BC_KreaTwoStageSampler": KreaTwoStageSampler,
    "BC_KreaThreeStageSampler": KreaThreeStageSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_KreaDualResolutionSelector": "Krea 2 Dual Resolution Selector",
    "BC_KreaTwoStageSampler": "Krea 2 Two-Stage Sampler",
    "BC_KreaThreeStageSampler": "Krea 2 Three-Stage Sampler",
}
