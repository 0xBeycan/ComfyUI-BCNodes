"""BC_SamplerSelect (Sampler Select)

A sampler name and a scheduler name picked from lists and given as COMBO outputs, for the sampler_name and scheduler
inputs of a sampler node, directly or through Select Switch (one Sampler Select per preset). Core's KSamplerSelect gives
a SAMPLER object, which those inputs do not take, and a text output is a STRING, which the canvas refuses to link to them.
"""

from .common import AnyType

# The canvas matches the type by its name; ComfyUI's check compares it with the target's option list by `!=`.
COMBO = AnyType("COMBO")

# The names BCVideoNodes' long video samplers add to core's lists.
VIDEO_SAMPLERS = ("wan_dpmpp",)
VIDEO_SCHEDULERS = ("bc_beta", "wan_animate_1")


class SamplerSelect:
    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers

        return {
            "required": {
                "sampler_name": ([*comfy.samplers.KSampler.SAMPLERS, *VIDEO_SAMPLERS], {"default": "euler", "tooltip":
                                 "The sampler. wan_dpmpp is for BCVideoNodes' long video samplers: KSampler runs euler instead."}),
                "scheduler": ([*comfy.samplers.KSampler.SCHEDULERS, *VIDEO_SCHEDULERS], {"default": "simple", "tooltip":
                              "The scheduler. bc_beta and wan_animate_1 are for BCVideoNodes' long video samplers: KSampler runs "
                              "simple instead."}),
            },
        }

    RETURN_TYPES = (COMBO, COMBO)
    RETURN_NAMES = ("sampler_name", "scheduler")
    FUNCTION = "select"
    CATEGORY = "BCNodes/sampling"
    SEARCH_ALIASES = ['BCNodes', 'sampler select', 'sampler', 'scheduler', 'preset']
    DESCRIPTION = ("A sampler and a scheduler picked from lists, for a sampler node's sampler_name and scheduler inputs. "
                   "Put one per preset in front of a Select Switch.")

    def select(self, sampler_name, scheduler):
        return (sampler_name, scheduler)


NODE_CLASS_MAPPINGS = {
    "BC_SamplerSelect": SamplerSelect,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_SamplerSelect": "Sampler Select",
}
