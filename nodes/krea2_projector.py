"""BC_Krea2ProjectorScale (Krea 2 Projector Scale)

MODEL -> a clone whose text-fusion projector output (txtfusion.projector, Linear(12 -> 1)) is multiplied by `strength`
in the model calls of steps `start` to `end` of each sampler run (shares of its steps; 0 and 1: every call): more
prompt adherence above 1 (models/krea2/projector.py has the mechanism). At 1.0 the input model comes back as it is. A
model without Krea 2's projector stops with an error, and so does a start not below end.
"""

NODE = "Krea 2 Projector Scale"


class Krea2ProjectorScale:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The Krea 2 model (Raw or Turbo). The input model is not changed; "
                                    "the output is a patched clone."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05, "tooltip":
                             "The projector's output times this: 1.0 leaves the model as it is, higher follows the "
                             "prompt more closely, 0 removes the prompt. Every LoRA on the projector is scaled with "
                             "it, wherever it was loaded. Do not use it with Beinsezii's Projector-Scale LoRA: both do "
                             "the same thing, so the effect is applied twice (LoRA weight w is strength 1 + 100 w)."}),
                "start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                          "The share of each sampler run's steps before the scale starts: steps x start, rounded "
                          "(8 steps: 0.25 is 2). 0: from the first step. Outside start to end the model runs at "
                          "1.0."}),
                "end": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                        "The share of each sampler run's steps after which the scale stops: steps x end, rounded "
                        "(8 steps: 0.25 is 2, 0.5 is 4). 1: to the last step. Must leave at least one step after "
                        "start."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "BCNodes/model"
    SEARCH_ALIASES = ["BCNodes", "krea 2 projector scale", "krea2", "projector", "txtfusion", "prompt adherence"]
    DESCRIPTION = ("Krea 2's text-fusion projector (12 Qwen3-VL layers mixed into one text vector per token) scaled by "
                   "strength in the steps start to end of each sampler run: higher follows the prompt more closely, "
                   "with every LoRA on the projector scaled too. 1.0 changes nothing.")

    def patch(self, model, strength, start, end):
        # as the pack's other MODEL nodes: nothing to patch
        if model is None:
            return (model,)
        from ..models.krea2.projector import check, put_on

        check(model, NODE)
        if start >= end:
            raise ValueError(f"{NODE}: start {start:g} is not below end {end:g}, so no step is scaled: set end above "
                             "start.")
        if strength == 1.0:
            return (model,)
        patched = model.clone()
        put_on(patched, strength, start, end, NODE)
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "BC_Krea2ProjectorScale": Krea2ProjectorScale,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BC_Krea2ProjectorScale": "Krea 2 Projector Scale",
}
