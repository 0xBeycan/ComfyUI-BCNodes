"""Krea 2 Projector Scale: the output of Krea 2's text-fusion projector times a strength, in every model call.

Krea 2 (krea-ai/krea-2 mmdit.py; core's comfy/ldm/krea2/model.py is the same) mixes the 12 Qwen3-VL hidden-state layers
of each text token through txtfusion.projector, a Linear(12 -> 1) without bias, then runs two refiner blocks (pre-norm,
residual) and txtmlp, which starts with an RMSNorm. The projector's output times s equals its weight times s with every
LoRA delta on it, (W + deltas) . x x s, however and wherever the LoRAs were loaded (merged before or after this node,
or in bypass mode: core's bypass replaces the module's forward, and a forward hook runs after it), and no weight is
rounded to its storage dtype (a float8 projector included).

The refiners' inputs are normalised and txtmlp's RMSNorm sets the magnitude again, so s does not make the text louder:
the refiners' corrections keep their size while the projected mix grows by s, so their share of each text token shrinks
as s grows, and the effect levels off. At 0 every text token is the same and the prompt is gone.

Scale, a DIFFUSION_MODEL wrapper, hangs a forward hook on the projector for one model call and takes it off after it,
also when the call fails: the module is shared by every clone of the model, so nothing stays on it. With a start and
end that are not the whole run (shares of each sampler run's steps, steps x share rounded, as Krea 2 Sampler's style
window), only the calls in those steps (libs/step_window, against the run's own schedule) are scaled; the others run
at 1.0.
"""

WRAPPER_KEY = "bcnodes_krea2_projector_scale"
PROJECTOR = "diffusion_model.txtfusion.projector"


def check(patcher, node):
    """Stops with an error prefixed with the `node` name when `patcher`'s model has no Krea 2 text-fusion projector."""
    import comfy.utils

    try:
        comfy.utils.get_attr(patcher.model, PROJECTOR)
    except AttributeError:
        raise ValueError(f"{node}: this model has no txtfusion.projector, so it is not Krea 2. Link a Krea 2 Raw or "
                         "Turbo model.") from None


def put_on(patcher, strength, start, end, node):
    """The Scale wrapper at `strength` in the steps `start` to `end` (shares of each run's steps; `node`: the name its
    errors start with) on `patcher`, a clone the node made, in place. A Scale already on the model stays: two of them
    multiply."""
    from comfy.patcher_extension import WrappersMP

    patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, Scale(strength, start, end, node))


class Scale:
    """The DIFFUSION_MODEL wrapper: (executor, x, timesteps, context, attention_mask, ref_latents, transformer_options,
    **kwargs), as SingleStreamDiT.forward. The projector's output times `strength` for a call in steps [steps x start,
    steps x end) of its run, rounded; 0 and 1 (the whole run) need no schedule."""

    def __init__(self, strength, start, end, node):
        self.strength, self.start, self.end, self.node = strength, start, end, node

    def __call__(self, executor, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={},
                 **kwargs):
        if (self.start > 0 or self.end < 1) and not self.on(transformer_options):
            return executor(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)
        handle = executor.class_obj.txtfusion.projector.register_forward_hook(self.hook)
        try:
            return executor(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)
        finally:
            handle.remove()

    def on(self, transformer_options):
        """Whether this call is in the window's steps; a window that rounds to no step stops."""
        from ...libs.step_window import Window, call_sigmas

        sigma, run = call_sigmas(transformer_options)
        steps = len(run) - 1
        window = Window(round(steps * self.start), round(steps * self.end), steps)
        if window.last <= window.first:
            raise ValueError(f"{self.node}: start {self.start:g} and end {self.end:g} leave no step of {steps} "
                             f"(steps x share, rounded: {window.first} to {window.last}): set end further above "
                             "start.")
        return window.on(sigma, run)

    def hook(self, module, args, output):
        return output * self.strength
