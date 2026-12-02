"""A part of one sampler run given in its steps, resolved at every model call against the run's own schedule
(transformer_options["sample_sigmas"]): Krea 2 Sampler's control and style windows, each a scheduled LoRA's strength
(libs/bypass_lora.py), a wrapper's on / off and the conditioning in use (CondSwitch).

A call belongs to the step whose sigma interval holds its sigma, the intervals split at the midpoints between the
schedule's sigmas: a window covers whole steps, as a KSamplerAdvanced step range does, a second-order sampler's
in-between calls follow their step, and no float has to equal another.
"""

from dataclasses import dataclass


def step_of(sigma, run_sigmas):
    """The index of the step a call at `sigma` belongs to in `run_sigmas` (a run's schedule, its last entry the end); a
    call below the last midpoint (a second-order sampler's in the last step) belongs to the last step."""
    return min(sum(sigma < (a + b) / 2 for a, b in zip(run_sigmas, run_sigmas[1:])), len(run_sigmas) - 2)


def call_sigmas(transformer_options):
    """(sigma, the run's sigmas as a list) of the model call `transformer_options` belongs to."""
    run = transformer_options.get("sample_sigmas")
    if run is None:
        raise RuntimeError("a step window was asked outside a sampler run, where the run's schedule is not known.")
    return float(transformer_options["sigmas"].reshape(-1)[0]), run.tolist()


@dataclass(frozen=True)
class Window:
    """Steps [first, last) of a run of `steps`."""
    first: int
    last: int
    steps: int

    @property
    def whole(self):
        return self.first <= 0 and self.last >= self.steps

    def on(self, sigma, run_sigmas):
        if run_sigmas is None:
            raise RuntimeError("a step window was asked outside a sampler run, where the run's schedule is not known.")
        return self.first <= step_of(sigma, run_sigmas) < self.last

    def strength(self, value):
        """A libs/bypass_lora schedule: `value` inside the window, 0 outside."""
        return lambda sigma, run_sigmas: value if self.on(sigma, run_sigmas) else 0.0


class CondSwitch:
    """The CALC_COND_BATCH wrapper: (executor, model, conds, x_in, timestep, model_options), as core's calc_cond_batch.
    A cond whose `key` entry differs from tag(sigma, the run's sigmas) of this call is left out; a cond without the
    entry stays. A cond list left empty stops (no conditioning for that step)."""

    def __init__(self, key, tag):
        self.key, self.tag = key, tag

    def __call__(self, executor, model, conds, x_in, timestep, model_options):
        run = model_options.get("transformer_options", {}).get("sample_sigmas")
        want = self.tag(float(timestep.reshape(-1)[0]), None if run is None else run.tolist())
        chosen = []
        for group in conds:
            kept = None if group is None else [c for c in group if c.get(self.key, want) == want]
            if group and not kept:
                raise RuntimeError(f"no conditioning for this step: none of its conds is tagged {want!r}.")
            chosen.append(kept)
        return executor(model, chosen, x_in, timestep, model_options)
