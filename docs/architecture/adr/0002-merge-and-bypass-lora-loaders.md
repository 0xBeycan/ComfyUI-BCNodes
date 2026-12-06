# ADR-0002: Plain LoRA loaders merge, quantized and scheduled ones run beside the weights

## Status

Accepted

## Context

A LoRA can be merged into the model's weights once (core's way: no cost per step, fast for a long
run with the same model and LoRA) or applied beside the weights at every model call (bypass: a
small cost per step, the weights untouched, so a quantized model such as int8 ConvRot keeps its
weights and a LoRA's strength can follow the run's sigma). Core's merge under dynamic VRAM and low
VRAM rounds a weight's patches one by one (#17690).

## Decision

- The plain loaders merge: Lora Loader (Key Fix), each Power Lora Loader row, and the Krea 2
  Sampler / Control LoRAs, every merge path with #17690's fix (`libs/lora_merge.py`).
- The Quantized loaders and the Scheduled loaders run in bypass (`libs/bypass_lora.py`); a patch
  that is not an adapter is applied beside the weights where it can be and merged otherwise; a
  DoRA file is an error there.
- Both kinds stay; which one a workflow uses is the maintainer's choice, by A/B. The LM LoRAs stay
  on core's merge (`pipelines/lm.py`).

Rejected: one mode for every loader (deprecating the merge loaders, or merging only). Merging is
the faster choice for a long run; bypass is the only one that keeps quantized weights intact and
lets a strength follow the schedule.

## Consequences

- Two code paths, each tested against core's own load.
- When core fixes #17690, the pack's merge does not stack on top of it (`libs/lora_merge.py`).
