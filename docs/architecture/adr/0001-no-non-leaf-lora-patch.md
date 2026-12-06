# ADR-0001: The pack applies no LoRA patch on a module's own parameter

## Status

Accepted

## Context

Some Wan LoRAs (lightx2v's) carry `.diff_m` keys: a difference for the parameter of a module that
has child layers (Wan's modulation). ComfyUI 0.47.0 takes such a patch and never applies it, with
no warning (#18184; its load skips parameters of modules with child layers, a side effect of a
low-VRAM change, comfy `bc6be6c11`). Lora Loader (Key Fix) renames `.diff_m` to the key core maps,
so the patch reaches core and is dropped there. lightx2v's own inference applies it; its authors
found the effect negligible and left it out of their later LoRAs; on the weights it is about 0.2%,
roughly one bf16 step. An open upstream pull request (#18193) makes core apply such patches.

## Decision

The pack writes no patch of its own for a parameter of a module with child layers. Key Fix keeps
the rename, so a core with #18193 applies the patch once, with nothing of the pack's on top; until
then each merge names the keys it could not apply in one console line (`libs/lora_merge.py`).

Rejected: the pack's own patch for these parameters. It would be applied twice once core is fixed,
and it would duplicate a fix already proposed upstream for an effect the LoRA's authors call
negligible.

## Consequences

- Until core takes #18193, `.diff_m` has no effect in ComfyUI, and the console says so.
- No pack code to remove when core is fixed.
