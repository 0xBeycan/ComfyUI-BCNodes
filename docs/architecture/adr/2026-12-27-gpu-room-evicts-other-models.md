# A load's VRAM room frees ComfyUI's other models, its own kept

## Status

Proposed

## Context

A model that needs VRAM for its activations asks core's `load_models_gpu(models, memory_required=X)` for it. When
every model it loads is dynamic (ComfyUI's dynamic VRAM, the default on Linux CUDA), core frees with
`free_memory(for_dynamic=True)`, which never unloads another idle dynamic model (`comfy/model_management.py`): a
generation model stays resident and the load gets no room. The Wan 2.1 2x latent upscaler and SesquiLSR's upscaler
relied on that room. The SeedVR2 VAE already worked around it by unloading every model, its own VAE included,
which then loaded again.

## Decision

`models/common/memory.py` (the same code as ComfyUI-BCVideoNodes' `models/common/memory.py`) makes the room:
`load_with_room` loads as core does with the same `memory_required`, then `make_room` frees the other models with
core's `free_memory` as it runs for non-dynamic models (`for_dynamic` False), the loaded models kept, when model
management's free figure is below core's own target for X plus the weights not on the device yet; off CUDA it does
nothing. The SeedVR2 VAE keeps its own decision (the driver's free figure against its working set, before the load)
and, when short, calls `free_others` to free every other model on its device, the VAE kept.

Rejected:

- Reading the free figure from the patcher (`ModelPatcher.get_free_memory`, which counts the VRAM idle dynamic models
  hold as free and leaves dynamic VRAM to evict it on use), as core's comment on `get_free_memory` recommends for
  model code: nothing in this pack has measured that the eviction on use leaves room for these activations.
- Dropping `memory_required` from the load: in legacy mode it is what makes core free the room.
- The SeedVR2 VAE on `make_room` (free to the working set only): its tile plans (`vram_budget`) count on the whole
  card, and its free figure is the driver's because `get_free_memory` read the pool's live weights as free under
  cudaMallocAsync (`models/seedvr2/vae.py`, `_free_vram`); freeing every other model keeps the room it measured.
- `models/common/memory.py` in `models/shared/`: that folder holds the models both packs load, and moving the
  helper there is a change to both packs in one job.

## Consequences

- Under dynamic VRAM a load now unloads idle models it used to leave resident: they load again when next used.
- In legacy mode core has already freed the room, so `make_room` finds it and frees nothing.
- The SeedVR2 VAE no longer unloads and reloads itself when short.
- Whether the free figure is right under dynamic VRAM, and whether `get_free_memory` still overcounts under
  cudaMallocAsync (it would then make `make_room` free too little), is shown only by a GPU run.
