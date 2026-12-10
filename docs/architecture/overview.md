# Architecture overview

> The system's shape: its parts, how they connect, its flows and principles.
> No inventory of modules, routes or pages — the code and each part's own doc
> hold those. This page changes only when the shape does.

## Diagram

```
ComfyUI (the host: executor, PromptServer, model management, frontend)
  │  imports the package: the root __init__.py registers the nodes (in menu order),
  │  the link stamp, the HTTP routes and the Process Monitor
  ▼
nodes/       the ComfyUI surface: INPUT_TYPES, ComfyUI types <-> library types, one pipeline call;
  │          the HTTP routes and their events
  ▼
pipelines/   flows that combine models and libs; config and contract types
  ▼
models/      one package per model: architecture, weights, its loader into the model center
  │          over core's ModelPatcher; models/common/: the registry, the download, the LM runtime,
  │          DyPE; models/shared/: the model center and the models both BC packs load
  ▼
libs/        model-independent code

src/         frontend extensions in TypeScript on the frontend's public API, built into web/js/;
             they reach nodes/ through the node definitions, the /bcnodes/* routes and the
             bcnodes.* events
```

## Boundaries & worlds

- Two worlds: the Python package runs inside ComfyUI's process; `web/js/` runs inside ComfyUI's
  frontend. They meet only through the node definitions, the `/bcnodes/*` HTTP routes and the
  `bcnodes.*` events.
- The four layers import one way (`skills/comfyui-pack`, Layers and imports). A node file converts
  ComfyUI's types and makes one pipeline call; three nodes pick a flow and call each branch's
  pipelines themselves: `nodes/preflight.py`, Krea 2 Control (`nodes/krea2_control.py`) and Krea 2
  Sampler (`nodes/krea2_sampler.py`).
- ComfyUI core is the host, not a vendor: `comfy.*`, `comfy_extras.*` and `folder_paths` are
  imported inside the functions that use them, so the package adds nothing to ComfyUI's startup.

## Sync vs async

- A node runs synchronously on ComfyUI's execution thread.
- The HTTP routes run on ComfyUI's aiohttp server: the downloader (its job downloads in a thread
  and reports through the `bcnodes.downloader` event), the LM catalog, Claude Chat (a turn
  streamed as NDJSON), the PreFlight records and the Process Monitor (the `bcnodes.monitor` live
  event).
- The Process Monitor's sampler thread reads counters only; whatever touches ComfyUI's objects or
  CUDA runs on the execution thread between nodes, or with the prompt queue held and empty
  (`pipelines/process_monitor/monitor.py`).

## Flows

### A prompt

At submission, the link stamp writes into each heavy node's inputs which of its heavy outputs some
node links; ComfyUI validates and executes; a heavy node computes only those, and returns any
other as an empty tensor (`nodes/common.py`, [Unused outputs](../guide/unused-outputs.md)).

### A model

Every model the pack keeps between runs is held by the model center (`models/shared/center.py`): one
registry per process, keyed by the model's kind and the file's real path, its entry the only
reference between runs. The model is in core's ModelPatcher (a CLIP's or a VAE's own), which
`load_models_gpu` loads before every use, so ComfyUI's free and its memory pressure can offload it. A
model only this pack loads has a kind of its own (`bcnodes/...`), one file of it held at a time (the
LM nodes' LoRA clone stays with the LM backend, `models/common/lm/core_backend.py`). A model both BC
packs load (SAM 3, the pose detector, the pose models ViTPose-H and Sapiens2) is loaded through
`models/shared/`, so with ComfyUI-BCVideoNodes installed too each file is loaded once and both packs'
nodes run the same object. `models/shared/` is byte for byte the same in both packs and imports
neither; each pack works alone. The full clear calls every entry of `bc_full_clear_hooks`, this pack's
`release_pack_models` among them, which drops them from the center, and the next node call loads the
model again (`pipelines/process_monitor/clear.py`).

## Single sources of truth

- The model families and their members: `models/common/registry.py`; a node's model list is the
  registry's.
- The models the pack keeps between runs: the model center's entries; the loaders that drop them,
  `release_pack_models` (`pipelines/process_monitor/clear.py`).
- A model both BC packs load: its file name, its module and its load, in `models/shared/`.
- The tokens: the token store in `libs/download.py` (the downloader's tokens and the Claude
  node's Anthropic key).
- The LM catalog: `models/common/lm/catalog.py` (the built-in `models.yaml` merged with the
  user's).
- The menu order: the registration order in the root `__init__.py`.
- What a released version does: its code (`git show vX.Y.Z:<file>`).

## Contracts

What a part reads from another part exists before the reader: a dict that crosses a boundary has
its TypedDict (the pose data, `libs/pose/data.py`), a value passed between nodes its dataclass (the
LM spec, `pipelines/lm.py`).

Locked, because code outside this repository reads them; the detail is in the code named:

- The stamp key `bc_linked_heavy`, part of every heavy node's cache key (`nodes/common.py`).
- Shared with ComfyUI-BCVideoNodes, when both are installed: the `bc_link_stamp` marker and
  `stamps_last` (`nodes/common.py`), `bc_full_clear_hooks` (`nodes/process_monitor.py`), and the
  model center's registry, `bc_packs_model_center` in `sys.modules` (`models/shared/center.py`).
  A model file both download: its lock, in `bc_packs_downloads` in `sys.modules`, and the files of an
  unfinished one, `<file>.part` (its bytes from the start) and `<file>.part.pieces-<ETag>` (aria2's)
  (`libs/download.py`).
  ComfyUI-BCVideoNodes documents the same in its own repository.
- The pose data and boxes Pose Detection gives, which ComfyUI-BCVideoNodes' nodes read as their
  own (`pipelines/pose.py`, `libs/pose/data.py`).

## Vendor isolation

Each SDK or optional package is imported in one module (`VENDOR_MODULES` in
`tests/unit/test_layers.py`, which enforces it for the importable ones):

- `anthropic`: `pipelines/claude/messages.py`; its callers catch `APIRequestError`, never the
  SDK's own exceptions.
- `postfx`: `pipelines/postfx.py`; `caption_audit`: `pipelines/caption_audit/audit.py`.
- SageAttention: `libs/sage_attention.py`; its prebuilt wheels: `libs/sage_wheels.py`, run by
  `install.py`.
- `nvvfx` (NVIDIA RTX VSR): `libs/resize.py`; `pynvml`: `libs/memory_sources.py`.
- SesquiLSR (another custom node): `models/sesqui_lsr/loader.py`.
- Hugging Face and every other download: plain HTTP in `libs/download.py`, no SDK; aria2, a program
  run from there when it is installed, transfers the files
  ([ADR](adr/2026-12-10-aria2-when-installed.md)).
