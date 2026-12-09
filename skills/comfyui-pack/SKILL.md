---
name: comfyui-pack
description: This pack's own rules for its code and tests, on top of clean-code and write-tests - the node surface saved workflows rely on, the layers and imports, ComfyUI's own way, models, precision, speed and memory, tests on the real ComfyUI; the web extensions and a bug found in ComfyUI in its references. Use whenever writing or changing the pack's Python, TypeScript or tests, or a node's interface.
---

# ComfyUI pack

These rules refine `clean-code` and `write-tests` for this pack, never relax
them. Security rules (every request, setting and node input is untrusted):
`docs/process/security.md`. How to add a node or a model, and how the suite is
laid out: `docs/process/conventions.md`.

## The node surface

- Saved workflows must load and run unchanged. A node's surface is locked once the maintainer
  declares it done (a release, or "the node is finished"); until then it changes freely. For a
  node declared done never change: the node key, display name, category, `INPUT_TYPES` names,
  types, order, defaults and ranges, the existing outputs' `RETURN_TYPES` / `RETURN_NAMES` (a new
  output goes after the last one, which keeps every saved link's slot), `OUTPUT_NODE`, the
  `web/js` paths, the `/bcnodes/downloader/*` routes and the `bcnodes.downloader` event, the
  location of `nodes/social_specs.json` and of `luts/`. `tests/test_import_time.py` pins the
  registered keys.
- Also locked, because code outside the repo reads them: the contracts listed in
  `docs/architecture/overview.md` §Contracts.
- Keys start with `BC_` and every category sits under `BCNodes/`, so the pack installs next to
  other packs without a clash.
- Each pack works alone. Installed together, this pack and ComfyUI-BCVideoNodes share
  `bc_full_clear_hooks` (the full clear calls every pack's model release) and the link stamp
  (`bc_link_stamp`, `stamps_last`); both packs document them, and a change here that touches
  either names, in its report to the maintainer, the change ComfyUI-BCVideoNodes needs.
- A new node or a change to a node's interface starts on its topic page: its section (what it
  does, inputs, widgets, defaults, outputs) is written first, the maintainer approves it, then the
  tests, then the code.
- The job stays, the inside is free: the same inputs (the interface, saved workflows) give the
  same result, and a simpler, faster, less bug-prone design that does the same job rebuilds the
  code. No node and no decision is untouchable; one is revisited when there is a reason, and
  changing what a node does is the maintainer's call.
- A question these rules answer is not asked: it is fixed. What goes to the maintainer (`AGENTS.md` §3,
  Decisions) is few, each with a recommendation.

## Layers and imports

- Four layers, imports one way: `nodes -> pipelines -> models -> libs`. The root `__init__.py`
  imports only `nodes`; `nodes/common.py` imports nothing from the pack; a pipeline never imports
  another pipeline; a model package imports only itself, `models/common/` and `libs/`, and only
  `models/__init__.py` imports the model packages (the registration hub); `libs/` imports only
  `libs/`. The edges are `_allowed` in `tests/unit/test_layers.py`, which enforces them; its
  `TRANSITIONAL` list stays empty (a violation is fixed, never allowlisted).
- Every import inside the pack is relative. An absolute import of `nodes`, `pipelines`, `models`,
  `libs`, `birefnet` or `tests` is an error: under ComfyUI those names reach ComfyUI's own modules
  or nothing. The one exception is ComfyUI's `PreviewImage`, imported lazily by
  `nodes/image_comparer.py`.
- Module level imports only the standard library, `torch`, `numpy` and relative pack modules;
  everything else is imported inside the function that uses it. The one exception is the
  downloader's `server` / `aiohttp`, inside a guarded `try`. A node module imports only
  `nodes/common.py` at module level; its pipeline, model and lib modules inside the methods that
  use them. Only the Process Monitor's modules load at import (`EAGER` in
  `tests/test_import_time.py`, which checks all of this; nothing else is added there).
- A lazy import that looks unused can be an order lock (`nodes/save_image.py`'s PIL): keep it
  where it is.

## Code

- Before writing new code, search the pack for code that already does the same work (grep for the
  operation, not only the name) and call it. If the same code would end up in two places, move it
  into one function and call that from both. Never write a second copy.
- A new function only when identical code already lives in 2+ places, or future nodes of this pack
  are likely (~70-80%) to reuse it; otherwise the code stays inline. "Identical code" is code with
  work of its own, written the same at sites that are not alternative arms of one branch (bare
  calls of an existing function, equal literals and conditions whose action is the caller's
  `return` / `continue` do not count). One-caller helpers live next to their caller; SeedVR2-only
  code stays in the SeedVR2 packages.
- Two near-copies are merged only after they are proven identical; a difference is a question for
  the maintainer. Converters (float <-> uint8, PIL <-> tensor) that differ in any detail are never
  unified without the maintainer's word.
- Small functions with one job; explicit data contracts (a dataclass inside, a TypedDict for a
  dict that goes over the wire or into tests).
- Nothing silent: no silent fallback, skipped input or file, precision drop or swallowed error.
  An input the node processes is needed: without it, an output that is used stops with an error
  naming the input, and an output that is not used does nothing. An input is optional only when
  the node does its job without it (a mask that only narrows where an effect goes) or when it is
  one of a growing set of slots (a switch's inputs).
  Errors say what to do.
- ComfyUI's own way first: a linked widget's value is found by following the link, as ComfyUI
  resolves it; a batch whose every frame needs its own result goes through ComfyUI's list
  mechanism (`OUTPUT_IS_LIST`); a node writes only into ComfyUI's output folder; a node's widgets
  work together (sizes, rounding, divisibility).
- The web extensions and the UI tests (`src/`, `web/js/`, `tests/ui/`): `references/frontend.md`
  (the frontend's public API, both renderers, no warning from the pack's frames, the types).
- Tests run the real thing: web code against ComfyUI's real frontend in a real browser, Python
  against ComfyUI's real modules. A stand-in only for what cannot run on the CPU in the image
  (a GPU, a large model). An expected value comes from the real system, the accepted behaviour or
  an official source, never from the code under test.
- A MODEL the pack samples with is one clone below a model ComfyUI keeps alive (the node's input,
  a cached output): clone once and patch that clone in place, never a clone of a clone the pack
  made itself (why: `pipelines/detailer/core.py`). Test it with core's own ModelPatcher and
  LoadedModel.
- A model the pack keeps between runs sits in a ModelPatcher that `load_models_gpu` loads before
  every use, never a module moved to the GPU by hand, and its loader's `unload()` is called by the
  full clear (`release_pack_models`, `pipelines/process_monitor/clear.py`).

## Output, speed and memory

- Speed and RAM are equal priorities: no RAM saving that makes generation slower.
- An optimization may change the output; the measure is the accepted previous output (the
  maintainer looks, measurements compare), and the new output does not drift from it.
  Bit-identical where the change allows it. A departure from the original behaviour is a widget
  setting, never hidden. Mathematical errors are fixed everywhere, copied code included; working
  code is not touched just to touch it.
- No source is the reference by its name: the model team's official code, ComfyUI core and
  community nodes can each be wrong or right; a bug is found by analysis. A port does the same job
  in our style (preallocated outputs, no list -> stack/cat, no clones of read-only inputs, no
  leaks), takes the logic only (no import of, dependency on or reference to the original) and
  never reproduces its bugs.
- A bug found in ComfyUI or its frontend: the pack fixes it for itself, and the user is told in one
  message and asked whether to report it upstream; nothing is done on GitHub unless the user asks
  (`references/upstream.md`).
- Precision is decided per tensor, by measurement, never globally. A half-precision input is read
  a frame (or a few) at a time through `libs/image.float_frame`, the work runs in float32 and the
  output keeps the input's dtype, written into a preallocated output; no float16 arithmetic on the
  CPU, and the input is never widened whole (`libs/image.py`).
- A whole-batch IMAGE or MASK output nothing is connected to is not kept (`nodes/common.py`,
  `docs/guide/unused-outputs.md`).
- A node never resizes itself to its content; previews and widgets scale to the node. Values that
  can differ between uses are widgets, not constants.

## Tests

- The tests follow ComfyUI's own layout. Unit tests (`tests/unit/`, mirroring the layers) run in
  process against the real ComfyUI, imported as it runs under `--cpu`; no ComfyUI module is stood
  in for. A test sets a condition by replacing one function with `monkeypatch` (the machine's
  memory, a download's network fetch), never a module. Execution tests (`tests/execution/`) start
  the real ComfyUI server on the CPU with the pack as its one pack, queue real prompts over its
  HTTP API and read the outputs, the history and the log as a client does; test-only nodes come
  from a test pack the server loads.
- Unit and execution tests run on the CPU, locally and in CI. A model there is a tiny one built
  in the test (the real architecture, random weights) or a scripted stand-in: no published model
  file, no download, no GPU. A test that needs a real model or a GPU runs on a pod only when the
  maintainer asks for it.

