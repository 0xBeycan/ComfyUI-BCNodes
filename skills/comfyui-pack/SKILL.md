---
name: comfyui-pack
description: This pack's own rules for its code and tests, on top of clean-code and write-tests - the node surface saved workflows rely on, the layers and imports, ComfyUI's own way, the frontend and its types, models, precision, speed and memory, a bug found in ComfyUI, tests on the real ComfyUI. Use whenever writing or changing the pack's Python, TypeScript or tests, or a node's interface.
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
- Frontend: the public API where the frontend offers one. A call the frontend deprecates with a
  one-to-one replacement moves to it; one it deprecates with none stays, with its reason on the
  line, until the frontend offers one; nothing is rewritten to fit the new API. Every extension
  works in both renderers (classic canvas and Vue nodes). Accepted when the real UI test, in the
  real ComfyUI, passes in both renderers with no warning or error from the pack's frames
  (`alwaysRepeatWarnings`), from the document's opening to its end; the only warnings it accepts
  are the deprecations of those kept calls, each matched to the reason on its line. No stand-in of
  the frontend or of ComfyUI. The reason is written after `deprecated-kept:` (`tests/ui/fixtures.ts`).
- Types: every line of the pack's TypeScript (the web extensions, the UI tests, the configs) is
  typed, and the typecheck (`strict`), oxlint (type-aware, `--deny-warnings`) and oxfmt (`--check`)
  report nothing. No `any`, written or inferred; no `@ts-ignore` or `@ts-expect-error`; no cast
  (`as`) or non-null `!` in place of a check the code does not make. A value whose shape is known
  only at run time (a route's JSON, a saved workflow's values) is `unknown` and narrowed by a check.
  The frontend's types, the page's globals in the UI tests included, come from the published
  `@comfyorg/comfyui-frontend-types`, at the newest version not above the frontend the CI image
  runs (`comfyui-frontend-package` in its ComfyUI's `requirements.txt`). What that package lacks
  is filled on top of it, never beside it, in one declaration file (`src/comfy.d.ts`): the
  frontend's module paths the extensions import (`scripts/app.js` and the like), the packages it
  imports that are not on npm, a member a pack uses that its version does not have yet, a member
  the source keeps private. Each fill is the signature from the frontend's source at the CI
  image's version (not its comments), with the source file and the reason it is there; a fill the
  package comes to cover is removed when its version moves (`docs/architecture/stack.md`,
  Frontend types).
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
- A bug found in ComfyUI or its frontend gets a cheap check first, in the clones under
  `../upstream/` (`origin` the fork, `upstream` Comfy-Org; `git fetch upstream` first), never in a
  new clone: `git log -L` on the lines that cause it shows the commit and pull request that wrote
  them (on purpose or not), and one `gh pr list --search` on that file shows a fix already open or
  merged. If it is a bug, the user is told in one message and the pack fixes it for itself. The
  pack's fix turns itself off when ComfyUI has the upstream fix: it checks for the fix itself (the
  behaviour the fix changes), so the same work never runs twice and nobody has to track it; it may
  be deleted later, when that code is touched anyway.
- The upstream pull request is planned with the fix but opened last: its branch waits in the clone
  until the pack's release that carries the fix is out, and the pull request links that release
  (the same fix, already shipped in the pack). The two checks above run again just before it is
  opened. The branch starts from `upstream/master` (`upstream/main` for the frontend) and is pushed
  to the fork; the fork's default branch stays as it is. It follows the rules that repo's review
  bot enforces: its AGENTS.md, the guides its `.coderabbit.yaml` names for the touched files, and
  its pull request template. Its commits carry no AI co-author trailer and do not mention AI. A
  first pull request from the fork runs no CI until a maintainer approves it, and waiting runs fail
  after 30 days, so the pull request asks the maintainer of the touched code to approve them. A
  security vulnerability goes the way the repo's security policy says, not into a public pull
  request.
- Precision is decided per tensor, by measurement, never globally. A half-precision input is read
  a frame (or a few) at a time through `libs/image.float_frame`, the work runs in float32 and the
  output keeps the input's dtype, written into a preallocated output; no float16 arithmetic on the
  CPU, and the input is never widened whole (`libs/image.py`).
- A whole-batch IMAGE or MASK output nothing is connected to is not kept (`nodes/common.py`,
  [Unused outputs](../../docs/guide/unused-outputs.md)).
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

