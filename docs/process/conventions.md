# Conventions

How things are done in this pack. Code-shape rules live in `skills/clean-code` and the pack's own in
`skills/comfyui-pack`, testing rules in `skills/write-tests`, security rules in `security.md`.

## Naming & structure

- A node's key is `BC_<Name>`, its category a group under `BCNodes/`; a new group is added when a
  new kind of node needs one, and gets its own topic page.

| What | Where |
|---|---|
| a node's surface: `INPUT_TYPES`, tooltips, `DESCRIPTION`, category, type conversion, its HTTP routes | `nodes/<domain>.py` |
| a flow that combines models and libs; config and contract types | `pipelines/` |
| a model: architecture, weights, cache, its pre/post-processing, adapters over core models | `models/<name>/` |
| model-independent code | `libs/` |
| a node's frontend | `src/`, built into `web/js/`, loaded by path |
| a node's documentation | its section on its topic page `docs/guide/<group>.md`, under `` `BC_<Name>` — Display Name ``: what it does, its inputs and widgets with their defaults, its outputs; a new page gets one line in `README.md`'s Documentation list, which lists no nodes |

### Adding a node

1. Its section on its topic page, approved first (`skills/comfyui-pack`, The node surface).
2. Its class in `nodes/<domain>.py`, a V3 node (ComfyUI's APIs, below): key (`node_id`), display
   name, category, a literal schema. The file holds the surface only; the work goes to a pipeline
   (or straight to `libs/` or `models/` when there is no flow).
3. Registered: the module imported in the root `__init__.py` and added to its registration loop
   (the order is the menu order), with its line in the root docstring's node list; the module in
   `NODE_MODULES` and its keys in `expected` (`tests/test_import_time.py`, which fails on a
   missing one); the module in the eager tuple of `tests/_harness.py` `load_package`. A V3 class
   is listed in its module's `NODE_CLASS_MAPPINGS` like a V1 one, under its `node_id`: ComfyUI
   calls a pack's `comfy_entrypoint` only when its `__init__.py` has no `NODE_CLASS_MAPPINGS`
   (`nodes.py`, `load_custom_node`), and serves a V3 class the same from either (`server.py`,
   `execution.py`); `comfy_entrypoint` replaces the mappings once no V1 node is left. The first V3
   node also adds the pinned `comfy_api` to the module-level imports `skills/comfyui-pack` allows
   and `tests/test_import_time.py` checks: ComfyUI's `nodes.py` imports it before any pack.
4. A whole-batch IMAGE or MASK output among two or more outputs (or on an output node) is heavy,
   and so is a CONDITIONING output that needs an encode of its own: `HEAVY_OUTPUTS`,
   `"hidden": dict(LINK_INPUTS)` (a V3 node: `io.Hidden.prompt` and `io.Hidden.unique_id` in its
   schema's `hidden`, read from `cls.hidden`), `heavy_wanted` and `drop_unwanted`
   (`nodes/common.py`); a row in the `HEAVY` table of `tests/unit/nodes/test_node_unused_outputs.py`.
5. Its tests under `tests/unit/<layer>/` and `tests/execution/` (Testing, below); its frontend under `src/`
   (built into `web/js/`).

### Adding a model

A model the pack keeps between runs is held by the model center ([overview](../architecture/overview.md#a-model)),
never by a slot of a loader's own: a model only this pack loads under a kind of its own, `bcnodes/<name>` (a
variant `bcnodes/<name>:<variant>`); a model both BC packs load (ComfyUI-BCVideoNodes names the same file)
through `models/shared/` (its file name, its module, its load). Outside the center stay a loader node's output
(ComfyUI's cache holds it, as core's loaders) and a file read for one run (a LoRA, metadata):
`tests/unit/test_model_center_rule.py` fails on any other module that loads a model file. `models/shared/` is
the same byte for byte in both packs and imports neither: a change to it goes into both in the same job, and
`center.VERSION` moves with a change to what an entry holds or how it is built.
`tools/check_shared_models.py` ([Commands](commands.md)) fails when the two folders differ or a file
both packs name is defined outside it.

1. Its download: a model only the pack's nodes load or apply (their own loader; a LoRA a node
   applies itself) is downloaded when its file is missing, from the maintainer's `beycanai/*`
   Hugging Face repositories (an upstream model is copied there first, never fetched upstream),
   into its ComfyUI model folder, and the node's model widget lists its default file before the
   first download. A model the user loads with core's loader nodes is never downloaded: its
   topic page names where to get it.
2. A registry family only when there is a real choice between models: its key in
   `models/common/registry.py`, each member registered in its package with
   `register(FAMILY, name, entry)`, and one import line in `models/__init__.py`.
3. Its package, `models/<name>/`: the architecture, the weights (a file in a ComfyUI model folder
   through `models/common/download.model_file`), its pre/post-processing and its loader, as
   `models/birefnet/loader.py`: the module in core's ModelPatcher, held by the model center under the
   package's kind, one file at a time. The loader's build, which the center runs only for a file it
   does not hold, first drops the kind's held file (`unload()`) and, when there was one, frees
   ComfyUI's cache (`mm.soft_empty_cache`); a loader with nothing to do after that drop passes
   `single=True` instead. `unload()` drops the kind with `center.drop` and returns {name: bytes of its
   weights}, {} when empty, and is added to `release_pack_models` in
   `pipelines/process_monitor/clear.py`. **New code** (a model loader, a `ModelPatcher` of the pack's own, a node that picks and
   loads a model): the model is held in core's `ModelPatcher` with an `ON_DETACH` callback (`comfy/patcher_extension.py` `CallbacksMP.ON_DETACH`, run
   by `ModelPatcher.detach` when ComfyUI unloads the model) that drops the pack's own reference, so ComfyUI's
   RAM / VRAM management and `/free` unload it like a core model, never in the pack's
   own release hook; the existing loaders move later ([roadmap](../product/roadmap.md), Later).
4. An LM family: a package with its own `models.yaml`, registered under `LM_FAMILY` (as
   `models/qwen_lm/`), served by one LM node (`FAMILY_NODES` in `nodes/lm.py`) and offered by LM
   Loader; a wrapper node takes a required `BC_LM` input and reaches the family only through
   `pipelines/lm`. A backend registers under `LM_BACKEND`.
5. Matting has one implementation; a second one needs the maintainer's decision on how a node
   picks it.
6. Tiny-config CPU tests under `tests/unit/models/`.

## ComfyUI's APIs

The pack stays as stable as it can and goes where ComfyUI goes, so it does not age.

- New code (a new node or feature, the lines a change writes into existing code; Python or
  TypeScript) is written on ComfyUI's public, versioned APIs, never the old way out of habit: a
  node on the V3 node API from `comfy_api.v0_0_2` (`io.ComfyNode`, `define_schema`, `execute`,
  `io.NodeOutput`; hidden inputs declared in the schema and read from `cls.hidden`;
  `fingerprint_inputs` and `validate_inputs`), never `comfy_api.latest`; a web extension on the
  frontend's public API (`skills/comfyui-pack/references/frontend.md`). That is the default, not
  an absolute: where it cannot do what a node or feature needs, the old way (a V1 node, a frontend
  path outside the public API) is used, and its line says why after `deprecated-kept:`.
- Existing code is not rewritten to fit: it stays until it breaks or is refactored anyway, and then
  moves. A V1 node moved to V3 keeps its surface (`skills/comfyui-pack`, The node surface): its key
  is the schema's `node_id`, its `INPUT_TYPES` names are the input ids, in the same order, with the
  same types, defaults and ranges; its outputs and `OUTPUT_NODE` stay.
- `v0_0_2` is the newest numbered version ComfyUI 0.47.0 ships (`v0_0_1` is a template without the
  node API), but not a frozen one yet: ComfyUI marks it unstable, hands out `latest`'s own `io` and
  `ui` through it, and says it changes without warning until `v0_0_3` takes `latest`'s place
  ([V3 migration](https://docs.comfy.org/custom-nodes/v3_migration), Core Concepts;
  `comfy_api/v0_0_2/__init__.py`). Until then the gate on the CI image is what catches a change.
  **The owner's call (2026-12-08): the V3 part of this rule starts when ComfyUI ships `v0_0_3`, the
  first frozen version, pinned to it; until then a new node may still be a V1 node.** The frontend's
  public API part applies now.
  The pin stays when a newer version appears; moving to one is a step of its own.
- ComfyUI's internals (`comfy.ldm.*`, `comfy.model_patcher`, `comfy.ops`, any underscore member,
  such as the SeedVR2 VAE's `_encode`, whose signature changed in 0.47.0) carry no version promise.
  They are reached only for what the public API does not offer, each from one place, and that call
  is tested against ComfyUI's real code (its class at a tiny size, or at least its real signature),
  never only against a stand-in that restates the signature.

## Node interface

- A node's inputs carry tooltips and the node a `DESCRIPTION`.
- An HTTP route's path starts with `/bcnodes/`, an event's name with `bcnodes.`.

## Logging & observability

How anyone (agent or human) understands what the running node did and why it failed.

- The pack's console lines go through `logging` with the `[BCNodes]` prefix and the node's name.
- **Use levels deliberately:** `debug` (dev detail) · `info` (notable events) · `warning`
  (recoverable) · `error` (needs attention). No `info`-spam in per-frame loops.
- **A line says something new:** no line whose counts are all zero (a LoRA that loaded whole gets
  none, as in core's loader); a line a prompt would repeat unchanged (a wrapper's setting at each
  sampler run) once per prompt (`libs/run_log.py`); a download's progress through
  `libs/download.ProgressLog`.
- **Never log secrets:** no token or API key, ever (the token store: `libs/download.py`).

## Testing

The rules are in `skills/write-tests` and `skills/comfyui-pack` (Tests); this is how the suite is
built.

- **The runner** — pytest with pytest-testmon, beside the import-time gate and Playwright. Their
  commands, and what they need: `commands.md`.
- **Where a case lives:** a case that reads what a client sees (the outputs, the prompt as the
  server ran it, the nodes run or cached, an error, a log line) is an execution test,
  `tests/execution/test_<node or topic>.py`; one that reads inside ComfyUI or replaces one function
  is a unit test, in `tests/unit/<layer>/` of the code it calls directly (a case entered through a
  node method in `tests/unit/nodes/`). Unit basenames carry the layer prefix (`test_node_`,
  `test_pipe_`, `test_model_`, `test_lib_`). The layer folders hold no `__init__.py`: pytest imports
  each test by its basename, so none becomes an importable `nodes` / `models` package.
- **Levels:**
  - **Unit** — a module's logic on small CPU tensors, in process on the real ComfyUI; through its
    real executor where the case needs a prompt run (`comfy_runtime`). The bulk of the suite.
  - **Execution** — the real ComfyUI server with the pack, real prompts over its HTTP API
    (`tests/execution/`); the `web/js` extensions on ComfyUI's real frontend in Playwright, both
    renderers (`tests/ui/`).
  - **Contract** — the layers (`tests/unit/test_layers.py`), the model center rule
    (`tests/unit/test_model_center_rule.py`), no ComfyUI module stood in for
    (`tests/unit/test_comfyui_stand_ins.py`), the import time and the registered keys
    (`tests/test_import_time.py`), every node with None / empty inputs
    (`tests/unit/nodes/test_node_empty_inputs.py`), the unused heavy outputs
    (`tests/unit/nodes/test_node_unused_outputs.py`).
- **The harness:** each test file and helper says in its docstring what it covers.
  `tests/unit/conftest.py` (the real ComfyUI in process: the pack's binding, its folders, an
  executor), `tests/execution/conftest.py` (the real server and its client; test-only nodes in
  `tests/execution/testing_nodes/`), `tests/_harness.py` (how the tests bind the pack),
  `tests/_prompt.py` (a prompt's nodes) and `tests/conftest.py` (collection; the outputs in
  `tests/results/`, or under `$TEST_RESULTS_DIR` when set, as in ComfyUI-Docker's dev image). `tests/_krea2edit_original.py` is a test-only oracle, never imported by the
  pack.
- **Outside the suite:** two scripts, each with its usage in its docstring:
  `tests/parity_seedvr2_video.py` (the SeedVR2 nodes against ComfyUI's own; a GPU for the VAE) and
  `tests/compare_sage_attention.py` (Patch Sage Attention's kernels against torch SDPA; a CUDA GPU).

## Commits & branches

- Convention: `<Area>: <what changed>`, a plain sentence; the area is a node, a part or a file
  (`Sage Attention: ...`, `CI: ...`, `Docs: ...`).
- **The commit message is the project's record** — there is no separate progress log, so parallel
  work never collides in one. Its body says why the change was made, any dead end worth keeping,
  the roadmap item it finishes, and the next step when the work leaves one. It names no person and
  no agent: git records the author.
- Branches: `main` (released), `alpha` (work), which goes into `main` once its tests have passed;
  another branch only when the user asks, named for its job. Contributors' pull requests go to
  `alpha`.
- Commit, push, branch and PR flow: the user's own instructions.
- **A release comes last:** it is cut from `main`; everything that names or describes the version
  is updated and committed before it, and checked against that version just before it is
  published — never publish and fix the docs after.

## Third-party code

The pack is MIT. Vendored code keeps its LICENSE in its own subdirectory; the folders and their
licences are listed in `README.md` §Third-party code and license and in `THIRD_PARTY_NOTICES`.
