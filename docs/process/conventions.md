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
2. Its class in `nodes/<domain>.py`: key, display name, category, a literal `INPUT_TYPES`. The
   file holds the surface only; the work goes to a pipeline (or straight to `libs/` or `models/`
   when there is no flow).
3. Registered: the module imported in the root `__init__.py` and added to its registration loop
   (the order is the menu order), with its line in the root docstring's node list; the module in
   `NODE_MODULES` and its keys in `expected` (`tests/test_import_time.py`, which fails on a
   missing one); the module in the eager tuple of `tests/_harness.py` `load_package`.
4. A whole-batch IMAGE or MASK output among two or more outputs (or on an output node) is heavy,
   and so is a CONDITIONING output that needs an encode of its own: `HEAVY_OUTPUTS`,
   `"hidden": dict(LINK_INPUTS)`, `heavy_wanted` and `drop_unwanted` (`nodes/common.py`); a row in
   the `HEAVY` table of `tests/unit/nodes/test_node_unused_outputs.py`.
5. Its tests under `tests/unit/<layer>/` and `tests/execution/` (Testing, below); its frontend under `src/`
   (built into `web/js/`).

### Adding a model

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
   through `models/common/download.model_file`), a single-slot cache as `models/birefnet/loader.py`
   (the module in core's ModelPatcher; `unload()` returns {name: bytes of its weights}, {} when
   empty, and is added to `release_pack_models` in `pipelines/process_monitor/clear.py`), its
   pre/post-processing.
4. An LM family: a package with its own `models.yaml`, registered under `LM_FAMILY` (as
   `models/qwen_lm/`), served by one LM node (`FAMILY_NODES` in `nodes/lm.py`) and offered by LM
   Loader; a wrapper node takes a required `BC_LM` input and reaches the family only through
   `pipelines/lm`. A backend registers under `LM_BACKEND`.
5. Matting has one implementation; a second one needs the maintainer's decision on how a node
   picks it.
6. Tiny-config CPU tests under `tests/unit/models/`.

## Node interface

- A node's inputs carry tooltips and the node a `DESCRIPTION`.
- An HTTP route's path starts with `/bcnodes/`, an event's name with `bcnodes.`.

## Logging & observability

How anyone (agent or human) understands what the running node did and why it failed.

- The pack's console lines go through `logging` with the `[BCNodes]` prefix and the node's name.
- **Use levels deliberately:** `debug` (dev detail) · `info` (notable events) · `warning`
  (recoverable) · `error` (needs attention). No `info`-spam in per-frame loops.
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
  - **Contract** — the layers (`tests/unit/test_layers.py`), no ComfyUI module stood in for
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
