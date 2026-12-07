# Development

The commands are in [AGENTS.md](../AGENTS.md) §6; this page is what they need and where their
parts are described.

## Install

The pack goes into a ComfyUI checkout's `custom_nodes/` ([Install](../README.md#install)),
or next to a ComfyUI checkout for the tests alone. The tests run on ComfyUI's Python, with the
pack's requirements installed and these:

- `pytest` and `pytest-testmon`: the tests, and the unit tests a change affects.
- `postfx`, `caption-audit` and `anthropic` importable: at `uv.lock`'s versions, by AGENTS.md §6's
  install command as CI installs them, or
  `PYTHONPATH=/path/to/postfx:/path/to/caption-audit` for local checkouts of the first two. Without
  one of them pytest skips the tests that need it; a skip is red in CI.
- A ComfyUI checkout with its requirements, for every Python test: the unit tests import it
  (`PYTHONPATH="$COMFYUI_DIR"`; without it they stop at the start) and the execution tests start
  its server (`COMFYUI_DIR`, default `/opt/ComfyUI`; with the pack inside `ComfyUI/custom_nodes/`
  it is `COMFYUI_DIR=../..`).
- Node and pnpm at the versions AGENTS.md §6 names, for the web tooling `package.json` and
  `pnpm-lock.yaml` pin: tsc builds `src/` into `web/js/`, oxlint and oxfmt check it, Playwright runs
  the UI tests. In development they run in ComfyUI-Docker's dev image, `node_modules` in a volume.
- ty resolves the pack's relative imports only from a checkout whose folder name is a Python
  identifier: check it out (or mount it) as `bcnodes`.

## Tests

Each test file and helper says in its docstring what it covers. The harness:
`tests/unit/conftest.py` (the real ComfyUI in process: the pack's binding, its folders, an
executor), `tests/execution/conftest.py` (the real server and its client; test-only nodes in
`tests/execution/testing_nodes/`), `tests/_harness.py` (how the tests bind the pack),
`tests/_prompt.py` (a prompt's nodes) and `tests/conftest.py` (collection; the outputs in
`tests/results/`). The rules: `tests/unit/test_layers.py` (the layers) and
`tests/unit/test_comfyui_stand_ins.py` (no ComfyUI module stood in for);
`tests/test_import_time.py` is the import-time gate. `tests/_krea2edit_original.py` is a test-only
oracle, never imported by the pack.

Two scripts outside the suite, each with its usage in its docstring:
`tests/parity_seedvr2_video.py` (the SeedVR2 nodes against ComfyUI's own; a GPU for the VAE) and
`tests/compare_sage_attention.py` (Patch Sage Attention's kernels against torch SDPA; a CUDA GPU).
