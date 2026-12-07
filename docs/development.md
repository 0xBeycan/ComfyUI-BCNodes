# Development

The commands are in [AGENTS.md](../AGENTS.md) §6; this page is what they need and where their
parts are described.

## Install

The pack goes into a ComfyUI checkout's `custom_nodes/` ([Installation](../README.md#installation)),
or next to a ComfyUI checkout for the tests alone. The tests run on ComfyUI's Python, with the
pack's requirements installed and these:

- `pytest` and `pytest-testmon`: the unit tests, and the ones a change affects.
- `postfx`, `caption-audit` and `anthropic` importable: `requirements.txt`, or
  `PYTHONPATH=/path/to/postfx:/path/to/caption-audit` for local checkouts of the first two. Without
  `anthropic` the runtime test fails at its Claude sections and pytest skips the Claude tests; a
  skip is red in CI.
- A ComfyUI checkout with its requirements, for the runtime test: `$COMFYUI_DIR`, or `ComfyUI`
  next to the pack (with the pack inside `ComfyUI/custom_nodes/` it is `COMFYUI_DIR=../..`).
  Without one the runtime test prints SKIP, which counts as a failure.
- Node and pnpm at the versions AGENTS.md §6 names, for the web tooling `package.json` and
  `pnpm-lock.yaml` pin: tsc builds `src/` into `web/js/`, oxlint and oxfmt check it, Playwright runs
  the UI tests. In development they run in ComfyUI-Docker's dev image, `node_modules` in a volume.
- ty resolves the pack's relative imports only from a checkout whose folder name is a Python
  identifier: check it out (or mount it) as `bcnodes`.

## Tests

Each test file and helper says in its docstring what it covers: `tests/unit/test_layers.py`,
`tests/test_import_time.py`, `tests/test_nodes.py`, `tests/test_runtime.py` (its sections are
`SECTIONS` at the end of the file, each one's docstring what it proves), `tests/_harness.py` (how
the tests bind the pack) and `tests/conftest.py`. `tests/_krea2edit_original.py` is a test-only
oracle, never imported by the pack.

Two scripts outside the suite, each with its usage in its docstring:
`tests/parity_seedvr2_video.py` (the SeedVR2 nodes against ComfyUI's own; a GPU for the VAE) and
`tests/compare_sage_attention.py` (Patch Sage Attention's kernels against torch SDPA; a CUDA GPU).
