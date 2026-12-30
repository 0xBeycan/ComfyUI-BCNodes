# Commands

Run with the Python ComfyUI runs on, from the repo root. `.github/workflows/tests.yml` runs all of
them on each pull request to `main` and on demand (`only_web`: the web gates alone); when a
command changes, change both together.

## What they need

The pack goes into a ComfyUI checkout's `custom_nodes/` ([Install](../../README.md#install)),
or next to a ComfyUI checkout for the tests alone. The tests run on ComfyUI's Python, with the
pack's requirements installed and these:

- `pytest` and `pytest-testmon`: the tests, and the unit tests a change affects.
- `postfx`, `caption-audit` and `anthropic` importable: at `uv.lock`'s versions, by the install
  command below as CI installs them, or `PYTHONPATH=/path/to/postfx:/path/to/caption-audit` for
  local checkouts of the first two. Without one of them pytest skips the tests that need it; a
  skip is red in CI.
- A ComfyUI checkout with its requirements, for every Python test: the unit tests import it
  (`PYTHONPATH="$COMFYUI_DIR"`; without it they stop at the start) and the execution tests start
  its server (`COMFYUI_DIR`, default `/opt/ComfyUI`; with the pack inside `ComfyUI/custom_nodes/`
  it is `COMFYUI_DIR=../..`).
- Node and pnpm at the versions below, for the web tooling `package.json` and `pnpm-lock.yaml`
  pin: tsc builds `src/` into `web/js/`, oxlint and oxfmt check it, Playwright runs the UI tests.
- ty resolves the pack's relative imports only from a checkout whose folder name is a Python
  identifier: check it out (or mount it) as `bcnodes`.

## The commands

| Command | What it does |
|---|---|
| `uv export --locked --no-emit-project --quiet \| uv pip install -r - pytest==9.2.0 pytest-testmon==2.4.1` | install, into ComfyUI's environment: the dependencies at the versions `uv.lock` pins, the ones CI tests and audits |
| `ruff check` | lint (the version `pyproject.toml` pins) |
| `uv lock` | `uv.lock` (committed) in step with `pyproject.toml`'s dependencies, after a change to them |
| `uv audit --locked --preview-features audit-command --python-platform <linux, macos, windows>` | `uv.lock`'s packages, for each platform, against the known vulnerabilities (OSV); a finding fails, and so does a `uv.lock` out of step |
| `ty check --extra-search-path "$COMFYUI_DIR" --python-version 3.11` (and `3.14`) | typecheck, from a checkout named `bcnodes` (`pyproject.toml`, `[tool.ty.environment]`) |
| `PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit` | unit — affected: the tests a change can affect (testmon is on by default, `pyproject.toml`; a worktree's first run starts from a copy of its main checkout's data, then keeps its own, `tests/conftest.py`) |
| `PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit -o addopts=` | unit — full: every test passes, 0 skipped |
| `COMFYUI_DIR=/path/to/ComfyUI python -m pytest tests/execution -o addopts= [file ...]` | execution: the real server, the prompts of the files named (all without a name); 0 skipped |
| `python tests/test_import_time.py` | the import-time gate |
| `python tools/check_shared_models.py /path/to/ComfyUI-BCVideoNodes` | the two packs' shared models, against a ComfyUI-BCVideoNodes checkout: `models/shared/` and the tool the same in both, every model file both packs name defined there (`docs/process/conventions.md`, Adding a model) |
| `pnpm install`, `pnpm exec playwright install --with-deps chromium` | the web tooling the lockfile pins (pnpm 12, Node 26) |
| `pnpm audit` | the lockfile's packages against the known vulnerabilities; a finding fails |
| `pnpm typecheck` | tsc, `strict`, on `src/` and on the UI tests |
| `pnpm lint` | oxlint, type-aware, on `src/` and `tests/`; a warning fails |
| `pnpm format` | oxfmt `--check` on `src/` and `tests/` |
| `pnpm build` | `src/` built into `web/js/`; the build is committed and CI fails when building it again changes `web/js/` |
| `pnpm test:ui [file ...]` | web/js on ComfyUI's real frontend in Playwright's Chromium, both renderers; starts its own ComfyUI on port 8190 with this checkout as its one pack (`tests/ui/server.ts`) |

## A ComfyUI upgrade

CI runs in ComfyUI-Docker's `ui-rc` image (`tests.yml`): the production image of ComfyUI-Docker's newest `main`
build, linux/amd64, torch's CUDA build on the CPU (no GPU on the runner). It moves with every such build, so a new
ComfyUI reaches CI with no change to `tests.yml`. An upgrade goes: ComfyUI-Docker raises its ComfyUI and builds
`ui-rc`; the pack is adapted on a branch whose pull request CI runs on that image; the full gate also runs locally
on the previous ComfyUI-Docker release's Mac image (ComfyUI-Docker's `dev/`, `BASE_IMAGE` that tag), so the
ComfyUI the pack ran on keeps working; the pack is released; then ComfyUI-Docker releases the image, which installs
the pack's release.

Where an upgrade is likely to break, and what answers for it: the frontend's inside, in
`src/frontend.ts` and the UI tests; ComfyUI's own model code the pack drives, in the unit tests that
run on its real layers. A pack that reads one more thing of ComfyUI's model code gets such a test
with it: a stand-in keeps passing when ComfyUI changes.

## What a change runs

The Python tests, the checks (lint, typecheck, import time, audit) and the web gates do not depend on
each other: they run at the same time, in CI as one job each.

Every change to code runs the quick checks before it is pushed, each in seconds, so CI never meets them first: `ruff check` and `ty check` (Python 3.11 and 3.14) for Python; `pnpm typecheck`, `pnpm lint` and `pnpm format` for `src/` and `tests/`. A change runs the tests it can affect: the affected unit tests by `--testmon`, plus the execution
files of the nodes the change touches, by name (testmon cannot see the server process), the
import-time gate when it changes an import, an extension's UI tests when it changes `src/`, and
the lockfile's audit when it changes `uv.lock` or `pnpm-lock.yaml`. A docs-only change runs
nothing. A change to `models/shared/` or to a model file name also runs
`tools/check_shared_models.py` with a ComfyUI-BCVideoNodes checkout. The full gate runs when `alpha` goes into `main` and wherever CI runs it (`tests.yml`: a
pull request to `main`, or on demand), never after every change. CI is not part of a change: what
a change runs, it runs locally, and CI runs everything on the pull request into `main`.
