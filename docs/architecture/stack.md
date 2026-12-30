# Tech stack (locked)

Pin versions where they matter. Other versions: a contribution that adds support for them within
the pack's rules is accepted.

| Layer | Choice | Version | SDK import module |
| ----- | ------ | ------- | ----------------- |
| Host | ComfyUI | 0.47.0 or later (`requires-comfyui`); CI runs ComfyUI-Docker's `ui-rc` image (its newest), the ComfyUI before it is tested locally ([A ComfyUI upgrade](../process/commands.md#a-comfyui-upgrade)) | `comfy.*`, `comfy_extras.*`, `folder_paths`, inside the function; internals only as [ComfyUI's APIs](../process/conventions.md#comfyuis-apis) says |
| Python | CPython | development on 3.14; `requires-python` `>=3.11`, one above ComfyUI's floor (on 3.10 the newest Pillow, 12.3.0, carries known vulnerabilities fixed in 13.0.0); ty checks 3.11 and 3.14 | — |
| Runtime libraries | torch, numpy, Pillow, safetensors, scipy, torchvision, PyAV, PyYAML, aiohttp | ComfyUI's: never pinned here, a pin would fight ComfyUI's own | — |
| Runtime dependencies | `opencv-python`, `anthropic`, `postfx`, `caption-audit`, `nvidia-ml-py` | `pyproject.toml` and `requirements.txt`, which users install; `uv.lock` pins them, and the runtime libraries they pull in, for CI and contributors (`docs/process/commands.md`) | `anthropic`: `pipelines/claude/messages.py`; `postfx`: `pipelines/postfx.py`; `caption_audit`: `pipelines/caption_audit/audit.py`; `pynvml`: `libs/memory_sources.py` |
| Optional packages | SageAttention 2.2.x, `sageattn3`, `nvidia-vfx`, the Pillow AVIF / JXL plugins, SesquiLSR, aria2 | `README.md` §Install | `libs/sage_attention.py`, `libs/resize.py`, `models/sesqui_lsr/loader.py`, `libs/download.py` |
| Model files | Hugging Face repositories (`docs/process/conventions.md` §Adding a model) | — | `libs/download.py` (plain HTTP, by aria2 when it is installed) |
| Frontend | TypeScript in `src/`, built by tsc into ES modules in `web/js/` (committed), served from `WEB_DIRECTORY` | the public API of the frontend the targeted ComfyUI ships | — |
| Lint / typecheck | ruff (ComfyUI's rule selection), ty; for the TypeScript tsc (`strict`), oxlint (type-aware), oxfmt | ruff and ty pinned in `pyproject.toml` and `tests.yml`; the TypeScript tools in `package.json` / `pnpm-lock.yaml` | — |
| Dependency audit | `uv audit --locked` on `uv.lock` (the runtime dependencies, committed; each platform; OSV), `pnpm audit` on `pnpm-lock.yaml` | uv's, from the CI image; pnpm's own | — |
| Frontend types | `@comfyorg/comfyui-frontend-types`, filled in `src/comfy.d.ts` | the newest version not above the frontend the CI image runs (Frontend types, below) | — |
| Tests | pytest with pytest-testmon: unit tests in process on the real ComfyUI (`tests/unit`), execution tests on its real server (`tests/execution`); Playwright on ComfyUI's real frontend for `web/js` (`tests/ui`) | pytest, pytest-testmon and Node pinned in `tests.yml`; Playwright in `package.json`; Node 26 | — |
| CI | GitHub Actions | `.github/workflows/tests.yml` (the full gate on CPU, in ComfyUI-Docker's `beycanai/comfyui:ui-rc` on an amd64 runner), `publish.yml` (Comfy registry, on a release) | — |
| Distribution | Comfy registry, `[tool.comfy]` in `pyproject.toml` | the version in `pyproject.toml` | — |

> For every vendor row, name the **one module** that imports its SDK (`skills/clean-code`, Vendor
> isolation; the list: `overview.md`, Vendor isolation).

## MCP & external tools

None wired in this repo.

## The frontend's inside

What an extension takes from the frontend beyond its documented hooks (its canvas's own methods and
menus, the Vue renderer's state, its stores and undo history) is taken in one module,
`src/frontend.ts`, which also tells apart the frontends that differ. A frontend release that moves
one of them is met there, for every node at once. The lint (`.oxlintrc.json`,
`no-restricted-properties`) refuses these names anywhere else in `src/`; a new one joins the list.

## Frontend types

The web extensions and the UI tests take the frontend's types from the published
`@comfyorg/comfyui-frontend-types`, at the newest version not above the frontend the CI image runs
(`comfyui-frontend-package` in its ComfyUI's `requirements.txt`; today 1.59.1: 1.62.3, for ComfyUI 0.50's frontend, imports
six modules that are not on npm).
`src/comfy.d.ts` fills only what that package lacks, on top of it: the module paths the extensions
import (`scripts/app.js` and the like), the packages it imports that are not on npm (or whose
published version asks for peers the frontend does not use), a member a pack uses that the
package's version does not have yet, and a member the source keeps private. Each fill is the
signature from ComfyUI_frontend's source at the CI image's version, without its comments, with the
source file above it. `skipLibCheck` is off, so the typecheck checks the package too.

When the CI image's frontend moves:

1. Pin the package at the newest version not above it, and the packages its `index.d.ts` imports at
   the versions its own tag's `pnpm-lock.yaml` resolves, exact.
2. Typecheck: a module or a name the package cannot find is a fill to add, from the source at the
   new version.
3. Remove each fill the package now covers; take each other fill again from the source at the new
   version. A fill of a zod schema's type is checked against the source's `z.infer` type, type for
   type: mutually assignable, with the same named keys.
4. Lint, the build check and the UI tests.
