# Tech stack (locked)

Detailed companion to `AGENTS.md` section 4. Pin versions where they matter.

| Layer | Choice | Version | SDK import module |
| ----- | ------ | ------- | ----------------- |
| Host | ComfyUI | 0.47.0 or later (`requires-comfyui` in `pyproject.toml`); CI runs the image of that version | `comfy.*`, `comfy_extras.*`, `folder_paths`, inside the function |
| Python | CPython | development on 3.14; `requires-python` `>=3.10`, ComfyUI's floor; ty checks 3.10 and 3.14 | — |
| Runtime libraries | torch, numpy, Pillow, safetensors, scipy, torchvision, PyAV, PyYAML, aiohttp | ComfyUI's: never pinned here, a pin would fight ComfyUI's own | — |
| Runtime dependencies | `opencv-python`, `anthropic`, `postfx`, `caption-audit` | `requirements.txt` and `pyproject.toml` | `anthropic`: `pipelines/claude/messages.py`; `postfx`: `pipelines/postfx.py`; `caption_audit`: `pipelines/caption_audit/audit.py` |
| Optional packages | SageAttention 2.2.x, `sageattn3`, `nvidia-vfx`, `nvidia-ml-py`, the Pillow AVIF / JXL plugins, SesquiLSR | `README.md` §Installation | `libs/sage_attention.py`, `libs/resize.py`, `libs/memory_sources.py`, `models/sesqui_lsr/loader.py` |
| Model files | Hugging Face repositories (`docs/process/conventions.md` §Adding a model) | — | `libs/download.py` (plain HTTP) |
| Frontend | plain ES modules, served from `WEB_DIRECTORY` | the public API of the frontend the targeted ComfyUI ships | — |
| Lint / typecheck | ruff (ComfyUI's rule selection), ty | pinned in `pyproject.toml` and `tests.yml` | — |
| Tests | pytest with pytest-testmon; Node's test runner for `web/js` | pytest and Node pinned in `tests.yml`; Node 22+ | — |
| CI | GitHub Actions | `.github/workflows/tests.yml` (the full gate in the published ComfyUI image), `publish.yml` (Comfy registry, on a release) | — |
| Distribution | Comfy registry, `[tool.comfy]` in `pyproject.toml` | the version in `pyproject.toml` | — |

> For every vendor row, name the **one module** that imports its SDK (vendor
> isolation — `AGENTS.md` §3). Interface/adapter + contract test arrive with a
> second implementation; record that as an ADR when it happens.
