# Progress

> Newest entry on top. Each entry: what changed + the **Next step**.

## 2026-12-06 — Phase 1: the Anthropic SDK in one module

- `pipelines/claude/chat.py` no longer imports `anthropic`: `pipelines/claude/messages.py`
  turns the SDK's APIError into its own `APIRequestError` (`api_errors`), which Claude and Claude
  Chat both use; the messages are the same. `tests/test_layers.py` now checks that each SDK is
  imported in its one module (`VENDOR_MODULES`).
- **Next step:** Phase 1, the GPU run before the release (`docs/product/roadmap.md`).

## 2026-12-06 — Phase 0: rules, docs tree, memory bank and skills

- `AGENTS.md` holds the rules, the stack, the top-level map and the commands; `CLAUDE.md`
  imports it. The docs tree (architecture, process, product, features, memory), `skills/` and
  their Claude Code wiring are in place. The node pages, `docs/development.md` and `tests.yml`
  stayed the pack's own. Each of the new structure's files was kept only where it has a job here.
- Each fact of the old `CLAUDE.md` now lives in one place: its module inventory and its notes on
  the Process Monitor, the half-precision read, the unused outputs and the downloader were
  already in the module docstrings and the node pages, and were dropped from it; the rules went
  to `AGENTS.md`, the shape to `docs/architecture/overview.md`, the how-tos to
  `docs/process/conventions.md`, two decisions with a rejected alternative to ADRs.
- Found while writing the overview: `pipelines/claude/chat.py` imports `anthropic` beside
  `pipelines/claude/messages.py` (roadmap, Phase 1).
- **Next step:** Phase 1, the GPU run before the release (`docs/product/roadmap.md`).
