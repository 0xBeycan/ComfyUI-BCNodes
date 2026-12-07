# Progress

> Newest entry on top. Each entry: what changed + the **Next step**.

## 2026-12-07 — The web extensions in TypeScript

- Every web extension is TypeScript in `src/` (tsc `strict`, type-aware oxlint, oxfmt), built
  into the committed `web/js/`. Shared helpers: `bcnodes_api`, `grow_inputs`, `wildcard_type`,
  `edited_fields`, `litegraph` (the frontend's LiteGraph) and `narrow` (values known only at run
  time). The frontend's types come from `@comfyorg/comfyui-frontend-types`; `src/comfy.d.ts`
  fills what it lacks, an extension's own setting ids included.
- Every extension has a UI test on the real frontend, both renderers (`tests/ui`). Bugs they
  found, fixed at the cause: Anything Everywhere's markers, Select Switch's "+ Add option", the
  LM nodes' narrowed lists and PreFlight Outcome's list in the Vue renderer; Auto Bypass's
  subgraph-node target; a growing-inputs gap that put Claude's image link on another socket after a
  reload; Power Lora Loader's row menu; Auto Model Downloader (one first-open dialog, lines that
  load back, a new node's status, a queued run's downloads); Save Image With Caption's warning on
  each queue.
- Workflows saved while the growing-inputs gap bug was live still load with the link misplaced.
- The UI tests wait for the state they check, never a fixed time (`tests/ui/fixtures.ts`): a
  full run under load had failed on a fixed pause.
- **Next step:** the CI run on `alpha` (`tests.yml`, on demand); Vitest for the pure functions
  is not set up yet.

## 2026-12-07 — The web extensions back as they worked; UI tests on the real frontend

- `c3a659b` reverts `e466c78`: the rewrite to frontend 1.59.15's public API changed Auto Bypass
  and Fast Groups Bypasser's subgraph behaviour, dropped what the API does not offer, and was
  tested against a stand-in of the frontend. The working extensions are back as they were.
- `tests/ui` (Playwright 1.65.2, pinned in `package.json` / `pnpm-lock.yaml`): ComfyUI's real
  frontend in Chromium, both renderers, against a ComfyUI of the tests' own
  (`tests/ui/server.ts`). Every node created, drawn, saved and loaded back; Power Lora Loader and
  Krea 2 Sampler by clicks. `tests/web` (stand-ins) is gone. CI runs them (`tests.yml`, not run
  yet); locally in ComfyUI-Docker's dev image, `node_modules` in a volume (`AGENTS.md`, Tests).
- `AGENTS.md`: the frontend rule (the public API where it exists, the working call stays where it
  does not) and the rule that tests run the real thing.
- **Next step:** a UI test for every other extension on today's JS, then each file to
  TypeScript 7 (`src/` built into `web/js`) with the same tests green, Vitest for pure functions.

## 2026-12-06 — The working rules follow the user's own instructions

- `AGENTS.md` opens by saying its rules add to the user's own instructions and never override
  them. Plan first answers a question without an edit and reports steps outside the plan; new
  golden rules **Decisions** and **Root cause** (moved up from Tests); a comment that keeps code
  with its reason stays; the full gate runs when `alpha` goes into `main` and in CI, never after
  every change; an upstream pull request, a slash command or a project skill comes at the user's
  word.
- The memory update is the last step of an agreed plan, not of every session (the session
  protocol, `wrap-session`, the roadmap, the docs map); `ponytail` runs on coding tasks inside
  Plan first, not in every response (the prompt hook, the skill); `clean-code`, `write-tests`,
  `review-own-diff`, `ideate`, `write-adr`, the workflow and the Definition of Done follow.
- **Next step:** Phase 1, the GPU run before the release (`docs/product/roadmap.md`).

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
