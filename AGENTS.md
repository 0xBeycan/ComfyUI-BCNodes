# AGENTS.md

These are this project's rules. They add to the user's own instructions for the agent (the tool's
user-level file, such as `~/.claude/CLAUDE.md`) and never override them: where the two disagree,
the user's instructions win.

## 0. Language policy (mandatory)

The repository is written in **English**: code, identifiers, comments, docs, commit messages, logs,
error strings and UI copy. No exceptions. Conversation with the user may be in any language.

## 1. Project in one sentence

ComfyUI utility nodes, mostly for image work (prepare, generate, refine, check and save images) and
for keeping workflows simple, each measured for correctness, speed and RAM / VRAM, the bugs found
fixed and reported upstream.

## 2. Session protocol

**At the start of every session**, read in this order:

1. This file (`AGENTS.md`)
2. `docs/memory/context.md` — current working state
3. `docs/memory/progress.md` — done / in progress / next

Everything else is read when a task needs it, starting from the map in `docs/README.md`; the ADRs
when a task touches a past decision.

**When agreed work is finished**, the last step of its plan updates `docs/memory/progress.md` (and
`context.md` / `docs/product/roadmap.md` when they changed) and commits it with the work; checklist
in `docs/process/ai-session-protocol.md`. A session that only answered questions or discussed
changes no file.

## 3. Golden rules

- **One home per fact:** a fact is written once, where it belongs, and every other place links to
  it: what code does in the code, a node in its section of its topic page, the system's shape in
  `docs/architecture/overview.md`, a rejected alternative in an ADR. This file holds only what
  does not grow with the project (rules, the top-level map, commands); other agent entry files are
  thin wrappers that point here.
- **Plan first, both lanes:** discussion comes before the plan: while a point is open, messages
  discuss it and carry no plan. Then write the plan once: how you read the request, each step with
  its check, and the files it touches; then wait for the user's go. A question, a doubt or a
  complaint gets an answer, never an edit or a command. Follow the agreed steps; a step outside
  them is stated with its reason and waits for the user's go, unless the user has said to work
  autonomously: then make it and report it, with its reason, at the end.
- **Git:** work and commit on the checked-out branch; no new branch or worktree unless the user
  asks. After each verified commit, push when the branch already tracks a remote; a branch with no
  remote is pushed only when the user says so. Never force-push; open a PR only when asked. Work
  happens on `alpha`, which goes into `main` only when the user says so, once its tests have
  passed. A separate branch the user asked for ends merged into `alpha`; `alpha` is the one pushed,
  never the work branch. Contributors' pull requests go to `alpha`. A release is cut from `main`
  and comes last: everything that names or describes the version is updated and committed before
  it, and checked against that version just before it is published; never publish and fix the
  docs after.
- **Spec in the spec lane:** spec-lane work starts from `docs/features/<name>.md`; a new node or a
  change to a node's interface starts from its section on its topic page (The node surface,
  below). Vibe-lane work records intent and outcome in `docs/memory/progress.md`.
- **Decisions:** a technical choice the evidence settles (the official docs or code, or several
  independent sources that agree) is made in the plan, with its source. A goal, scope, priority or
  spending choice, and a technical choice the evidence leaves open, goes to the user as a
  recommendation, or as a test proposal when a test can settle it, and the user picks.
- **ADR when an alternative was rejected** (or the decision will tempt a future undo):
  `docs/architecture/adr/`; the descriptive file names are the index.
- **Vendor isolation:** each external vendor's SDK is imported in exactly one module.
  Interface/adapter + contract test arrive with the second implementation, not before.
- **Test-first, both lanes:** the suite stays green. Behaviour-changing code starts from a failing
  test, in every lane (Tests, below; `docs/process/conventions.md` §Testing).
- **Root cause, both lanes:** a bug, a review finding or a failing test is a symptom. Before the
  first fix, find its cause, the design that let it happen and every place the same cause shows.
  Before behaviour users rely on changes, a table of every input shape against the released
  version's result (`git show vX.Y.Z:<file>`) becomes tests, and all of it is fixed in one pass,
  at the cause. A fix that brings a new finding means the design is the cause: stop patching,
  rebuild it. What a released version does is said only after reading its code.
- **Definition of Done is a gate:** `docs/process/definition-of-done.md`.
- **Two lanes, shared invariants:** work runs in a **vibe** or a **spec** lane
  (`docs/process/workflow.md`). Every rule and NEVER item here holds in **both**; the lanes differ
  only in upfront ceremony (spec, ADR-before-code), never in the rules.
- **Comments explain "why", not "what"**, in English. Code kept in a comment on purpose, with its
  reason beside it (the old version and why it changed, or what turns it back on), is a "why" and
  stays; commented-out code with no reason is removed.

### The node surface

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
- A question these rules answer is not asked: it is fixed. What goes to the maintainer (Decisions,
  above) is few, each with a recommendation.

### Layers and imports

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

### Code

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

### Untrusted input

Any client that reaches ComfyUI can call the pack's routes, and a shared workflow or an API prompt
is a file from a stranger. So every request field, query value, header, frontend setting and node
input is untrusted, a dropdown value too: ComfyUI checks a dropdown value against its list only
when it is typed in, not when it comes over a link, and an API prompt can put a JSON literal on
any custom-type input.

- A value that reaches the file system stays, by `os.path.realpath` and `os.path.commonpath`,
  inside the one folder it may use, links followed, before anything is read, written, renamed,
  deleted or listed. The check runs at the sink, on the same string the sink opens, with the
  helpers in `libs/files.py`. A folder outside comes only from a setting the machine's owner sets
  at startup (an environment variable), never from a workflow or a request. A refusal names the
  path as given, never where it resolves.
- A dropdown value that becomes a path, a file name or a loader's argument is checked against its
  list again where it is used.
- Downloads come only from the hosts in `libs/download.py` (`HOSTS`), compared on the parsed host
  name: the listed domain or a subdomain of it, never a substring or a prefix. A token goes only
  to the host it belongs to and is dropped on a redirect to another host.
- Nothing a workflow or a request supplies is run, imported, unpickled or handed to a shell.
- Secrets stay on the server: no route or output returns them, and a check compares in constant
  time.
- Reads count as much as writes. A fix for one finding sweeps the whole pack for every place of
  the same kind.

### Output, speed and memory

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
  [Unused outputs](docs/guide/unused-outputs.md)).
- A node never resizes itself to its content; previews and widgets scale to the node. Values that
  can differ between uses are widgets, not constants.

### Tests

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

### Docs and licences

- The docs are one source for users and agents (the node pages). The contributor rules are
  public; the maintainer's environment (containers, directories, pods) and real data never enter
  the repository.
- The pack is MIT. Vendored code keeps its LICENSE in its own subdirectory; the folders and their
  licences are listed in `README.md` §Third-party code and license and in `THIRD_PARTY_NOTICES`.

### NEVER

- Write a language other than English into the repo.
- Commit secrets (`.env`, keys, tokens) or large binaries / build artifacts.
- Import a vendor SDK from more than one module.
- Build a contract-dependent part before its contract exists.
- Break the layers.
- Write behaviour-changing code before its failing test.

## 4. Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Host | ComfyUI 0.47.0 or later | `requires-comfyui` in `pyproject.toml`; the version CI's image runs |
| Python | development on 3.14 | `requires-python` `>=3.11`, one above ComfyUI's floor: on 3.10 the newest Pillow carries known vulnerabilities (`pyproject.toml`); ty checks 3.11 and 3.14 |
| Dependencies | the four packages in `requirements.txt`; the rest from ComfyUI | `README.md` §Install; optional packages there too |
| Frontend | TypeScript in `src/`, built by tsc into `web/js/` (committed), served by ComfyUI | the frontend's public API; its types from `@comfyorg/comfyui-frontend-types` and `src/comfy.d.ts` |
| Gate | ruff, ty, pytest with pytest-testmon, uv audit; tsc, oxlint, oxfmt, Playwright, pnpm audit | `docs/architecture/stack.md` |
| Other versions | a contribution that adds support for them within these rules is accepted | |

Detailed companion: `docs/architecture/stack.md`.

## 5. Repo map

Top-level folders only, one line each; what a folder holds lives in its own doc. This map changes
only when a top-level folder is added or removed.

| Folder | Holds |
|---|---|
| `nodes/` | the ComfyUI surface: inputs, widgets, outputs, the HTTP routes; one file per domain |
| `pipelines/` | flows that combine models and libs |
| `models/` | a package per model; `models/common/` (registry, download, the LM runtime, DyPE) |
| `libs/` | model-independent code |
| `src/` | the web extensions' TypeScript and the frontend's types (`comfy.d.ts`), built into `web/js/` |
| `web/` | the frontend: `web/js/`, built from `src/` and never edited by hand, served by ComfyUI |
| `locales/` | the frontend's strings |
| `luts/` | the folder users drop `.cube` LUTs into |
| `tools/` | scripts run by hand, never by the pack |
| `tests/` | every test: `unit/` (by layer), `execution/` (the real server; `testing_nodes/`), `ui/` (Playwright), the import-time gate; their outputs in `tests/results/` (git-ignored) |
| `docs/` | the node pages (listed in `README.md`), architecture, process, product, memory |
| `skills/` | portable agent skills (`skills/README.md`) |

## 6. Commands

Run with the Python ComfyUI runs on, from the repo root (what each part needs:
`docs/development.md`). `.github/workflows/tests.yml` runs all of them on each pull request to
`main` and on demand (`only_web`: the web gates alone); when a command changes, change both together.

| Command | What it does |
|---|---|
| `uv export --locked --no-emit-project --quiet \| uv pip install -r - pytest==9.2.0 pytest-testmon==2.4.1` | install, into ComfyUI's environment: the dependencies at the versions `uv.lock` pins, the ones CI tests and audits |
| `ruff check` | lint (the version `pyproject.toml` pins) |
| `uv lock` | `uv.lock` (committed) in step with `pyproject.toml`'s dependencies, after a change to them |
| `uv audit --locked --preview-features audit-command --python-platform <linux, macos, windows>` | `uv.lock`'s packages, for each platform, against the known vulnerabilities (OSV); a finding fails, and so does a `uv.lock` out of step |
| `ty check --extra-search-path "$COMFYUI_DIR" --python-version 3.11` (and `3.14`) | typecheck, from a checkout named `bcnodes` (`pyproject.toml`, `[tool.ty.environment]`) |
| `PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit --testmon` | unit — affected: the tests a change can affect |
| `PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit` | unit — full: every test passes, 0 skipped |
| `COMFYUI_DIR=/path/to/ComfyUI python -m pytest tests/execution [file ...]` | execution: the real server, the prompts of the files named (all without a name); 0 skipped |
| `python tests/test_import_time.py` | the import-time gate |
| `pnpm install`, `pnpm exec playwright install --with-deps chromium` | the web tooling the lockfile pins (pnpm 12, Node 26) |
| `pnpm audit` | the lockfile's packages against the known vulnerabilities; a finding fails |
| `pnpm typecheck` | tsc, `strict`, on `src/` and on the UI tests |
| `pnpm lint` | oxlint, type-aware, on `src/` and `tests/`; a warning fails |
| `pnpm format` | oxfmt `--check` on `src/` and `tests/` |
| `pnpm build` | `src/` built into `web/js/`; the build is committed and CI fails when building it again changes `web/js/` |
| `pnpm test:ui [file ...]` | web/js on ComfyUI's real frontend in Playwright's Chromium, both renderers; starts its own ComfyUI on port 8190 with this checkout as its one pack (`tests/ui/server.ts`) |

A change runs the tests it can affect: the affected unit tests by `--testmon`, plus the execution
files of the nodes the change touches, by name (testmon cannot see the server process), the
import-time gate when it changes an import, an extension's UI tests when it changes `src/`, and
the lockfile's audit when it changes `uv.lock` or `pnpm-lock.yaml`. A docs-only change runs nothing. The full gate runs when `alpha` goes into `main` and wherever CI
runs it (`tests.yml`: a pull request to `main`, or on demand), never after every change.

## 7. Tool-specific entry files & commands

- `CLAUDE.md` → points here (Claude Code; ships by default). Any other tool gets its entry file
  once it is in use.

**Slash commands** are optional, **tool-specific** wrappers (Claude Code: `.claude/commands/`,
other tools: their own format) that user-trigger a ritual — e.g. `/wrap`, `/adr`, `/feature` —
usually mapping to a skill in `skills/`. They are **not** pre-generated: one is written when the
user asks for it, and dropped when the user says so.

## 8. Skills

Portable, tool-agnostic capabilities live in `skills/` (see `skills/README.md`).
Built-in general skills: `wrap-session`, `write-adr`, `review-own-diff`, `clean-code`,
`write-tests`, `ideate` (option space before big decisions), `ponytail` (minimal code — whenever
code is written). A project-specific skill is added like any other change: as a step of an agreed
plan (`skills/README.md`).

Skills are also **wired natively per tool in use** so descriptions load lazily instead of
depending on this section being read — pre-wired for Claude Code (§7), added on demand for any
other tool. Per-tool mechanism: `skills/README.md` §Wiring.

## 9. Agent orchestration

- **When to fan out:** broad read-only search / independent parallel subtasks. Independent work
  runs in parallel from the start, with one review, one pack-wide scan for the same cause and the
  tests the whole change affects at the end; small work is done directly. Every agent loads this
  file, so the cost grows with the number of agents.
- **Boundaries:** sub-agents obey the same rules (§3); results are merged by the lead agent, which
  owns the memory-bank update. Sub-agent definition files are tool-specific and generated on
  demand like slash commands (§7), never pre-generated.
