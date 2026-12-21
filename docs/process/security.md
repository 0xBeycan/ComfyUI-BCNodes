# Security

Security rules for every change.

## Secrets

- Committing a secret: `AGENTS.md`, NEVER. The pack's secrets (the
  downloader's tokens, Claude's Anthropic key) live in the token store in
  `libs/download.py`, on the server, never in source.
- **Never log a secret or PII** — no tokens, keys, full payloads; redact at the
  boundary.
- If a secret leaks, **tell the user at once**: the fix is to rotate it
  first, then scrub history. Both are the user's call — rotating acts on an
  outside service, and scrubbing pushed history needs a force-push, which
  the agent never does.

## Untrusted input

Any client that reaches ComfyUI can call the pack's routes, and a shared workflow or an API prompt
is a file from a stranger. So every request field, query value, header, frontend setting and node
input is untrusted, a dropdown value too: ComfyUI checks a dropdown value against its list only
when it is typed in, not when it comes over a link, and an API prompt can put a JSON literal on
any custom-type input.

- A value that reaches the file system stays, by `os.path.realpath` and `os.path.commonpath`,
  inside the folders it may use, links followed, before anything is read, written, renamed,
  deleted or listed. The check runs at the sink, on the same string the sink opens, with the
  helpers in `libs/files.py`. A relative path starts at ComfyUI's base directory (`comfy_path`),
  never at the server process's working directory, which `--base-directory` does not move. A
  folder outside comes only from a setting the machine's owner sets
  at startup (an environment variable), never from a workflow or a request. A refusal names the
  path as given, never where it resolves.
- A dropdown value that becomes a path, a file name or a loader's argument is checked against its
  list again where it is used.
- Every download goes through `download_file` in `libs/download.py`, which checks the host itself, so
  no caller can skip it: only `HOSTS`, and by redirect also `FILE_HOSTS`, compared on the parsed host
  name: the listed domain or a subdomain of it, never a substring or a prefix. A file whose content
  names further downloads (the LM catalog) is never downloaded. `install.py`, which runs outside
  ComfyUI, downloads only what a committed list names by commit and sha256. A token goes only
  to the host it belongs to and is dropped on a redirect to another host.
- Nothing a workflow or a request supplies is run, imported, unpickled or handed to a shell.
- Secrets stay on the server: no route or output returns them, and a check compares in constant
  time.
- Reads count as much as writes. A node that hands a file's content back out reads only `input/`,
  `output/` and `temp/` (`data_roots`), not the whole ComfyUI folder (`comfy_roots`). A fix for one finding sweeps the whole pack for every place of
  the same kind.

## Dependencies & supply chain

- **The lockfiles are committed** (`uv.lock`, `pnpm-lock.yaml`), and CI and
  contributors install from them, so the versions tested are the versions
  audited.
- **Pin / constrain versions;** review what a new dependency pulls in before
  adding it. Prefer fewer, well-maintained deps.
- **Vulnerability audit** (the audit commands in `commands.md`) runs when a
  lockfile changes and wherever the full gate runs; it is not part of the
  per-change gate. Update bots that open pull requests are added only when the
  user asks.
- **License check** — confirm new deps' licenses are compatible with the
  pack's MIT licence.

## Reporting a vulnerability

The reporting channel lives in the root `SECURITY.md`.

## Review

Security-sensitive changes (a route, a path or a download, input handling, a
new dependency, anything touching secrets) are named as such in the plan,
which then carries the spec-lane steps and an extra pass
(`skills/review-own-diff`).
