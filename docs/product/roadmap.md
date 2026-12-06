# Roadmap

Legend: `[ ]` todo · `[~]` in progress · `[x]` done

## Phase 0 — Foundation

- [x] Governance in place: rules, docs tree, memory bank, skills
- [x] The nodes released (v2.1.1), with their suite, the layer test and the import-time gate
- [x] The gate on ComfyUI 0.47.0 and Python 3.14: ruff, ty (3.10 and 3.14), pytest-testmon, and the
      full gate in CI on the published ComfyUI image (`.github/workflows/tests.yml` ↔ `AGENTS.md` §6)

## Phase 1 — The next release

- [ ] The nodes run end to end on a GPU with real models (Definition of Done, Release): Krea 2
      (int8 ConvRot and bf16) with Krea 2 Sampler's LoRAs, the LoRA merges against a full load,
      bypass, Patch Sage Attention, Kandinsky Image Upscale, BiRefNet, and the maintainer's own
      workflows on `alpha`.
- [x] `pipelines/claude/chat.py` stops importing `anthropic` (vendor isolation,
      `docs/architecture/overview.md`).
- [ ] `install.py` and the registry's "no runtime package installation through subprocess" rule:
      asked of ComfyUI-Manager's maintainer in the re-review ping on Comfy-Org/ComfyUI-Manager#3277.
      `install.py` stays: ComfyUI-Manager runs it at install time, it installs one sha256-checked
      SageAttention wheel that matches the environment, with `--no-deps`, and never fails the install.
- [ ] The release from `main`, its notes covering what changes for users: the plain
      LoRA loaders' and Krea 2's merges with the #17690 fix, `.diff_m` keys reported, not applied
      ([ADR-0001](../architecture/adr/0001-no-non-leaf-lora-patch.md)), Patch Sage Attention's
      `triton_cache` in `TRITON_CACHE_DIR` when it is set, `requires-comfyui >=0.47.0`, a DoRA file
      an error in bypass mode.
- [ ] The re-review ping on #3277, once this release and ComfyUI-BCVideoNodes' are out:
      ComfyUI-Manager installs each repo's `main`, so the fixes have to be there. The first two
      items, Save Image's and Save Image With Caption's paths, are fixed here; the third ships in
      ComfyUI-BCVideoNodes' release.

## Phase 2 — Features

- [ ] The time the Process Monitor measures for a node, shown on the node after a run (ms / s /
      min), beside its BC badge.
- [ ] The pack's own `torch.compile` node: works with dynamic VRAM, finds a compile cache warmed for
      the GPU, keeps int8 ConvRot weights intact (core's TorchCompileModel turns dynamic VRAM off).
      Its spec first.
- [ ] Upstream pull requests for three ComfyUI frontend bugs, each after a look at why the code
      does it and at Comfy-Org's pull request practice: a bypassed nested subgraph's output nodes
      reach the prompt; a PrimitiveNode links to an input without a widget and warns on every
      prompt; a subgraph input dragged from its empty slot onto a wildcard socket stays `*`.

## Later

- SeedVR2 on an RTX 5090, measured again (parked).
- A ComfyUI API for the packs' model caches, proposed upstream.

---

> **Continuous (every phase):** pick a lane (`docs/process/workflow.md`) · obey
> the shared invariants · record decisions (ADR when an alternative was
> rejected) · DoD gate · update the memory bank every session.
