# Roadmap

Open items only: a finished item is removed in the commit that finishes it
(git log keeps it). An item that has a spec links to it.

## Phase 2 — Features

- The time the Process Monitor measures for a node, shown on the node after a run (ms / s /
  min), beside its BC badge.
- The pack's own `torch.compile` node: works with dynamic VRAM, finds a compile cache warmed for
  the GPU, keeps int8 ConvRot weights intact (core's TorchCompileModel turns dynamic VRAM off).
  Its spec first.
- Upstream pull requests for three ComfyUI frontend bugs, each after a look at why the code
  does it and at Comfy-Org's pull request practice: a bypassed nested subgraph's output nodes
  reach the prompt; a PrimitiveNode links to an input without a widget and warns on every
  prompt; a subgraph input dragged from its empty slot onto a wildcard socket stays `*`.

## Later

- The V3 node API, once ComfyUI ships `comfy_api.v0_0_3` (notes: `docs/product/v3.md`).
- The pack's model loaders on ComfyUI's memory management: today the model center holds each loader's model,
  released by the pack's own hook (`release_pack_models`, Process Monitor's full clear); each moves to core's
  `ModelPatcher` with an `ON_DETACH` callback (`CallbacksMP.ON_DETACH`) that drops its center entry, so `/free`
  and ComfyUI's RAM / VRAM management unload it. New loaders do so from the start (`docs/process/conventions.md`,
  Adding a model).
