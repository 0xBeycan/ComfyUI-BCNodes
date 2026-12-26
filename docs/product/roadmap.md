# Roadmap

Open items only: a finished item is removed in the commit that finishes it
(git log keeps it). An item that has a spec links to it.

## Features

- The pack's own `torch.compile` node: works with dynamic VRAM, finds a compile cache warmed for
  the GPU, keeps int8 ConvRot weights intact (core's TorchCompileModel turns dynamic VRAM off).
  Its spec first.

## Later

- The V3 node API, once ComfyUI ships `comfy_api.v0_0_3` (notes: `docs/product/v3.md`).
