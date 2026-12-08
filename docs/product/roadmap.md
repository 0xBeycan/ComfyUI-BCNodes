# Roadmap

Open items only: a finished item is removed in the commit that finishes it
(git log keeps it). An item that has a spec links to it.

## Phase 1 — The next release

- The nodes run end to end on a GPU with real models, once, for this update: this
  pack's and ComfyUI-BCVideoNodes' nodes together, on a low-cost GPU, once ComfyUI-BCVideoNodes
  is ready, right before both releases. A few workflow tests: Krea 2 (int8 ConvRot and bf16)
  with Krea 2 Sampler's LoRAs, the LoRA merges against a full load, bypass, Patch Sage
  Attention, Kandinsky Image Upscale, BiRefNet. The maintainer's own workflows are not run.
- `install.py` and the registry's "no runtime package installation through subprocess" rule:
  asked of ComfyUI-Manager's maintainer in the re-review ping on Comfy-Org/ComfyUI-Manager#3277.
  `install.py` stays: ComfyUI-Manager runs it at install time, it installs one sha256-checked
  SageAttention wheel that matches the environment, with `--no-deps`, and never fails the install.
  Today ComfyUI-Manager shows the pack as "Conflicting" and the registry has its versions Flagged;
  the registry API gives the reasons with `include_status_reason=true`: 2.1.1
  `policy-v0.10: reflag-pending-review`, 2.1.0 `policy-v0.10: path-traversal`, 2.0.0
  `policy-v0.10: path-traversal, ssrf, credential-exfiltration`; none names `install.py`.
- The release from `main`, its notes covering what changes for users: the plain
  LoRA loaders' and Krea 2's merges with the #17690 fix, `.diff_m` keys reported, not applied
  ([ADR-0001](../architecture/adr/0001-no-non-leaf-lora-patch.md)), Patch Sage Attention's
  `triton_cache` in `TRITON_CACHE_DIR` when it is set, `requires-comfyui >=0.47.0`, a DoRA file
  an error in bypass mode. Quantized Lora Loader and Quantized Power Lora Loader are now Lora
  Loader (Unmerged) and Power Lora Loader (Unmerged), under new keys (`BC_UnmergedLoraLoader`,
  `BC_UnmergedPowerLoraLoader`) with no alias for the old ones (`BC_QuantizedLoraLoader`,
  `BC_QuantizedPowerLoraLoader`): a workflow saved with them shows them missing, and they are
  replaced by hand. The file paths a workflow or a request names stay inside their
  folders, as the file system resolves them:
  - Save Image With Caption writes only inside ComfyUI's output directory: an `output_folder`
    outside it no longer works.
  - PostFx LUT's `lut_path` reads only a `.cube` file inside `luts/`, ComfyUI's folders (its root,
    `input/`, `output/`, `temp/`, `user/`) or postfx's own themes: a path elsewhere no longer
    works. A `lut` value that is not in its list (a path that comes over a link through Any
    Switch) stops the node, naming the list. `lut_path` reads a link placed in `luts/` the same
    way the dropdown does, and the look keeps the path as typed (as in v2.1.1).
  - PostFx Apply refuses a look whose LUT file lies outside `luts/` (its listed files, links placed
    there included), ComfyUI's folders and postfx's own themes, a look given as a literal in an
    API prompt included; a LUT value that is not a path is refused too.
  - PostFx Theme, PostFx Apply (`theme`, `condition`) and PostFx Signature Sheet (`category`,
    `condition`): a linked value that is not in the widget's list stops the node, naming the
    list, before postfx loads or lists anything. A bare theme stem or short theme name that comes
    over a link is now refused; typed values were already refused by ComfyUI.
  - Qwen LM and LM Loader: a `lora` name the LoRA folders do not list (a linked `..` or absolute
    path) stops the run before any file is read.
  - Caption Audit stops on a caption that is a link to a file outside the folders it may read
    (ComfyUI's `temp/` is now one of them); Emulate lists a loader whose image or video lies
    outside ComfyUI's folders as not counted; a download whose `.part` or `.part.meta` is a link
    leading out of the model's folder stops.
  - Every path refusal (Emulate, Caption Audit's folder and caption links, PostFx LUT, Save Image's
    job files, Claude Chat sessions, Process Monitor files, the downloader's `.part` files, Social
    Media Export, Save Image With Caption) names the path as given and never shows where a link
    leads.
  - Windows: a UNC path on another share is refused without being opened, so ComfyUI no longer
    connects or signs in to that host.

  Also in the notes: Claude's growing image inputs keep each link on its socket after a reload
  (a gap closes by moving the links, not by renaming the slots); a workflow saved with an earlier
  version, a declared slot out of place, still loads with the link misplaced. An interrupted
  download resumes only when its `.part` comes with the record of its URL and file: one v2.1.1
  left is downloaded again from the start. `nvidia-ml-py` is a dependency now: the Process
  Monitor shows the GPU load and the card's VRAM as nvidia-smi sees it without an extra install.
  The Process Monitor's top bar also shows the CPU load and the GPU's power draw against the
  limit in force; a limit the host set below the card's default, or a card default below NVIDIA's
  figure, turns PM red. The GPU's tooltip names the card's edition and gives its clock, FP32 and
  bandwidth from the card, and NVIDIA's AI TOPS (`libs/gpu_specs.py`). Show RAM /
  VRAM / CPU / GPU settings hide a meter.
- The re-review ping on #3277, once this release and ComfyUI-BCVideoNodes' are out:
  ComfyUI-Manager installs each repo's `main`, so the fixes have to be there. The first two
  items, Save Image's and Save Image With Caption's paths, are fixed here; the third ships in
  ComfyUI-BCVideoNodes' release. The ping also links the packs' upstream fix,
  Comfy-Org/ComfyUI#16406 (WanAnimateToVideo's character mask rows).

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
- SeedVR2 on an RTX 5090, measured again (parked).
- A ComfyUI API for the packs' model caches, proposed upstream.
- The pack's model loaders on ComfyUI's memory management: today the model center holds each loader's model,
  released by the pack's own hook (`release_pack_models`, Process Monitor's full clear); each moves to core's
  `ModelPatcher` with an `ON_DETACH` callback (`CallbacksMP.ON_DETACH`) that drops its center entry, so `/free`
  and ComfyUI's RAM / VRAM management unload it. New loaders do so from the start (`docs/process/conventions.md`,
  Adding a model).
