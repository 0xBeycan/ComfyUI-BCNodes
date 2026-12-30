# ComfyUI-BCNodes

[![Release](https://img.shields.io/github/v/release/0xBeycan/ComfyUI-BCNodes?sort=semver)](https://github.com/0xBeycan/ComfyUI-BCNodes/releases)
[![Tests](https://github.com/0xBeycan/ComfyUI-BCNodes/actions/workflows/tests.yml/badge.svg)](https://github.com/0xBeycan/ComfyUI-BCNodes/actions/workflows/tests.yml)
[![Comfy Registry](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fapi.comfy.org%2Fnodes%2Fcomfyui-bcnodes&query=%24.downloads&label=Comfy%20Registry&suffix=%20installs&color=blue)](https://registry.comfy.org/publishers/beycanai/nodes/comfyui-bcnodes)
[![License](https://img.shields.io/github/license/0xBeycan/ComfyUI-BCNodes)](https://github.com/0xBeycan/ComfyUI-BCNodes/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2F0xBeycan%2FComfyUI-BCNodes%2Fmain%2Fpyproject.toml&query=%24.project%5B%27requires-python%27%5D&label=python&color=3776AB)](https://github.com/0xBeycan/ComfyUI-BCNodes/blob/main/pyproject.toml)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-tested%200.50.0-green)](https://github.com/comfyanonymous/ComfyUI)

[![Discord](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Finvites%2F9NN4MPxacZ%3Fwith_counts%3Dtrue&query=%24.approximate_member_count&logo=discord&logoColor=white&label=Discord&suffix=%20members&color=5865F2)](https://discord.com/invite/9NN4MPxacZ)
[![Civitai](https://img.shields.io/badge/Civitai-beycanai-1971C2)](https://civitai.com/user/beycanai)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-beycanai-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/beycanai)

Utility nodes for ComfyUI, mostly for image work: nodes that prepare, generate, refine, check and save images, and nodes that keep a workflow simple. Every node is built to be fast and light on RAM and VRAM. The nodes sit under `BCNodes/` in the node menu, and every registration key starts with `BC_`, so the pack installs next to other node packs without a clash.

For video work, see the sibling pack [ComfyUI-BCVideoNodes](https://github.com/0xBeycan/ComfyUI-BCVideoNodes).

## Install

- **ComfyUI-Manager**: search for *ComfyUI-BCNodes* and install, then restart ComfyUI.
- **Comfy Registry**: `comfy node install comfyui-bcnodes`.
- **git**: in `ComfyUI/custom_nodes/`, `git clone https://github.com/0xBeycan/ComfyUI-BCNodes`, then install its
  requirements into the Python ComfyUI runs on and restart ComfyUI:
  `uv pip install --python /path/to/comfyui/python -r ComfyUI-BCNodes/requirements.txt`
  (`--python`: ComfyUI's venv `python`, or the portable build's `python_embeded/python.exe`; left out
  with ComfyUI's venv active).

Needs ComfyUI 0.47.0 or later on Python 3.11 or later.

`requirements.txt` holds the five packages the pack uses that ComfyUI does not ship. Each one is imported only when a node uses it, so the pack loads without any of them:

| Package | Used by | Without it |
| --- | --- | --- |
| `opencv-python` | MaskGrow, Mask Fill Holes, Image Quality Gate, Pose Detection, PostFx Apply's mask | those nodes stop with Python's import error for `cv2` when run (the `opencv-python-headless` that `postfx` installs provides `cv2` too) |
| `anthropic` (Anthropic's official SDK) | Claude, Claude Chat | Claude stops with Python's import error when run; a Claude Chat message shows that error |
| [`postfx`](https://github.com/0xBeycan/postfx) | the five PostFx nodes | PostFx Apply, PostFx Theme and PostFx Signature Sheet are missing from the node list (the console logs why); PostFx Custom Look and PostFx LUT stop with an install message when run |
| [`caption-audit`](https://github.com/0xBeycan/caption-audit) | Caption Audit | Caption Audit draws an error card that names the package and returns `critical` 1 |
| `nvidia-ml-py` (NVIDIA's NVML binding) | the Process Monitor's GPU load and power meters, the card's VRAM as nvidia-smi sees it, its power limit and clock | no GPU load or power meter; on CUDA the card's VRAM comes from `cudaMemGetInfo` |

Optional packages, in no requirements file:

| Package | Enables | Without it |
| --- | --- | --- |
| SageAttention 2.2.x (the pack's `install.py` installs a prebuilt wheel when one matches; [install](docs/guide/model.md#install)) | Patch Sage Attention | Patch Sage Attention stops the workflow with the reason and the command that installs it |
| `sageattn3` | Patch Sage Attention's `sageattn3 (experimental)` mode | that mode stops the workflow with the reason |
| `nvidia-vfx` (with an NVIDIA RTX GPU) | Image Resize's `nvidia_rtx_vsr` | that method stops with an install message |
| `pillow-avif-plugin`, `pillow-jxl-plugin` | Save Image's `.avif` and `.jxl` | those extensions are not offered |
| [aria2](https://aria2.github.io/) (a program, not a Python package: `apt install aria2`, `brew install aria2`) | faster model downloads, over up to 8 connections per file | each file downloads over one connection |
| SesquiLSR (a custom node, in `custom_nodes`) | the Krea stage samplers' `sesquilsr_wan21` upscale | that method stops with an install message |

## Documentation

Each node has a section in the page of its menu category, under a heading with its registration key.

- [Logic](docs/guide/logic.md) — booleans, arithmetic, switches and the seed
- [Mask](docs/guide/mask.md) — mask checks, fill / grow / draw / blockify / repeat, BiRefNet background removal
- [Image](docs/guide/image.md) — scaling and resizing, image lists, depth maps, pose detection (ViTPose-H or Sapiens2), Kandinsky ImageSR upscaling, social media export, saving, skin texture, frequency merge
- [PostFx](docs/guide/postfx.md) — film-emulation looks: themes, custom looks, LUTs, signature sheets
- [Analysis](docs/guide/analysis.md) — the caption set audit and the image quality gate
- [Text](docs/guide/text.md) — prompt lists and showing text
- [LM](docs/guide/lm.md) — chat models through ComfyUI core: Qwen LM, LM Config, LM Loader, the models and their files, sampling, LoRAs, `models.yaml`; Claude through Anthropic's API with your own key: the request, images, refusals, Claude Config, and Claude Chat, the Claude tab in the left sidebar
- [PreFlight](docs/guide/preflight.md) — how Instagram, TikTok and X would likely treat an image or video before it is published: the observation sensor, the rules engine, reading a verdict, the feedback loop and calibration
- [Loaders](docs/guide/loaders.md) — LoRA loading (with the key fix for LoRAs core loads only in part), VAE loading per model (the Wan 2.1 upscale 2x VAE) and the model downloader
- [Latent](docs/guide/latent.md) — latent upscaling with a model (Wan 2.1 2x) for a second sampling pass
- [Model](docs/guide/model.md) — per-model patches: Patch Sage Attention (the modes, `qk_quant`, long sequences, the calls that run the original attention, `nan_guard`, `triton_cache`, the console, install, an A/B test), Detail Boost, Qwen Image Shift, Dual Sampling Shift, Krea 2 Shift, Krea 2 Projector Scale, DyPE Patcher and DyPE Config
- [Sampling](docs/guide/sampling.md) — Sampler Select: sampler and scheduler names for a preset switch; Dual Sampler: a two-pass hires fix for any model, an optional second model for the second pass, the upscale (latent, pixel or a blend of the two), DyPE on the second pass (Z-Image, Qwen-Image), the chain of core nodes it replaces
- [Krea 2](docs/guide/krea2.md) — the Krea stage samplers: two or three stages on two models (Raw and Turbo) handed off at a sigma, a resize between them, and the resolution selector; reference images for Krea 2 edit LoRAs trained with ai-toolkit (`kv_cache` included); Krea 2 control LoRAs (a depth map, an expanded input projection); Krea 2 Sampler: the whole generation in one node (depth or pose control, style reference, one encode, decode, DeGrid)
- [Detailer](docs/guide/detailer.md) — a mask region or every face sampled again at the model's size and pasted back: the crop, the sampling, ControlNet hints, the paste; the character and `model_no_lora`, the size gate, the face and eye passes
- [SeedVR2](docs/guide/seedvr2.md) — the downscale factor from the framing, the SeedVR2 input stage, streaming VAE encode / decode, the chunk size and the VAE tile for the card, temporal split / merge with full-length chunks, post-processing
- [Workflow](docs/guide/workflow.md) — image comparer, Anything Everywhere, group bypass, the conditioning pipe, Auto Bypass, and the Align buttons in the selection toolbox (not a node)
- [Unused outputs](docs/guide/unused-outputs.md) — a whole-batch image or mask output that nothing is connected to comes out empty, and its step does not run where it is a step of its own
- [Process Monitor](docs/guide/process-monitor.md) — not a node: RAM, VRAM, CPU and GPU (load, power against the host's limit) live in the top bar, an estimate before a run, per-node measurement, the report of a killed run, the full clear back to the startup memory, and the drop stale outputs setting

## Contributing

**Humans & agents start here.**

1. **[`AGENTS.md`](./AGENTS.md)** — the project's rules.

Everything else is read when a task needs it: [`docs/README.md`](./docs/README.md) maps it, the
repo map included (the commands and what the tests need:
[`docs/process/commands.md`](./docs/process/commands.md); the plan:
[`docs/product/roadmap.md`](./docs/product/roadmap.md); the recent work: `git log`). Pull requests
go to `alpha`.

The project's rules live in `AGENTS.md` — nothing is duplicated here, on purpose.

## Third-party code and license

MIT ([`LICENSE`](LICENSE)). These folders hold code from other projects and keep their own license:

- `models/birefnet/arch/` — the BiRefNet architecture and its Swin v1 backbone; MIT, notices in [`models/birefnet/arch/LICENSE`](models/birefnet/arch/LICENSE).
- `models/depth_anything_v2/arch/` — the Depth Anything V2 DPT head and its DINOv2 ViT-S backbone; Apache-2.0, notices and license text in [`models/depth_anything_v2/arch/LICENSE`](models/depth_anything_v2/arch/LICENSE).
- `models/wan_latent_upscale/arch/` — spacepxl's Wan 2.1 latent upscaler; MIT, in [`models/wan_latent_upscale/arch/LICENSE`](models/wan_latent_upscale/arch/LICENSE).
- `libs/pose/wan/` — Wan2.2's pose drawing and heatmap decoding (Alibaba Wan Team), through ComfyUI-BCVideoNodes; Apache-2.0, in [`libs/pose/wan/LICENSE`](libs/pose/wan/LICENSE), the changes listed in each file's header.
- `libs/dype/`, `models/z_image/dype/` and `models/qwen_image/dype/` — DyPE's rotary tables and the Z-Image and Qwen-Image embedders, derived from [ComfyUI-DyPE](https://github.com/wildminder/ComfyUI-DyPE) (wildminder); Apache-2.0, the license text and the list of changes in each folder's `LICENSE` and `NOTICE`.

Everything else in this pack is BCNodes' own code.

### Model weights

The weights are not part of the pack: the nodes download them on first use from the Hugging Face repositories below,
unchanged copies of their sources (or conversions, as each repository says), and each keeps its own license.

| Model | Node | Downloaded from | License |
|---|---|---|---|
| BiRefNet (10 checkpoints), Lucida | BiRefNet Remove Background | [beycanai/BiRefNet](https://huggingface.co/beycanai/BiRefNet) | MIT |
| Depth Anything V2 Small, Depth Anything 3 Small / Base / Mono-Large / Metric-Large | Depth Anything | [beycanai/Depth-Anything](https://huggingface.co/beycanai/Depth-Anything) | Apache-2.0 |
| Kandinsky ImageSR 2.0 and its VAE (the FLUX.1-schnell VAE) | Kandinsky Image Upscale | [beycanai/image-models](https://huggingface.co/beycanai/image-models) | MIT; the VAE Apache-2.0 |
| Krea 2 depth control LoRA, style reference LoRA | Krea 2 Control, Krea 2 Sampler | beycanai/image-models | Krea 2 Community License |
| Krea 2 pose control LoRA | Krea 2 Control, Krea 2 Sampler | beycanai/image-models | Apache-2.0 (its model card), trained on Krea 2 Turbo |
| YOLOv10x | Pose Detection (without `bboxes`) | [beycanai/utility-models](https://huggingface.co/beycanai/utility-models) | AGPL-3.0 |
| ViTPose-H wholebody | Pose Detection | beycanai/utility-models | Apache-2.0 |
| Sapiens2 pose (0.4b, 0.8b, 1b, 5b) | Pose Detection | [beycanai/sapiens2-convrot](https://huggingface.co/beycanai/sapiens2-convrot) | Sapiens2 License (Meta) |
| SAM 3.1 Multiplex | SAM 3 Detect, Face Detailer | beycanai/utility-models | SAM License (Meta) |
| Qwen3.5 4B / 9B, Qwen3-VL 8B, Qwen3.8 27B (and the abliterated 9B / 8B) | Qwen LM, LM Loader | [beycanai/Qwen-LM](https://huggingface.co/beycanai/Qwen-LM) | Apache-2.0 |

The Krea 2 Community License allows commercial use below USD 1,000,000 annual company revenue and requires content
filtering ([krea.ai/krea-2-licensing](https://krea.ai/krea-2-licensing)). YOLOv10x's AGPL-3.0 leaves running it
locally unaffected; offering a service over a network that runs it brings the license's network clause into play.
Krea 2 Edit Model Patch loads an edit LoRA the user picks: `krea2_identity_edit_v1_2` is under the Krea 2 Community
License, the V2 files (`krea2_identity_edit_v2`, `krea2_general_edit_v2`) are free for non-commercial use only.
The Krea stage samplers' `sesquilsr_wan21` method uses the weights the
[SesquiLSR](https://github.com/LoganBooker/SesquiLSR) custom node ships (MIT).

## Community

- [Discord](https://discord.com/invite/9NN4MPxacZ): questions, workflows and news.
- [Civitai](https://civitai.com/user/beycanai): workflows and models.
- [Hugging Face](https://huggingface.co/beycanai): the models the packs download.
- [Whop](https://whop.com/beycanai/)
