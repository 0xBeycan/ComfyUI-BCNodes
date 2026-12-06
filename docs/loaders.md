# Loaders

## `BC_PowerLoraLoader` — Power Lora Loader

`model` (`MODEL`) + LoRA rows → `MODEL`. No `CLIP` in or out: each LoRA is applied to the model only, as ComfyUI's own loader applies it with no CLIP (`load_lora_for_models(model, None, …)`: its key map, `load_lora` and `add_patches`), which is what you want for models that do not take a CLIP LoRA anyway, and merged as [Lora Loader (Key Fix)](#bc_loraloaderkeyfix--lora-loader-key-fix) merges it in every load mode. Every row goes onto one copy of the model, in row order, the same patches a chain of loaders gives; the output is one copy below the model connected, so ComfyUI keeps track of it when a sampling of it is interrupted.

Each row is one line on the node: a toggle dot, the LoRA file (click to pick from `models/loras` — the list has a filter box; it is read when first needed and again on ComfyUI's Refresh (R), so a LoRA added after the page loaded shows after a refresh), and one strength (`◀ ▶` steps by 0.05, click the number to type). `➕ Add LoRA` appends a row; a right click on a row opens its menu: *Toggle On/Off*, *Move Up*, *Move Down*, *Remove*. The node's own menu holds the same menu per row (*LoRA N: file*), which is where it is in the Vue node renderer. Rows are saved with the workflow as `{on, lora, strength}` and reach the backend as `lora_N` in row order; a row that is off, at strength 0, or with no LoRA picked is skipped. A row whose LoRA file is not in `models/loras` stops the node with an error naming it, and so does a LoRA none of whose keys the model takes (a LoRA for another model): applied, either would change nothing. A LoRA some of whose keys the model does not take is applied, with the console warning below. A row's saved LoRA that is no longer at its path is looked up by its name without the extension or below a subfolder: one such file is used, with a console line naming it; several stop the node with an error listing them. With nothing linked to `model`, or a node before it that gave none, the node stops with an error (`the model input got no MODEL: it is not connected, or the node feeding it gave none`), rows on or not: it runs only when its output is used, and an empty output would fail the next node.

Each row goes through the key fix of [Lora Loader (Key Fix)](#bc_loraloaderkeyfix--lora-loader-key-fix): the keys ComfyUI's own loader would leave out are renamed first, and a LoRA it already loads whole reaches it unchanged. A row gets that node's console line (with `Power Lora Loader` and the row's LoRA) only when a key was renamed or still matches no module of the model; unlike that node, no LoRA metadata is attached to the model, as before.

## `BC_QuantizedPowerLoraLoader` — Quantized Power Lora Loader

Power Lora Loader for quantized models: the same rows, the same menus and the same `{on, lora, strength}` rows in the workflow, all on one copy of the model as there, but each row's LoRA is applied as [Quantized Lora Loader](#bc_quantizedloraloader--quantized-lora-loader) applies its LoRA, beside the weights instead of merged into them. The rows' LoRAs may share a layer (two character LoRAs on the same `attention.qkv`, say); each adds its own part.

Each row goes through the key fix too. A row gets console lines (named `Quantized Power Lora Loader`) only when a key was renamed, matches no module, is merged or is applied neither way; a DoRA file stops the node with an error; no LoRA metadata is attached to the model. Nothing linked to `model` stops it as it stops Power Lora Loader.

## `BC_LoraLoaderKeyFix` — Lora Loader (Key Fix)

`model` (`MODEL`) + `lora_name` (a file in `models/loras`) + `strength` → `MODEL`. No `CLIP`: the LoRA is applied to the model only, as ComfyUI's own loader applies it with no CLIP (`load_lora_for_models(model, None, …)`: its key map, `load_lora` and `add_patches` on a copy of the model), so the node chains like *LoraLoaderModelOnly*. Strength 0 returns the model untouched; no `MODEL` on its input (the node before it gave none) stops it with an error, as in every LoRA loader of the pack.

ComfyUI's loader applies a LoRA tensor only when its key names a module it maps for the model; any other key is left out, with a `lora key not loaded` line in the console and nothing else. Three kinds of LoRA lose tensors that way, and this node renames their keys before it hands the LoRA to ComfyUI:

| Key in the file | Renamed to | Where it comes from |
| --- | --- | --- |
| `<block>.diff_m` | `<block>.modulation.diff` | lightx2v's Wan 2.2 distill LoRAs keep each block's (and the head's) modulation difference under this name; ComfyUI's loader takes one only as `.modulation.diff` (ComfyUI 0.47.0's model load then leaves it out: below) |
| `blocks.N.<module>.lora_A.default.weight`, no prefix | `diffusion_model.blocks.N.<module>.…` | PEFT files saved outside ComfyUI (DiffSynth's, e.g. the official SVI 2.0 files): ComfyUI maps no key of a Wan model without the `diffusion_model.` prefix, so none of their tensors loads |
| `base_model.model.<module>.lora_A.weight` | `diffusion_model.<module>.…` (or `<module>.…` when ComfyUI maps that name as it is) | PEFT files that keep PEFT's own `base_model.model.` prefix on the model's module names (fal's Krea 2 trainer): ComfyUI maps that prefix for a few models only, not for Krea 2, so none of their tensors loads |

A key ComfyUI already maps is never touched, and a key is renamed only when ComfyUI maps the new name and no other tensor of the file holds it. The LoRA goes through ComfyUI's own format conversion first, so the renames see the keys its loader sees.

The patches are merged as ComfyUI merges them with the model fully loaded, in every load mode, where ComfyUI 0.47.0's own merge falls short (every merge of the pack works so: both Power Lora Loaders' merged patches, Scheduled Lora Loader at a constant strength, Krea 2 Control and Krea 2 Sampler): under dynamic VRAM (ComfyUI's default) and low-VRAM loading, ComfyUI adds each LoRA to a weight in the layer's compute precision (bfloat16 for most models) as the layer runs, so a LoRA's change below half a bfloat16 step rounds away and several LoRAs on one weight are each rounded on their own (ComfyUI issue #17690). Here a weight's LoRAs are summed in ComfyUI's LoRA precision (float16 or float32, as a full load sums them) and rounded once; on a float8 or quantized model stochastically, so ComfyUI's requantization keeps the change on average. Where ComfyUI already patches in that precision (a full load, or a later ComfyUI that fixes #17690) the merge is ComfyUI's own, never applied twice.

A patch on a parameter of a module that holds other layers (Wan's `blocks.N.modulation` and `head.modulation`, where the renamed `.diff_m` differences go) is taken by ComfyUI 0.47.0's LoRA loader and left out when the model loads, in every load mode (ComfyUI issue #18184; ComfyUI PR #18193 would apply it). The pack does not apply it either: lightx2v reports that its `.diff_m` differences have basically no effect on output. The rename stays, so a ComfyUI that applies such patches applies these, once. One console line per LoRA counts them and names the first five, e.g. `my_lora.safetensors: 41 patches on parameters of modules with child layers (diffusion_model.blocks.0.modulation, …): ComfyUI 0.47.0 leaves them out (core PR #18193 would apply them; lightx2v reports its .diff_m ones have basically no effect on output)`.

Each run prints one console line: the keys, the renames per kind and the keys that still match no module of the model, e.g. `my_lora.safetensors: 1500 keys, 41 renamed (41 .diff_m -> .modulation.diff, 0 given the diffusion_model. prefix), 0 match no module of this model`. When some keys match no module (the image branch of a Wan 2.1 I2V LoRA on Wan 2.2, a LoRA's text-encoder keys) the line is a warning naming the first five, and ComfyUI's own `lora key not loaded` lines name each one. When none does (a LoRA made for another model) the node stops with an error naming the LoRA: it would change nothing. The same holds for every LoRA loader of the pack (Quantized Lora Loader, both Power Lora Loaders); a LoRA file that is not in `models/loras` is an error in each of them. A key of a mapped module in a format ComfyUI does not read counts as matched; ComfyUI's line names it.

## `BC_QuantizedLoraLoader` — Quantized Lora Loader

`model` (`MODEL`) + `lora_name` (a file in `models/loras`) + `strength` (default 1.0) → `MODEL`. The widgets and the key fix are [Lora Loader (Key Fix)](#bc_loraloaderkeyfix--lora-loader-key-fix)'s; the LoRA is applied in bypass mode: each LoRA module runs beside its layer and its output is added to the layer's output. The layer's weight is never changed. Strength 0 returns the model untouched; no `MODEL` on its input stops it with an error. Meant for quantized models (NVFP4, MXFP8, INT8, FP8); on a bf16 model it gives the merged LoRA's result too.

Why: ComfyUI's own loader merges a LoRA into the weights. On a quantized weight it dequantizes the weight, adds the LoRA's difference and quantizes the sum again with stochastic rounding. That keeps the difference on average, but each value either stays where it was or moves by a whole step of the format's grid. On a coarse grid (NVFP4: 8 magnitudes per block of 16 values) a LoRA's difference is often a fraction of a step, and the merge then adds rounding noise larger than the LoRA itself. In bypass mode the quantized layer runs as it is and the LoRA runs next to it in the activations' precision.

What it does that ComfyUI's *Load LoRA (Bypass)* (0.44.0) does not:

| | ComfyUI's bypass loader | Quantized Lora Loader |
| --- | --- | --- |
| A key on a slice of a fused layer: Z-Image's `to_q` / `to_k` / `to_v` on `attention.qkv`, a diffusers-named Flux LoRA's q / k / v | left out (`Adapter key not in model state_dict`) | adds to its own slice of the layer's output |
| Several LoRA modules on one layer | one per layer: q, k and v replace each other | any number |
| Two loaders chained | the second replaces the first | both apply; the first loader's output keeps its own LoRA only |
| LoRA weights on the GPU | kept while the model lives in the cache, loaded or not | only while the model is loaded |

A patch that is not a LoRA module runs beside its layer too when the layer is a Linear or a conv (its `.diff`, its bias difference: one more matmul, or the bias added), so a quantized weight is not requantized with it either. Any other patch (a norm's `.diff`, a `set` weight) is merged as [Lora Loader (Key Fix)](#bc_loraloaderkeyfix--lora-loader-key-fix) merges it. So is lightx2v's `.diff_m` after the key fix, which ComfyUI 0.47.0's load then leaves out, as it does there.

Each run prints, after the key fix's line, one more: `my_lora.safetensors: 240 patches beside their layers (90 on a slice of a fused weight), 2 merged (not on a Linear or conv layer): <the first five merged>`. Keys applied neither way make it a warning naming the first five. A DoRA LoRA (`.dora_scale` keys) stops the node with an error before anything is applied: bypass mode has no weight to take DoRA's magnitude from. Load it with a loader that merges it (Lora Loader (Key Fix), Power Lora Loader, Scheduled Lora Loader at a constant strength).

Cost: each adapted layer runs two extra small matmuls per model call (the LoRA's down and up projections). The LoRA's weights sit on the GPU while the model is loaded, outside ComfyUI's memory estimate.

Do not chain it with ComfyUI's *Load LoRA (Bypass)* on one model: ComfyUI ejects the two in the order it injected them, which leaves a layer both touch with a stale forward (an error on the next run).

## `BC_ScheduledLoraLoader` — Scheduled Lora Loader

`model` (`MODEL`) + `lora_name` (a file in `models/loras`) + `strength_early`, `strength_mid`, `strength_late` (default 1.0 each, -10 to 10) + `uncond_factor` (default 1.0, -2 to 2) + `sigma_early_end` (default 0.85) + `sigma_late_start` (default 0.35) + `blend` (default 0.05, 0 to 0.2) + `block_weights` (default empty) → `MODEL`. Ported from ComfyUI-ZQX's Scheduled LoRA (Bypass).

The LoRA's strength follows the sampler's noise level: `strength_early` while sigma is at or above `sigma_early_end` (the first steps: layout, pose), `strength_late` at or below `sigma_late_start` (the last steps: texture, detail), `strength_mid` between. `sigma_early_end` must be above `sigma_late_start`. With `blend` above 0 each boundary gets a linear ramp `blend` wide, centred on it (the mean of the two phases at the boundary), narrowed so the two ramps never overlap or leave [0, 1]; 0 gives hard switches. The phases are set in sigma, not in a share of the steps: an img2img pass that starts at sigma 0.55 never runs a phase set above it. For a flow model (Qwen-Image, Z-Image, Krea 2, Wan) sigma is the flow time, 1 at pure noise and 0 at the image.

It runs on [Quantized Lora Loader](#bc_quantizedloraloader--quantized-lora-loader)'s engine: the LoRA modules beside their layers, the layers' weights never changed, the strength set again for every model call. So the strength changes inside one sampler run, with no re-patching and no second model load, and a quantized weight keeps its values. The key fix and the errors are every loader's (a file not in `models/loras`, a LoRA the model takes no key of, no `MODEL` on its input, a DoRA file beside the weights). A scheduled LoRA's `.diff` on a Linear or conv weight and its bias differences run beside their layers too; a patch that cannot (a norm's `.diff`, a `set` patch) stops the node with an error naming the key, and so does a LoRA module type that is not purely additive (one with an output transform or a forward of its own): load such a LoRA with a constant strength. In a model call where the strength is 0 the LoRA does no work.

A constant strength (the three equal, `block_weights` empty, `uncond_factor` 1) is merged into the weights as [Lora Loader (Key Fix)](#bc_loraloaderkeyfix--lora-loader-key-fix) does (no metadata attached). All three at 0 return the model untouched and read no file. Equal strengths with an `uncond_factor` or block weights run beside the weights at that strength.

`uncond_factor` multiplies the strength on the uncond half of a CFG call only (a first-order, weight-space form of LoRAtorio's CFG re-centring, arXiv 2508.11624, sec. 2.2). It does nothing at cfg 1, where ComfyUI runs no uncond pass.

`block_weights` gives the LoRA a multiplier per block, e.g. `0-19:1, 20-59:0.3, other:1, refiner:1`: a numbered block range, or a group (`other`: every layer outside the numbered blocks; `refiner`: Z-Image's noise / context / siglip refiners; `block`: the numbered blocks no range names). Any other group name (a misspelt `refiners`, say) is an error. A later entry overrides an earlier one; a layer not named gets 1. Numbered blocks are known for Qwen-Image (`transformer_blocks.N`), Z-Image (`layers.N`), Krea 2 and Wan (`blocks.N`); numbered entries on a model with none of these are an error.

The console shows the schedule twice. At load: `my_lora.safetensors: early 1 (sigma >= 0.85), mid 0.6, late 0.3 (sigma <= 0.35), blend 0.05`. At the first model call of each sampler run, the strength at each step with the step's sigma: `my_lora.safetensors: strength at steps 1-8 (sigma 1, 0.948, 0.885, ...): 1, 1, 0.8, ...`, which shows where the boundaries fall in that schedule.

Cost: [Quantized Lora Loader](#bc_quantizedloraloader--quantized-lora-loader)'s (two small extra matmuls per adapted layer and model call, the LoRA's weights on the GPU while the model is loaded), plus one matmul for each `.diff` on a weight.

## `BC_ScheduledLoraStack` — Scheduled Lora Stack

`model` (`MODEL`) + four slots (`lora_N`, default `None`; `strength_early_N`, `strength_mid_N`, `strength_late_N`, default 1.0; `uncond_factor_N`, default 1.0) + `sigma_early_end`, `sigma_late_start`, `blend` and `block_weights`, shared by the slots → `MODEL`. Each slot's LoRA as [Scheduled Lora Loader](#bc_scheduledloraloader--scheduled-lora-loader) applies it, all on one copy of the model, in slot order. A slot set to `None` or with its three strengths at 0 is skipped; with none used the model comes out untouched.

## `BC_VAELoader` — VAE Loader

`model` + `vae_name` (a file in `models/vae`) → `VAE`. The file is loaded through ComfyUI's own VAE class, as *Load VAE* loads it, and `model` decides what the model's special VAEs get on top. The output goes to ComfyUI's own *VAE Decode*, *VAE Decode (Tiled)* and *VAE Encode*.

| `model` | Files | What it adds |
| --- | --- | --- |
| Wan 2.1 | VAEs of the Wan 2.1 latent space: Wan 2.1, Wan 2.2 T2V / I2V A14B (they ship the Wan 2.1 VAE), Qwen-Image | A decoder that packs a larger image into its channels decodes at that size: the Wan 2.1 upscale 2x VAE ([spacepxl/Wan2.1-VAE-upscale2x](https://huggingface.co/spacepxl/Wan2.1-VAE-upscale2x), or [`qwen_image_vae_wan2.1_2x.safetensors`](https://huggingface.co/beycanai/image-models/blob/main/vae/qwen_image_vae_wan2.1_2x.safetensors) from beycanai/image-models) gives 12 channels, unpacked into a 2x image (4 channels per 2 × 2 block of pixels, as its model card does) |

A plain VAE of the model comes out exactly as *Load VAE* gives it. A packed decoder works with every decode path: *VAE Decode*, *VAE Decode (Tiled)* and the tiled decode ComfyUI falls back to when memory runs out; encoding is unchanged (the encoder is the plain one). *Load VAE* itself hands the 12 channels on as they are, which no image node can use.

One console line when the file needed anything, e.g. `upscale.safetensors: the decoder packs a 2x image into 12 channels: it decodes at 2x`. A file of another model stops the run with an error naming it (`ae.safetensors is not a Wan 2.1 VAE (...)`); the Wan 2.2 TI2V-5B VAE is another model (48 latent channels). The 2x VAE is trained on single images only.

## `BC_AutoModelDownloader` — Auto Model Downloader

One line per model: a URL, a directory under `ComfyUI/models` and two switches, *HF token needed?* and *Civitai token needed?*. `Add line` adds a line, `Remove last line` drops the last one. Two boxes at the top take a Hugging Face token and a Civitai token.

| Field | Example | Meaning |
| --- | --- | --- |
| `model_N` | `https://huggingface.co/owner/repo/resolve/main/model.safetensors` | Direct download URL, from `huggingface.co` or `civitai.com` (or their subdomains) only — a shared workflow carries its URLs, so any other host is refused. Hugging Face `blob/` links are rewritten to `resolve/`. |
| `dir_N` | `diffusion_models` or `sam3/nested` | Directory under `models/`; created if missing. Write `dir/name.safetensors` to save the file under another name. A directory that resolves to the `models/` root (a file name alone, `./name.safetensors`, `.`, `loras/..`) is an error: in the `models/` root no loader would list the file. |
| `hf_N`, `civitai_N` | `HF token needed?`, `Civitai token needed?` | Mark files that need a token: gated Hugging Face repos, Civitai downloads. |
| `HF token`, `Civitai token` | — | Paste, press enter. Saved on the server (`user/BCNodes/downloader_tokens.json`, mode 600 from its creation, written whole or not at all), never into the workflow, never shown again — the box reads `(saved)`. An empty value clears it. The same file holds the [Claude](lm.md#api-key) node's Anthropic key, which no download gets. A token file that cannot be read (cut while written, edited by hand) is named once in the console, and no token is sent until it is fixed; saving a token then fails with that message instead of overwriting it, which would lose the other tokens: fix or delete the file. |

The file name comes from the URL; when the URL has none (Civitai-style links) write it after the directory.

The fields above are the frontend's. The node's one input is `entries`, a hidden `STRING` widget that holds the lines as a JSON list; it is what the workflow saves and what a prompt sent through the API carries:

```json
[{"url": "https://huggingface.co/owner/repo/resolve/main/model.safetensors", "dir": "diffusion_models", "hf": false, "civitai": false}]
```

`hf` and `civitai` mark the token a line needs; an older line's single `token` flag counts as the token of its URL's host. A line with neither `url` nor `dir` is skipped.

What happens:

- **First open.** When a workflow with this node is opened and some of its models are missing, one dialog lists them with a `Download` / `Not now` choice. Files marked as needing a token are tagged, and the dialog shows the token boxes with the files each one is needed for; a download does not start while a required token is missing. `Download` runs the downloads with a progress bar per file. The answer is remembered on the server (`user/BCNodes/downloader_seen.json`, keyed by the model list), so it is asked once per list, on any browser or URL. Nothing is asked when every file is already there.
- **On the node.** The button reads `Download all models`, `Download missing models (n)` or `All models downloaded`; the status row names the missing files, or the token that is still needed (`needs Civitai token: x.safetensors`) — the button stays disabled until it is entered. A download started from the button reports to the browser console and to the status row, and ends with a small done dialog.
- **When queued.** The node is an output node: running the workflow — from the UI or through the API with no browser — downloads whatever is still missing before finishing, and fails with a clear message if a required token is not stored. Cancel stops its download; the next run resumes it. A file the `Download` job is fetching at that moment is not fetched twice: the node waits for the job (a console line says so) and goes on with the file in place. The same holds for the pack's nodes that download their own model on first use (SAM 3, BiRefNet, Depth Anything, the Krea 2 LoRAs, the LM weights, …): one file is written by one download at a time, and the others wait for it.

Downloads stream to `name.part` and are renamed when complete; beside the `.part`, `name.part.meta` records the URL and the server's validator (ETag, else Last-Modified). An interrupted download resumes only while that still fits: the range is asked with `If-Range`, so a file changed upstream comes whole. A `.part` from another URL, of a changed file, longer than the file, or answered with a range that starts elsewhere is downloaded again from the start, with a console line; it never becomes a model file. A `.part` without its record (left by a pack version before the record, or whose record could not be written) is resumed unchecked, with a console line saying so: only a range answered from another byte or a 416 of another size starts it over, so a file changed upstream can be spliced; delete the `.part` to download it from the start. A `.part` or `.part.meta` that is a link leading out of the model's folder stops the download, naming it, before anything is fetched, read or written: remove the link and download again. The Hugging Face token is sent as a bearer header to huggingface.co, the Civitai token is appended to civitai.com links as `token=`, unless the link already carries one. A stored token is sent over https only: an `http://` link that would carry it is upgraded to `https://`. The `Authorization` header is dropped on a redirect to another host (huggingface.co hands file bodies to a CDN through signed links). A response that is a web page instead of a file stops the download with `login or consent required?`.
