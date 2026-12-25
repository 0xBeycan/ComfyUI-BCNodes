# Sampling

## `BC_DualSampler` — Dual Sampler

`model` (`MODEL`) + `positive`, `negative` + `latent_image` + `vae` + `seed` + the two passes' settings + the upscale's + `second_seed` + `dype` + optional `model_2` (`MODEL`), `dype_config`, `dype_auto_scale` → `first_image`, `second_image` (`IMAGE`) + `latent` (the second pass's `LATENT`): a two-pass hires fix in one node, for any model. DyPE takes Z-Image and Qwen-Image (2512); for another model set `dype` to `disable`. The defaults are Z-Image Turbo's.

### What it runs

1. DyPE first, before any sampling: DyPE (DyPE Patcher's code, [docs](model.md#bc_dypepatcher--dype-patcher)) goes on a clone of the second pass's model (`model_2`, or `model` when `model_2` is not linked), in the `dype` mode, with `dype_config`'s values. `dype` modes: `auto` (default) is `enable` when `scale_by` is over `dype_auto_scale` (default 1.25: Z-Image Turbo's 1.25x second pass stays clean without DyPE, a 1.5x one repeats, a square one too) and `disable` at or below it; `enable` is DyPE for a second latent larger than the model's `base_resolution`, as DyPE Patcher; `disable` is the model as it is. DyPE's its start sigma is the sigma of the second pass's first model call, read by DyPE in the run: the schedule as that pass gets it, after any shift the model's wrappers apply per run (Qwen Image Shift's dynamic shift from the second pass's latent size, with its refine-pass rule, and its `shift_terminal` stretch). A start sigma taken from the schedule before the run would miss what those wrappers apply: in Qwen Image Shift's dynamic mode the model is at shift 1 outside a run. A model DyPE does not take (with `dype` on `enable`, or `auto` resolving to it), or a DyPE Config of another model, stops the run here, before the first pass. At `denoise_2` 0 no DyPE is put on (no second pass runs).
2. The first pass: ComfyUI's KSampler with `model`, `seed`, `steps_1`, `cfg_1`, `sampler_1`, `scheduler_1`, always at denoise 1.0.
3. The upscale to the first latent's size × `scale_by`, each side rounded to the nearest multiple of 16 px (8 px VAE cells × Z-Image's and Qwen-Image's 2 × 2 patches; 1024 × 1536 × 2.0 = 2048 × 3072; one cell for a VAE of 16 px or more):
   - the latent way: ComfyUI's *Upscale Latent By* with `upscale_method` (no crop);
   - the pixel way: the first latent decoded, the image resized to the same size with `pixel_upscale_method` (`lanczos`, as ComfyUI's: PIL on 8 bits; or `bicubic`) and encoded with `vae`;
   - `blend_factor`, the pixel way's weight, mixes them as ComfyUI's *Latent Blend* mixes samples1 (pixel) and samples2 (latent): pixel × b + latent × (1 − b). At 0 only the latent way runs (no decode, no encode); at 1 only the pixel way. The other fields of the latent (batch index, noise mask) are kept. Qwen-Image's latent, with its frame axis (16 channels × 1 frame), goes through both ways and the blend as it is; its pixel way encodes each image of a batch on its own, since ComfyUI's VAE Encode with Qwen-Image's VAE takes an image batch for the frames of one video (one latent for the whole batch).
4. The second pass: KSampler with the DyPE clone of `model_2` (of `model` when `model_2` is not linked), at `denoise_2` ([below](#where-the-second-pass-starts)), the seed itself (`second_seed` fixed) or the next one (increment; after the last seed, 0). A ControlNet in the conditioning takes DyPE's positions in this pass too. At `denoise_2` 0 the pass does not sample.
5. The decodes: ComfyUI's VAE Decode of each pass's latent, for the outputs that are linked. The pixel way's decode is also `first_image` (one decode). Without the pixel way both decodes run after the second pass, so the VAE is loaded once.

`model` runs both passes when `model_2` is not linked, with every patch on it (a ControlNet model patch included). `model_2` gives the second pass a model of its own: another LoRA, another patch, or `model` without the first pass's ControlNet model patch. The shift is each model's own (ModelSamplingAuraFlow or the model's default); the node never changes it. To give the second pass a shift of its own, link `model_2` with that shift, or put [Dual Sampling Shift](model.md#bc_dualsamplingshift--dual-sampling-shift) (`BC_DualSamplingShift`) on `model` and leave `model_2` unlinked: a run from full noise (the first pass, at denoise 1.0) samples at its `shift_1`, a run that adds new noise below full noise (the second pass, at a `denoise_2` under 1) at its `shift_2`.

### Where the second pass starts

ComfyUI's denoise is no noise amount. KSampler runs int(steps / denoise) steps and keeps the last steps + 1 sigmas, so the sigma a denoise starts at depends on the scheduler, the shift and the steps. Measured with ComfyUI's own schedules: Z-Image Turbo (shift 3, `beta`, 9 steps) starts at sigma 0.69 at denoise 0.45 and at 0.20 at denoise 0.15; Qwen-Image under Qwen Image Shift's dynamic shift of a 1280 × 1920 second latent (2.64), `beta`, 40 steps, at 0.67 at denoise 0.45. The second pass runs at `denoise_2` as KSampler does.

### Defaults

Both passes 9 steps, cfg 1.0, `dpmpp_sde`, `beta`; `denoise_2` 0.45; `bislerp` × 2.0; `blend_factor` 0.5, `lanczos`; `second_seed` increment; `dype` auto, `dype_auto_scale` 1.25 (DyPE on for `scale_by` over 1.25). `dype_auto_scale` is an optional input, so a prompt saved before it was added runs with this value.

### Against the chain it replaces

At `blend_factor` 0 the node gives what this chain of core nodes gives, bit for bit: KSampler (`model`, denoise 1.0) → Upscale Latent By → KSampler (DyPE Patcher on the second pass's model with `dype_start_sigma` set to the second pass's first sigma, seed + 1) → VAE Decode for each pass. At 1 the upscale is VAE Decode → Upscale Image (lanczos) → VAE Encode, between them Latent Blend of the two. `tests/unit/nodes/test_node_dype_runtime.py` checks all three on a tiny Z-Image and a tiny Qwen-Image.

A VAE whose latent does not match the model's (another channel count, size or batch) stops the run with an error when the pixel way runs.

### First pass reuse

ComfyUI re-runs the whole node when any widget changes, so the node keeps its last first pass and the decode of it and reuses each while the inputs that decide it are unchanged, with a log line (`Dual Sampler: first pass reused (inputs unchanged)`, and `... first pass decode reused ...`). The upscale, the second pass and the second decode run on every run. The outputs are a fresh run's.

| Step | Run again when one of these changes |
|---|---|
| first pass | `model`, `positive`, `negative`, `latent_image`, `seed`, `steps_1`, `cfg_1`, `sampler_1`, `scheduler_1` |
| its decode (the pixel way, `blend_factor` over 0, or `first_image` linked) | the first pass, `vae` |

`steps_2`, `cfg_2`, `sampler_2`, `scheduler_2`, `denoise_2`, `upscale_method`, `scale_by`, `blend_factor`, `pixel_upscale_method`, `second_seed`, `dype`, `dype_auto_scale`, `dype_config` and `model_2` reuse both. An input counts as unchanged when it is the same upstream output (ComfyUI passes an unchanged output as the same object): a new output with the same content runs the step again. Like ComfyUI's own output cache, the reuse relies on no node writing into an output it was given. Only the last of each is kept, in RAM until the next run replaces it: the first latent (16 channels at 1/8 of the size: about 1 MB at 1024 × 1024) and the first image (3 floats per pixel: 12 MB at 1024 × 1024), and the conditioning and latent inputs they were made from.

## `BC_SamplerSelect` — Sampler Select

`sampler_name` and `scheduler`, picked from lists → the same two names as `COMBO` outputs, for the `sampler_name` and `scheduler` inputs of a sampler node, directly or through [Select Switch](logic.md#bc_selectswitch--select-switch): one Sampler Select per preset. ComfyUI's KSamplerSelect gives a `SAMPLER`, and a text node a `STRING`; neither links to those inputs.

The lists are ComfyUI's, plus the names only [ComfyUI-BCVideoNodes](https://github.com/0xBeycan/ComfyUI-BCVideoNodes)' long video samplers take: `wan_dpmpp`, `bc_beta`, `wan_animate_1`. The node passes the name on and computes nothing: ComfyUI's KSampler does not know these three and, without an error, runs the first name of its own list instead (`euler`, `simple`).
