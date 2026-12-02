# Krea 2

Nodes for Krea 2 (Raw and Turbo) beside ComfyUI's own Krea 2 support. Krea 2's sampling shift is [Krea 2 Shift](model.md#bc_krea2shift--krea-2-shift), on the Model page.

The stage samplers and the resolution selector are derived from Auryg/Krea-2-Two-Stage-Sampler (MIT; the notice is in `THIRD_PARTY_NOTICES`). Their inputs keep the original's names and defaults. The original's Krea 2 Model Sampling node is not here: use Krea 2 Shift, which takes Raw's shift from each run's latent instead of fixed width and height widgets.

The edit nodes (Text Encode Krea 2 Ostris Edit, Krea 2 Ostris Edit Model Patch) are derived from ostris/ComfyUI-Krea2-Ostris-Edit (MIT; the notice is in `THIRD_PARTY_NOTICES`), with the original's input names and defaults.

The control nodes (Krea 2 Control LoRA Loader, Krea 2 Control Image Encode, Krea 2 Control Apply) are the pack's own, written from Patil/Krea-2-depth-controlnet's model card and its checkpoint's keys and shapes.

## `BC_KreaDualResolutionSelector` — Krea Dual Resolution Selector

`aspect_ratio` + `base_megapixels` + `final_megapixels` + `multiple` + `random_seed` → `base_width`, `base_height`, `final_width`, `final_height` (`INT`), `seed` (`INT`): two sizes of one aspect ratio, for a stage sampler's empty latent (the base size) and its `final_width` / `final_height`.

| Widget | Default | Range |
| --- | --- | --- |
| `aspect_ratio` | `1:1` | `Random`, `Random Vertical`, `Random Horizontal`, `Random Constrained`, `1:1`, `4:5`, `5:4`, `2:3`, `3:2`, `3:4`, `4:3`, `9:16`, `16:9`, `2.35:1`, `21:9` |
| `base_megapixels` | 1.0 | 0.1 to 16, step 0.1 |
| `final_megapixels` | 2.0 | 0.1 to 16, step 0.1 |
| `multiple` | 16 | 8 to 128, step 8 |
| `random_seed` | 0 | any seed (advanced) |

A size of n megapixels has n × 1024 × 1024 pixels at the ratio; each side is rounded to a multiple of `multiple` (at least `multiple`). 16:9 at 1.0 and 2.0 gives 1360 × 768 and 1936 × 1088. A Random mode picks one ratio with `random_seed`: any of the eleven, the vertical ones (4:5, 2:3, 3:4, 9:16), the horizontal ones, or Constrained (1:1, 4:5, 5:4, 2:3, 3:2, 3:4, 4:3). The same seed picks the same ratio for both sizes. `seed` passes `random_seed` on.

## `BC_KreaTwoStageSampler` — Krea Two-Stage Sampler

`stage1_model`, `stage2_model` (`MODEL`) + `positive`, `negative` (`CONDITIONING`) + `latent_image` (`LATENT`) + the widgets below + optional `stage2_positive_optional`, `stage2_negative_optional` (`CONDITIONING`) → `latent` (`LATENT`): two models on one denoising run, for example Krea 2 Raw at cfg 4 for the composition and Turbo at cfg 1 for the rest.

| Widget | Default | Range |
| --- | --- | --- |
| `seed` | 0 | every stage's noise |
| `handoff_percent` | 16.67 | 0 to 100, step 0.01 |
| `stage1_steps` | 52 | 2 to 10000 |
| `stage1_cfg` | 4.0 | 0 to 100, step 0.1 |
| `stage1_sampler_name`, `stage1_scheduler` | the first in the list | ComfyUI's samplers and schedulers |
| `stage2_steps` | 12 | 2 to 10000 |
| `stage2_cfg` | 1.0 | 0 to 100, step 0.1 |
| `stage2_sampler_name`, `stage2_scheduler` | the first in the list | ComfyUI's samplers and schedulers |
| `final_width`, `final_height` | 0, 0 | 0 to 16384, step 8 |
| `upscale_method` | `bislerp` | `nearest-exact`, `bilinear`, `area`, `bicubic`, `bislerp`, `sesquilsr_wan21` (advanced) |

### The handoff

Each stage has its own whole schedule: `stage1_steps` with stage 1's sampler and scheduler, `stage2_steps` with stage 2's. Stage 1 runs round(`stage1_steps` × `handoff_percent` / 100) steps of its schedule (at least 1, and never its last one). Stage 2 starts at the step of its own schedule whose sigma is nearest the sigma stage 1 stopped at, among the steps after a higher sigma, with that step's sigma set to stage 1's. So stage 2 continues at the noise level stage 1 left, at stage 2's own step density. 0% runs stage 2 alone on its whole schedule, 100% stage 1 alone. A handoff sigma at or above the top of stage 2's schedule stops the node with an error.

Stage 2's positive and negative are `stage2_positive_optional` and `stage2_negative_optional`, or `positive` and `negative` when those are not linked. At stage 2 cfg 1 its negative is zeroed, as ConditioningZeroOut does.

### `final_width`, `final_height`

Both 0: no resize. Stage 2 continues stage 1's latent with the noise stage 1 left in it and adds none (`carry_leftover`).

Otherwise the latent is resized to `final_width` × `final_height` pixels between the stages (a 0 side follows the latent's aspect; at least 64 px a side). Stage 1 then denoises to the end in its last step (its last sigma set to 0), and stage 2 adds new noise at the handoff sigma (`fresh_high_res`). A size equal to the latent's own is no resize.

`upscale_method`: core's latent upscale methods (Upscale Latent's), or `sesquilsr_wan21`, the SesquiLSR custom node's Wan 2.1 latent upscaler (a Wan 2.1 latent, such as Krea 2's). It is optional: without SesquiLSR in `custom_nodes`, that method stops with an install message. Its model stays loaded between runs, under ComfyUI's model management, and the Process Monitor's full clear drops it.

### With Krea 2 Shift

Krea 2 Shift sets each run's shift when the run starts: its `auto` mode gives a run at cfg 4 Raw's shift for its latent and a run at cfg 1 Turbo's. A schedule planned before the run is the scheduler's plain grid. The sampler plans each stage's schedule at the shift its own run will take (its cfg, its latent size), finds the handoffs on those sigmas, and hands each run the grid its shift turns back into them. So stage 2 starts at the sigma stage 1 stopped at, even when the two runs take different shifts. A model without Krea 2 Shift runs its schedule as it is.

The console prints each run's shift (Krea 2 Shift) and one line per sampler: the stage indexes, the handoff sigma and the noise mode, for example `[BCNodes] Krea Two-Stage Sampler: stage1_end=9, stage2_start=2, boundary_sigma=0.82692307, noise_mode=carry_leftover`.

## `BC_KreaThreeStageSampler` — Krea Three-Stage Sampler

The Two-Stage Sampler's inputs, with `stage3_handoff_percent` (default 83.33, 0 to 100, step 0.01) after `handoff_percent` → `latent` (`LATENT`). Stage 1 runs to `handoff_percent`, stage 2 (resized by `final_width` / `final_height`, as above) to the sigma of stage 1's schedule at `stage3_handoff_percent`, and stage 3, stage 1's model, settings and conditioning, finishes stage 1's schedule from there on stage 2's latent, adding no noise.

- `stage3_handoff_percent` below `handoff_percent` is an error, and so is a pair whose two handoff sigmas are the same step of stage 1's schedule.
- `stage3_handoff_percent` 100 runs the Two-Stage Sampler.
- Equal percents skip stage 2: stage 1, the resize, then stage 1's model again (both 0: stage 1's model alone on the resized latent).
- `handoff_percent` 0 skips stage 1: stage 2 starts its schedule on the resized latent with new noise.

## `BC_TextEncodeKrea2OstrisEdit` — Text Encode Krea 2 Ostris Edit

`clip` (`CLIP`) + `prompt` (`STRING`, multiline) + optional `vae` (`VAE`), `image1`, `image2`, `image3` (`IMAGE`) → `CONDITIONING`: a prompt with up to three reference images, for a Krea 2 edit LoRA trained with ai-toolkit (the `krea2` architecture with `model_kwargs.edit: true`).

- The text encoder is Krea 2's (CLIPLoader type `krea2`), a checkpoint with the Qwen3-VL vision weights: without them the images cannot be encoded.
- Each linked image goes to the text encoder as `Picture N: <|vision_start|><|image_pad|><|vision_end|>` before the prompt, numbered in order over the linked slots, in Krea 2's own template (the LoRAs are trained on it). The encoder gets the image downscaled to 384 × 384 pixels in all (a smaller image as it is).
- With `vae` linked, each image is also VAE-encoded as a reference latent: downscaled to 1 megapixel, each side rounded to a multiple of 16 (Python's rounding: a 600 px side becomes 608). An alpha channel is dropped for the VAE. The reference latents are appended to any the conditioning already has, and the conditioning sets core's reference method `index_timestep_zero`: core's Krea 2 model appends the reference tokens to the image tokens (each reference its own position index 1, 2, 3) and modulates them at timestep 0, as ai-toolkit trains them. Without `vae` the images reach the text encoder only.
- Both sizes are ai-toolkit's `krea2` training sizes. A half-precision image is read frame by frame.

For a LoRA trained with `kv_cache`, add Krea 2 Ostris Edit Model Patch with `kv_cache` on. Without `kv_cache` the model patch is not needed after this node; it is for reference latents from other nodes (ReferenceLatent), which set no method.

## `BC_Krea2OstrisEditModelPatch` — Krea 2 Ostris Edit Model Patch

`model` (`MODEL`) + `kv_cache` (`BOOLEAN`, default off) → `MODEL`: a clone of a Krea 2 model that takes reference latents by `index_timestep_zero`, also those without a method (core's own Krea 2 drops a reference latent that carries no method: ReferenceLatent alone does nothing). A model that is not Krea 2 stops with an error.

`kv_cache`: for a LoRA trained with ai-toolkit's `kv_cache` model option, whose reference tokens attend only to each other. Their attention keys and values are then the same at every step: one pass of the references alone at timestep 0 records them in each block, and every step runs without the reference tokens, each block's attention given the cached keys and values as extra keys. The output equals the joint pass with the references masked from the other tokens. The pass runs once per sampler run and per set of references (a negative with other references gets its own); the cache is emptied when the run starts and when it ends. Leave it off for other edit LoRAs: they were trained with the references attending to the whole sequence.

The model's other patches stay: a Krea 2 Shift, a LoRA or an attention patch before or after it.

thedeoxen's in-context pose LoRAs for Krea 2 run with these two nodes, not with the control nodes below.

## Krea 2 control LoRAs

A Krea 2 control LoRA steers the image with a control image, such as a depth map, the way Flux.1 Depth's LoRA does: Patil/Krea-2-depth-controlnet (`depth-control-lora.safetensors`, trained on Raw, for Raw and Turbo) is one. The control image's latent (Krea 2's own VAE) is put beside the noisy latent on the channels at every model call, so each patch token has 128 features instead of 64; the file holds the trained 128-wide input projection (`first`) and a LoRA on the eight linears of every block (rank 64 in Patil's file).

A workflow: the control image (a depth map: Depth Anything, near = white) → Krea 2 Control Image Encode (with the VAE and the empty latent) → Krea 2 Control Apply, on the model from Krea 2 Control LoRA Loader → the sampler, with the same empty latent. The official settings: Turbo 8 steps, no CFG (cfg 1), mu 1.15; Raw 28 to 52 steps, cfg 3.5, Raw's mu for the size. Krea 2 Shift (`auto`) gives both mu values. thedeoxen's in-context pose LoRAs are not control LoRAs: they take the pose image as a reference image, through the edit nodes above.

### `BC_Krea2ControlLoRALoader` — Krea 2 Control LoRA Loader

`model` (`MODEL`) + `lora_name` (a file under `models/loras`) + `strength` (`FLOAT`, default 1.0, -100 to 100) → `MODEL`: the control LoRA on a clone of a Krea 2 model.

- The block LoRA goes on the model as core's LoRA patches at `strength`: the official `lora_scale`, the control's dial (below 1 the structure is followed more loosely, above 1 more tightly, at some cost in quality). 0 leaves the blocks as they are.
- The input projection's image half and bias are the file's: they replace the model's own (core's `set` patch, at any `strength`). Training moved them: in Patil's file the image half differs from Krea 2 Raw's and Turbo's by about 12% (relative L2), the bias by about 7%, so the base model's own would not be the trained layer.
- Both are core weight patches, as any LoRA ComfyUI loads: offloading, low VRAM, quantized models and other LoRAs work with them as with any LoRA. The control half, the one part a 64-wide projection cannot hold, is added inside each model call (Krea 2 Control Apply).
- The file is checked against the model's live weights: an unknown key, a block the model has not or a size that does not fit stops the node with an error naming the file. A model that already has a control LoRA stops it too: one control LoRA per model.
- Sampling the loader's model without Krea 2 Control Apply stops with an error: the LoRA was trained with a control image at every step.

### `BC_Krea2ControlImageEncode` — Krea 2 Control Image Encode

`vae` (`VAE`) + `image` (`IMAGE`) + `latent` (`LATENT`) + the widgets below → `control_latent` (`LATENT`): the control image as the control latent for `latent`'s size.

| Widget | Default | |
| --- | --- | --- |
| `channel_mode` | `grayscale` | `grayscale`: the image's luma (ITU-R BT.601, as PIL's `L`) repeated to RGB, as the official depth control; `rgb`: its colours (an alpha channel dropped, a one-channel image repeated) |
| `normalize` | `per_image_minmax` | `per_image_minmax`: each image stretched to 0..1 by its own minimum and maximum, (x − min) / (max − min + 1e-6), as the official depth map; `none`: the values as they are |
| `invert` | off | 1 − value after normalising: for a depth map with near dark (the depth control wants near white) |

Each image is resized to `latent`'s pixel size (the VAE's compression × the latent's sides) to cover it, centre-cropped, bicubic, and clipped to 0..1. Each image of a batch is encoded on its own: Krea 2's VAE is a video VAE, which would read a batch as the frames of one video. A half-precision image is read frame by frame. The defaults are the depth control's; for other controls use `rgb` and `none`.

### `BC_Krea2ControlApply` — Krea 2 Control Apply

`model` (`MODEL`, from Krea 2 Control LoRA Loader) + `control_latent` (`LATENT`) + `strength` (`FLOAT`, default 1.0, -10 to 10) → `MODEL`: the control on a clone. A model without the loader's control LoRA stops the node.

- Every model call of a sampler, cond and uncond alike, adds `strength` × the projection's control half applied to the control latent's tokens (the latent normalised as Krea 2's latents are, patchified as the noisy latent) to the noisy tokens' projection: the official 128-wide projection of [noisy, control], with the control's part scaled. 1 is as trained; 0 is no control image (the block LoRA stays). The addition is made inside the call, on that call's own options: nothing is left on the model after it.
- One control image serves every latent of a batch; a batch of control images gives latent i control image i (the batch of latents a multiple of it).
- The control latent must have the sampled latent's size: a sampler that calls the model at another size (an area crop) stops with an error that says to encode the control image for that latent.
- Reference latents of the edit nodes get no control: their tokens come after the noisy ones.
