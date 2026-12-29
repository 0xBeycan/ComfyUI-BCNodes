# Krea 2

Nodes for Krea 2 (Raw and Turbo) beside ComfyUI's own Krea 2 support. Krea 2's sampling shift is [Krea 2 Shift](model.md#bc_krea2shift--krea-2-shift), on the Model page. The prompt-adherence scale of its text fusion is [Krea 2 Projector Scale](model.md#bc_krea2projectorscale--krea-2-projector-scale), on the same page.

The stage samplers and the resolution selector are derived from Auryg/Krea-2-Two-Stage-Sampler (MIT; the notice is in `THIRD_PARTY_NOTICES`). Their inputs keep the original's names and defaults. The samplers' optional `vae` and their image outputs are the pack's own. The original's Krea 2 Model Sampling node is not here: use Krea 2 Shift, which takes Raw's shift from each run's latent instead of fixed width and height widgets.

The edit nodes (Text Encode Krea 2 Ostris Edit, Krea 2 Ostris Edit Model Patch) are derived from ostris/ComfyUI-Krea2-Ostris-Edit (MIT; the notice is in `THIRD_PARTY_NOTICES`), with the original's input names and defaults.

The Krea 2 Edit nodes (Krea 2 Edit Model Patch, Krea 2 Edit Grounded Encode) are derived from lbouaraba/comfyui-krea2edit v2.0.0 (Apache-2.0; the notice is in `THIRD_PARTY_NOTICES`), with the original's input names, defaults and choices.

The control nodes (Krea 2 Control LoRA Loader, Krea 2 Control Image Encode, Krea 2 Control Apply, Krea 2 Control) are the pack's own, written from Patil/Krea-2-depth-controlnet's model card and its checkpoint's keys and shapes.

[Krea 2 Sampler](#bc_krea2sampler--krea-2-sampler) is the pack's own: the whole generation in one node, through the layers of the nodes above.

## `BC_KreaDualResolutionSelector` — Krea 2 Dual Resolution Selector

`aspect_ratio` + `base_megapixels` + `final_megapixels` + `multiple` + `random_seed` → `base_width`, `base_height`, `final_width`, `final_height` (`INT`), `seed` (`INT`): two sizes of one aspect ratio, for a stage sampler's empty latent (the base size) and its `final_width` / `final_height`.

| Widget | Default | Range |
| --- | --- | --- |
| `aspect_ratio` | `1:1` | `Random`, `Random Vertical`, `Random Horizontal`, `Random Constrained`, `1:1`, `4:5`, `5:4`, `2:3`, `3:2`, `3:4`, `4:3`, `9:16`, `16:9`, `2.35:1`, `21:9` |
| `base_megapixels` | 1.0 | 0.1 to 16, step 0.1 |
| `final_megapixels` | 2.0 | 0.1 to 16, step 0.1 |
| `multiple` | 16 | 8 to 128, step 8 |
| `random_seed` | 0 | any seed (advanced) |

A size of n megapixels has n × 1024 × 1024 pixels at the ratio; each side is rounded to a multiple of `multiple` (at least `multiple`). 16:9 at 1.0 and 2.0 gives 1360 × 768 and 1936 × 1088. A Random mode picks one ratio with `random_seed`: any of the eleven, the vertical ones (4:5, 2:3, 3:4, 9:16), the horizontal ones, or Constrained (1:1, 4:5, 5:4, 2:3, 3:2, 3:4, 4:3). The same seed picks the same ratio for both sizes. `seed` passes `random_seed` on.

## `BC_KreaTwoStageSampler` — Krea 2 Two-Stage Sampler

`stage1_model`, `stage2_model` (`MODEL`) + `positive`, `negative` (`CONDITIONING`) + `latent_image` (`LATENT`) + the widgets below + optional `stage2_positive_optional`, `stage2_negative_optional` (`CONDITIONING`), `vae` (`VAE`) → `latent` (`LATENT`), `stage1_image`, `final_image` (`IMAGE`): two models on one denoising run, for example Krea 2 Raw at cfg 4 for the composition and Turbo at cfg 1 for the rest.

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

Each stage has its own whole schedule: `stage1_steps` with stage 1's sampler and scheduler, `stage2_steps` with stage 2's. Stage 1 runs round(`stage1_steps` × `handoff_percent` / 100) steps of its schedule (at least 1, and never its last one). Stage 2 starts at the step of its own schedule whose sigma is nearest the sigma stage 1 stopped at, among the steps after a higher sigma, with that step's sigma set to stage 1's. So stage 2 continues at the noise level stage 1 left, at stage 2's own step density. 0% runs stage 2 alone on its whole schedule, 100% stage 1 alone, at the latent's size: a resize `final_width` / `final_height` ask for is not applied, and the console warns with both sizes (Three-Stage with both handoffs at 100 the same). A handoff sigma at or above the top of stage 2's schedule stops the node with an error.

Stage 2's positive and negative are `stage2_positive_optional` and `stage2_negative_optional`, or `positive` and `negative` when those are not linked. At stage 2 cfg 1 its negative is zeroed, as ConditioningZeroOut does.

### `final_width`, `final_height`

Both 0: no resize. Stage 2 continues stage 1's latent with the noise stage 1 left in it and adds none (`carry_leftover`).

Otherwise the latent is resized to `final_width` × `final_height` pixels between the stages (a 0 side follows the latent's aspect; at least 64 px a side). Stage 1 then denoises to the end in its last step (its last sigma set to 0), and stage 2 adds new noise at the handoff sigma (`fresh_high_res`). A size equal to the latent's own is no resize.

`upscale_method`: core's latent upscale methods (Upscale Latent's), or `sesquilsr_wan21`, the SesquiLSR custom node's Wan 2.1 latent upscaler (a Wan 2.1 latent, such as Krea 2's). It is optional: without SesquiLSR in `custom_nodes`, that method stops with an install message (to install it again when a module of its own is missing); with SesquiLSR there but its own import failing, it stops with that error: with the module it misses when a dependency is not installed, or saying to check its requirements when a module it needs lacks a name it imports (a version mismatch). Its model stays loaded between runs, under ComfyUI's model management, which loads it with the VRAM its upscale needs, freeing what ComfyUI's other models still hold when that VRAM is short (also under dynamic VRAM, where core's own load would leave an idle model resident); the Process Monitor's full clear drops it.

### With Krea 2 Shift

Krea 2 Shift sets each run's shift when the run starts: its `auto` mode gives a run at cfg 4 Raw's shift for its latent and a run at cfg 1 Turbo's. A schedule planned before the run is the scheduler's plain grid. The sampler plans each stage's schedule at the shift its own run will take (its cfg, its latent size), finds the handoffs on those sigmas, and hands each run the grid its shift turns back into them. So stage 2 starts at the sigma stage 1 stopped at, even when the two runs take different shifts. A model without Krea 2 Shift runs its schedule as it is.

The console prints each run's shift (Krea 2 Shift, once per prompt for each distinct shift) and one line per sampler: the stage indexes, the handoff sigma and the noise mode, for example `[BCNodes] Krea 2 Two-Stage Sampler: stage1_end=9, stage2_start=2, boundary_sigma=0.82692307, noise_mode=carry_leftover`.

### The images

With `vae` linked (Krea 2's VAE) the sampler also gives two images, as Dual Sampler's `first_image` and `second_image`. `latent` stays the first output, so a saved workflow keeps its links.

- `stage1_image`: stage 1's denoised estimate at the handoff, decoded at stage 1's size. With `fresh_high_res` it is the latent stage 1 denoised to 0, before the resize. With `carry_leftover` it is the model's x0 prediction at the handoff sigma, not the noisy latent stage 2 continues: one extra run of stage 1's model, cfg and conditioning (Euler, from the handoff sigma to 0, no new noise), which is one model call; Euler's step to 0 is that call's denoised output. At 100% (stage 1 alone) it is the output, the same image as `final_image` and decoded once. At 0% stage 1 does not run, and `stage1_image` is empty (0 frames), with a console line.
- `final_image`: ComfyUI's VAE Decode of `latent`.

Each image is decoded after the sampling and only when something is connected to it ([Unused outputs](unused-outputs.md)); with `stage1_image` unconnected the extra stage 1 call does not run either. An image output connected without `vae` stops the node with an error that says to connect it; without `vae` and with no image connected the sampler runs as before.

### Stage 1 reuse

ComfyUI re-runs the whole node when any widget changes, so the sampler keeps its last stage 1 run, stage 1's denoised estimate (the extra model call of `stage1_image` with `carry_leftover`) and the decode of `stage1_image`, and reuses each while the inputs that decide it are unchanged, with a log line (`Krea 2 Two-Stage Sampler: stage 1 reused (inputs unchanged)`, and one for the estimate and the decode). Stage 2, stage 3 and `final_image` run on every run. The outputs are a fresh run's.

| Step | Run again when one of these changes |
|---|---|
| stage 1 | `stage1_model`, `positive`, `negative`, `latent_image`, `seed`, `stage1_steps`, `stage1_cfg`, `stage1_sampler_name`, `stage1_scheduler`, `handoff_percent`, and whether `final_width` / `final_height` resize (a resize makes stage 1 denoise to 0) |
| stage 1's denoised estimate | stage 1 |
| `stage1_image`'s decode | stage 1's estimate, `vae` |

The stage 2 widgets, `stage3_handoff_percent`, `final_width` / `final_height` while the latent is still resized, `upscale_method`, `stage2_model`, `stage2_positive_optional` and `stage2_negative_optional` reuse all three. An input counts as unchanged when it is the same upstream output (ComfyUI passes an unchanged output as the same object): a new output with the same content runs stage 1 again. Like ComfyUI's own output cache, the reuse relies on no node writing into an output it was given. Each sampler keeps only the last of each, in RAM until the next run replaces it: stage 1's latent and estimate (Krea 2's latent: 16 channels at 1/8 of the size, about 1 MB each at 1024 × 1024), `stage1_image` (three floats per pixel: 12 MB at 1024 × 1024), and the conditioning and latent inputs they were made from.

## `BC_KreaThreeStageSampler` — Krea 2 Three-Stage Sampler

The Two-Stage Sampler's inputs, with `stage3_handoff_percent` (default 83.33, 0 to 100, step 0.01) after `handoff_percent` → `latent` (`LATENT`), `stage1_image`, `final_image` (`IMAGE`). Stage 1 runs to `handoff_percent`, stage 2 (resized by `final_width` / `final_height`, as above) to the sigma of stage 1's schedule at `stage3_handoff_percent`, and stage 3, stage 1's model, settings and conditioning, finishes stage 1's schedule from there on stage 2's latent, adding no noise.

- `stage3_handoff_percent` below `handoff_percent` is an error, and so is a pair whose two handoff sigmas are the same step of stage 1's schedule.
- `stage3_handoff_percent` 100 runs the Two-Stage Sampler.
- Equal percents skip stage 2: stage 1, the resize, then stage 1's model again (both 0: stage 1's model alone on the resized latent).
- `handoff_percent` 0 skips stage 1: stage 2 starts its schedule on the resized latent with new noise.
- The images as the Two-Stage Sampler's: `stage1_image` at the first handoff (stage 1 → stage 2, or stage 1 → stage 3 when stage 2 is skipped); empty when stage 1 does not run first (`handoff_percent` 0).
- Stage 1 reuse as the Two-Stage Sampler's; `stage3_handoff_percent` reuses it too.

## `BC_TextEncodeKrea2OstrisEdit` — Text Encode Krea 2 Ostris Edit

`clip` (`CLIP`) + `prompt` (`STRING`, multiline) + optional `vae` (`VAE`), `image1`, `image2`, `image3` (`IMAGE`) → `CONDITIONING`: a prompt with up to three reference images, for a Krea 2 edit LoRA trained with ai-toolkit (the `krea2` architecture with `model_kwargs.edit: true`).

- The text encoder is Krea 2's (CLIPLoader type `krea2`), a checkpoint with the Qwen3-VL vision weights: without them the images cannot be encoded.
- Each linked image goes to the text encoder as `Picture N: <|vision_start|><|image_pad|><|vision_end|>` before the prompt, numbered in order over the linked slots, in Krea 2's own template (the LoRAs are trained on it). The encoder gets the image downscaled to 384 × 384 pixels in all (a smaller image as it is).
- With `vae` linked, each image is also VAE-encoded as a reference latent: downscaled to 1 megapixel, each side rounded to a multiple of 16 (Python's rounding: a 600 px side becomes 608). An alpha channel is dropped for the VAE. The reference latents are appended to any the conditioning already has, and the conditioning sets core's reference method `index_timestep_zero`: core's Krea 2 model appends the reference tokens to the image tokens (each reference its own position index 1, 2, 3) and modulates them at timestep 0, as ai-toolkit trains them. Without `vae` the images reach the text encoder only.
- Both sizes are ai-toolkit's `krea2` training sizes. A half-precision image is read frame by frame.
- A batch is encoded frame by frame: frame i is the prompt with image i of every input (an input with one image is in every frame), text-encoded on its own, and each image is VAE-encoded on its own (ComfyUI's text encoder takes one image per picture, and Krea 2's VAE would read a batch as the frames of one video). The frames' conditionings are joined into a batch and each input's reference latents hold one latent per image, so latent i of the batch being sampled gets frame i. A batch costs one text encode per frame. Inputs holding batches of two sizes stop the node with an error naming them.

For a LoRA trained with `kv_cache`, add Krea 2 Ostris Edit Model Patch with `kv_cache` on. Without `kv_cache` the model patch is not needed after this node; it is for reference latents from other nodes (ReferenceLatent), which set no method.

## `BC_Krea2OstrisEditModelPatch` — Krea 2 Ostris Edit Model Patch

`model` (`MODEL`) + `kv_cache` (`BOOLEAN`, default off) → `MODEL`: a clone of a Krea 2 model that takes reference latents by `index_timestep_zero`, also those without a method (core's own Krea 2 drops a reference latent that carries no method: ReferenceLatent alone does nothing). A model that is not Krea 2 stops with an error.

`kv_cache`: for a LoRA trained with ai-toolkit's `kv_cache` model option, whose reference tokens attend only to each other. Their attention keys and values are then the same at every step: one pass of the references alone at timestep 0 records them in each block, and every step runs without the reference tokens, each block's attention given the cached keys and values as extra keys. The output equals the joint pass with the references masked from the other tokens. The pass runs once per sampler run, per set of references (a negative with other references gets its own) and per device (ComfyUI's multi-GPU sampling: each GPU its own); the cache is emptied when the run starts and when it ends. Leave it off for other edit LoRAs: they were trained with the references attending to the whole sequence.

The model's other patches stay: a Krea 2 Shift, a LoRA or an attention patch before or after it.

thedeoxen's in-context pose LoRAs for Krea 2 run with Text Encode Krea 2 Ostris Edit (the pose map as an image) and this patch with `kv_cache` on, as they were trained (thedeoxen's workflow turns it on); without it the pose map leaks into the image as black blobs and coloured patches. They are not used with the control nodes below; [Krea 2 Control](#bc_krea2control--krea-2-control)'s `pose` mode does this in one node.

## Krea 2 Edit

Reference images for the Krea 2 Identity Edit LoRAs (conradlocke/krea2-identity-edit on Hugging Face). Separate from the Krea 2 Ostris Edit nodes above, which are for ai-toolkit edit LoRAs: the two take references differently and are not mixed on one model.

The LoRA is trained with two conditionings: the source image's VAE latent as clean tokens beside the noisy target (Krea 2 Edit Model Patch), and the edit instruction encoded together with the source image by Qwen3-VL (Krea 2 Edit Grounded Encode). One LoRA does restaging, instruction edits, face and head swaps, inpainting, outpainting and try-on.

**Weights.** These settings are for `krea2_identity_edit_v1_2.safetensors`, under the Krea 2 Community License Agreement. The V2 files (`krea2_identity_edit_v2`, `krea2_general_edit_v2`) carry their author's V2 license on top of Krea's: free for personal and non-commercial use, commercial use needs a license from the author, agreed case by case (the model card's License section, read 2026-12-02); the model card has their own settings tables.

**Settings (v1.2).** Turbo, 8 steps, CFG 1 (Krea 2 Shift `turbo` or `auto`); the LoRA at 1.0 through a model-only LoRA loader (LoraLoaderModelOnly, Power Lora Loader); `grounding_px` 768 (v1.2 is trained at 384–768; 1024 often works for people); the output's sides rounded to 16 px. With CFG above 1, ground the negative too: a second Krea 2 Edit Grounded Encode with an empty prompt and the same image(s).

A workflow: the source image → Krea 2 Edit Grounded Encode (Krea 2's CLIP, the prompt) → the sampler's positive; UNETLoader → the LoRA loader → Krea 2 Edit Model Patch (`vae`, `source_image` = the same image, `target_latent` = the sampler's empty latent) → the sampler.

**Two images.** The scene is the first reference (`image`, `source_image`, `source_latent`; its dials `ref_position_a`, `ref_boost_a`), the person the last (`image_b`, `source_image_b`, `source_latent_b`; `ref_position`, `ref_boost`): the order the LoRA is trained on. To put a person into a scene: scene `aligned (trained)`, person `beside (right of target)`.

Checked against the original's forward on a tiny random Krea 2 (`tests/unit/nodes/test_node_krea2_identity_edit_runtime.py`); not run on the real weights.

### `BC_Krea2EditModelPatch` — Krea 2 Edit Model Patch

`model` (`MODEL`) + the optional inputs below → `MODEL`: a clone of a Krea 2 model whose every model call sees the references as clean tokens beside the noisy target, as the LoRA is trained: reference i on RoPE frame i, the target on frame 0, the text at 0; every token modulated by the call's timestep; only the target's tokens out. A model that is not Krea 2 stops with an error; so does a patch without a reference.

An input the patch would not use stops it with an error that says what to link or set (the original ignored them):
- `vae` without `source_image`, or `source_image` without `vae`: the pixel path needs both;
- on the pixel path, `source_latent` or `source_latent_b` (the images are the references; a second image goes to `source_image_b`);
- without the pixel path, `source_image_b`, `target_latent`, or `fit_mode` `fit` (latents take the crop path: set `crop (legacy)`); `source_latent_b` without `source_latent`;
- `ref_boost_mask` with `ref_boost` 1.0 (off);
- with one reference, `ref_boost_a` other than 1.0 or `ref_position_a` other than `aligned (trained)` (they are the first of two references' dials).

| Input | Default | |
| --- | --- | --- |
| `source_latent` | — | `LATENT`: the source image through VAE Encode, the first reference. Not needed with `vae` + `source_image` |
| `source_latent_b` | — | `LATENT`: a second reference |
| `ref_boost` | 1.0 (0 to 1000) | the target's attention to the last reference multiplied (the only one, or the person): above 1 pulls harder toward its appearance, below 1 loosens it, 1 is off. The best value depends on the LoRA |
| `ref_boost_a` | 1.0 (0 to 1000) | the same for the first of two references (the scene) |
| `fit_mode` | `fit` | how a source image fits an output of another aspect: `fit` as the LoRA is trained (pixel path only); `crop (legacy)`, v1 / v1.1's geometry, and the latent path's |
| `ref_boost_mask` | — | `MASK` in the last reference's source pixels: its boost on that region only (the face, say) |
| `vae` | — | `VAE`: with `source_image`, the pixel path |
| `source_image` | — | `IMAGE`: the first reference on the pixel path, in place of `source_latent` |
| `source_image_b` | — | `IMAGE`: the second reference on the pixel path |
| `target_latent` | — | `LATENT`: the latent the sampler samples; the pixel path then encodes before sampling |
| `ref_position` | `aligned (trained)` | where the last reference sits in position space |
| `ref_position_a` | `aligned (trained)` | the same for the first of two references |

- **Pixel path** (`vae` and `source_image` linked): `source_image`, then `source_image_b`, fitted in pixels to the latent being sampled (8 px a latent cell) and VAE-encoded, once per size; the latents are not used. `fit`: an image within 8% of the target's aspect is centre-cropped to fill it; another aspect is fitted inside, each side floored to a multiple of 16 px (at most the target's), the image centre-cropped so the fitted side lands on that grid exactly. The reference keeps that size and sits at the centre of the target's grid, stride 1 (half a token off where the gap is odd). `crop (legacy)`: centre-cropped to the target's aspect and resized to its pixels. Bicubic with antialias, RGB, clipped to 0..1; a half-precision image is read frame by frame. With `target_latent` the encode runs in this node; without it, at the first model call, inside the sampler run, where loading the VAE can push part of the diffusion model out of VRAM for the run. A `target_latent` of another size than the one sampled is encoded again at the first call, with a console warning.
- **Latent path** (`fit_mode` `crop (legacy)`): a reference of another size than the target is centre-cropped to the target's aspect and resized bilinearly; its positions start at 0 on the target's grid.
- A batch of images in `source_image` or `source_image_b` is one reference with a latent per image: each image is encoded on its own (Krea 2's VAE would read a batch as the frames of one video).
- A reference with one latent per latent of the batch gives latent i its own, in the positive's and the negative's model calls alike, however ComfyUI batches them. A reference with another count gives every latent its first latent, with a console warning (once per sampler run) when it holds several.
- **Placement**: `aligned (trained)` pins the reference onto the output's layout, as trained; `beside (right of target)` puts it right of the canvas (and of the references put beside before it), its own layout kept, so the person can be restaged more freely while identity still flows; `bag of features` gives every token the target's centre: content without layout (experimental).
- **Boost**: log(boost) added to the target's attention logits on the reference's tokens (0 counts as 1e-4). With `ref_boost_mask` the last reference's boost covers the tokens whose area-averaged mask is above 1/2, the mask cropped as the reference was. A mask that selects no token (its region empty, covering no token by more than half, or outside the part of the source the reference shows after its crop) stops the sampler with an error naming that part: the boost would change nothing.
- The patch runs core's own Krea 2 forward, with the references after the target (core's `index` reference method), their positions written by a `post_input` patch and the boost by an `attn1_patch` on each call's own options. LoRAs, offloading and partial loading, quantized models (INT8 ConvRot), Krea 2 Shift and the Krea 2 control LoRA (its control reaches the target's tokens only) work with it as with the plain model. A second Krea 2 Edit Model Patch on the same model replaces the first.
- A conditioning with reference latents (ReferenceLatent, Text Encode Krea 2 Ostris Edit) stops the sampler with an error, and so does Krea 2 Ostris Edit Model Patch's `kv_cache` on the same model: encode the prompt with Krea 2 Edit Grounded Encode or a plain text encode.
- **Memory**: ComfyUI's estimate before each sampler run, which decides how much of the model is loaded (partial loading), counts the reference tokens: each reference at the size the model call gets, once per latent of the batch, as core counts the noisy latent and its own reference latents (for one latent, the same estimate as the references given by ReferenceLatent on the positive and the negative). The pixel path's sizes come from the fit, without encoding.
- **Output size**: an output side that is not a multiple of 16 px gives a console warning at each sampler run: core pads that side of the latent by wrapping around, the original by repeating the edge, and the padded row or column is attended to by every token, so the output differs from the original's. Round the size to 16 px.

Departures from the original: `source_latent` is optional; inputs the patch would not use are errors (the original ignored them); the model call goes through core's forward (the original rebuilt it in its wrapper), which gives the same target output up to the order of floating-point sums (about 3e-7 relative in float32 on the tiny test model); `ref_boost_mask` is cropped with its reference (the original stretched the whole mask over a cropped reference); reference latents in the conditioning are an error (the original dropped them); the memory estimate counts the references (the original's did not); a reference's latents are paired with the latents of the batch (the original paired them with the model call's rows, which change with ComfyUI's cond / uncond batching); a boost mask that selects no token is an error (the original boosted nothing); a batch of source images is encoded image by image (the original encoded it as the frames of one video). One difference remains, warned at each run: the padding of an output side that is not a multiple of 16 px (above); sides that are multiples of 16 px have no padding.

### `BC_Krea2EditGroundedEncode` — Krea 2 Edit Grounded Encode

`clip` (`CLIP`) + `prompt` (`STRING`, multiline) + optional `image`, `image_b` (`IMAGE`), `grounding_px` (`INT`, default 768, 0 to 4096, step 64), `system_prompt` (`STRING`, multiline, empty) → `CONDITIONING`: the edit instruction encoded with the source image(s), as the LoRA is trained.

- The text encoder is Krea 2's (CLIPLoader type `krea2`), a checkpoint with the Qwen3-VL vision weights.
- With `image`: Krea 2's template, the image(s) (`image`, then `image_b`) as vision blocks before the prompt in the user turn. Each image's longer side is brought down to `grounding_px` (core's area resize; 0 keeps the size); an alpha channel is dropped.
- `system_prompt`: replaces the template's system turn (trimmed; empty = the one the LoRA is trained with). It goes through core's `system_prompt` argument, so braces in it are text (the original's template formatting failed on them).
- Without `image`: a plain encode with Krea 2's template. `image_b`, a `system_prompt`, or a `grounding_px` other than 768 then stops the node with an error (they apply to the images; the original ignored them).
- `image` or `image_b` holding a batch of images stops the node with an error: the text encoder takes one image per input (the first of a batch only).

## Krea 2 control LoRAs

A Krea 2 control LoRA steers the image with a control image, such as a depth map, the way Flux.1 Depth's LoRA does: Patil/Krea-2-depth-controlnet (`depth-control-lora.safetensors`, trained on Raw, for Raw and Turbo) is one. The control image's latent (Krea 2's own VAE) is put beside the noisy latent on the channels at every model call, so each patch token has 128 features instead of 64; the file holds the trained 128-wide input projection (`first`) and a LoRA on the eight linears of every block (rank 64 in Patil's file).

A workflow: the control image (a depth map: Depth Anything, near = white) → Krea 2 Control Image Encode (with the VAE and the empty latent) → Krea 2 Control Apply, on the model from Krea 2 Control LoRA Loader → the sampler, with the same empty latent. The official settings: Turbo 8 steps, no CFG (cfg 1), mu 1.15; Raw 28 to 52 steps, guidance 3.5, Raw's mu for the size. The official guidance is cond + g x (cond - uncond), ComfyUI's cfg is uncond + cfg x (cond - uncond): guidance 3.5 is cfg 4.5. Krea 2 Shift (`auto`) gives both mu values. thedeoxen's in-context pose LoRAs are not control LoRAs: they take the pose image as a reference image, through the edit nodes above.

For the usual cases [Krea 2 Control](#bc_krea2control--krea-2-control) does the three control nodes' work, or the pose LoRA's, in one node.

### `BC_Krea2Control` — Krea 2 Control

`model` (`MODEL`) + `clip` (`CLIP`) + `vae` (`VAE`) + `latent` (`LATENT`, the sampler's) + `prompt` (`STRING`, multiline) + `control_type` + `strength` + optional `control_image` (`IMAGE`) → `model` (`MODEL`), `positive` (`CONDITIONING`, the sampler's positive): Krea 2 control with everything but the control image chosen by the node.

| Input | Default | Used by |
| --- | --- | --- |
| `control_type` | `depth` | `depth`, `pose` or `none` |
| `strength` | 1.0 (-100 to 100, step 0.01) | `depth` and `pose`: the LoRA's strength |
| `vae` | — | `depth` (the depth map's encode), `pose` (the reference latent) |
| `latent` | — | `depth` and `pose` (the size the map is fitted to) |
| `control_image` | — | `depth` and `pose`; `none` ignores it, so it can stay linked |

- **`depth`**: the depth control LoRA, as Krea 2 Control Image Encode (`grayscale`, `per_image_minmax`, `invert` off, at `latent`'s size) → Krea 2 Control LoRA Loader (`strength`, the official `lora_scale`) → Krea 2 Control Apply (strength 1), all on one clone of `model`. The prompt is encoded with Krea 2's own template (as CLIPTextEncode).
- **`pose`**: the in-context pose LoRA on one clone of `model`, as a model-only LoRA at `strength` (Lora Loader (Key Fix)'s loading, without the metadata), with Krea 2 Ostris Edit Model Patch's `kv_cache` on that clone, and the prompt encoded as Text Encode Krea 2 Ostris Edit with `vae` and the pose map as `image1`: Picture 1 for the Qwen3-VL text encoder (the CLIP needs the vision weights) and a reference latent taken at timestep 0. The pose map is first fitted to `latent`'s pixel size (cover, centre crop) and its reference latent kept at that size, not the edit encode's 1 megapixel: core gives a reference the y / x positions of the image from 0, so a smaller map would cover only the top-left part of a larger latent (a second person appears there).
- **`none`**: `model` as it is and the plain prompt encode; nothing is loaded or encoded but the prompt.
- Above about 1 megapixel, a control run to the last step overcooks the image (both LoRAs were trained at about 1 megapixel): sample the model output for the first half of the steps only (KSamplerAdvanced with the leftover noise, then the input model from that step without new noise), as [Krea 2 Sampler](#bc_krea2sampler--krea-2-sampler)'s `control_end` does.
- `depth` or `pose` without `control_image` stops the node with an error that says to connect it; `pose` with a batch of control images stops it too, before anything is loaded (the pose map is Picture 1 of the edit encode, which takes one image). Only the selected mode looks up, downloads, loads or encodes anything.
- A model that already carries a control LoRA (from Krea 2 Control LoRA Loader) stops `depth` with an error: one control LoRA per model.

**The control image is preprocessed outside the node**: for `depth` a depth map with near = white, such as [Depth Anything](image.md#bc_depthanythingv2--depth-anything) (V2) in this pack; for `pose` a pose map, the skeleton on black, such as [Pose Detection](image.md#bc_posedetection--pose-detection) in this pack (any node that draws a pose map on black works).

**The LoRA files.** Each mode has one file, the pack's own name in ComfyUI's `loras` folder:

| Mode | File | Source |
| --- | --- | --- |
| `depth` | `loras/krea_2/krea2_depth_controlnet.safetensors` | Patil/Krea-2-depth-controlnet, `depth-control-lora.safetensors` (Krea 2 Community License) |
| `pose` | `loras/krea_2/krea2_pose_controlnet.safetensors` | thedeoxen/Krea-2-pose-controlnet, `krea2_turbo_openpose_controlnet.safetensors` (Apache-2.0) |

A file present there is used; a missing one is downloaded there on the node's first run in that mode, from `https://huggingface.co/beycanai/image-models/resolve/main/loras/krea_2/<name>`, which mirrors the source unchanged, through the pack's downloader (the same progress lines as the other downloaded models). The console names the file used. Before use, each file is checked from its header: the depth file must have the expanded input projection `first.weight` (features × 128); the pose file must be a plain LoRA (ai-toolkit's `lora_A` / `lora_B` keys only, no projection of its own). A file of the wrong kind stops the node with an error naming it: delete it and the node downloads the official file again.

**Encode reuse.** ComfyUI re-runs the whole node when any widget changes, so the node keeps its last prompt encode and its last depth map encode and reuses each while the inputs that decide it are unchanged, with a log line (`Krea 2 Control: prompt encode reused (inputs unchanged)`, `... depth map encode reused ...`). The LoRA goes on a new clone on every run. The outputs are a fresh run's.

| Step | Run again when one of these changes |
|---|---|
| prompt encode | `clip`, `prompt`; in `pose` also `vae`, `control_image` and the latent's size (the pose map is a reference image), and a switch to or from `pose` (`depth` and `none` share the plain encode) |
| depth map encode (`depth`) | `vae`, `control_image`, the latent's size |

`strength` reuses both; `prompt` reuses the depth map's. An input counts as unchanged when it is the same upstream output (ComfyUI passes an unchanged output as the same object): a new output with the same content encodes again. Only the last of each is kept, in RAM until the next encode replaces it: the conditioning and the control latent (16 channels at 1/8 of the size, about 1 MB at 1024 × 1024).

### `BC_Krea2ControlLoRALoader` — Krea 2 Control LoRA Loader

`model` (`MODEL`) + `lora_name` (a file under `models/loras`) + `strength` (`FLOAT`, default 1.0, -100 to 100) → `MODEL`: the control LoRA on a clone of a Krea 2 model.

- The block LoRA goes on the model as core's LoRA patches at `strength`: the official `lora_scale`, the control's dial (below 1 the structure is followed more loosely, above 1 more tightly, at some cost in quality). 0 leaves the blocks as they are.
- The input projection's image half and bias are the file's: they replace the model's own (core's `set` patch, at any `strength`). Training moved them: in Patil's file the image half differs from Krea 2 Raw's and Turbo's by about 12% (relative L2), the bias by about 7%, so the base model's own would not be the trained layer.
- Both are core weight patches, as any LoRA ComfyUI loads: offloading, low VRAM, quantized models and other LoRAs work with them as with any LoRA, merged as [Lora Loader (Key Fix)](loaders.md#bc_loraloaderkeyfix--lora-loader-key-fix) merges in every load mode. The control half, the one part a 64-wide projection cannot hold, is added inside each model call (Krea 2 Control Apply).
- No `MODEL` on its input (the node before it gave none) stops it with an error, as in every LoRA loader of the pack.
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

## `BC_Krea2Sampler` — Krea 2 Sampler

`model` (`MODEL`) + `clip` (`CLIP`) + `vae` (`VAE`) + `latent` (`LATENT`) + the widgets below + optional `control_image`, `style_image` (`IMAGE`) → `image` (`IMAGE`), `latent` (`LATENT`), `model` (`MODEL`), `positive`, `negative` (`CONDITIONING`): the whole Krea 2 generation in one node and one sampler run. It runs the work of the pack's Krea 2 nodes (no logic of its own): Krea 2 Shift, the control and style LoRAs, Text Encode Krea 2 Ostris Edit, core's KSampler and VAE Decode, VAE DeGrid.

| Widget | Default | |
| --- | --- | --- |
| `seed` | 0 | the noise seed, as KSampler's (with control after generate) |
| `preset` | `turbo` | `turbo` or `raw`: fills `steps` and `cfg` when changed (below) |
| `steps` | 8 | 1 to 10000 |
| `cfg` | 1.0 | 0 to 100, step 0.1 |
| `sampler_name`, `scheduler` | `euler`, `simple` | ComfyUI's samplers and schedulers |
| `control` | `none` | `none`, `depth` or `pose` |
| `control_strength` | 1.0 | -10 to 10, step 0.01: the depth or pose LoRA's strength |
| `control_end` | 0.5 | 0.05 to 1, step 0.05: the share of the steps the control runs (below) |
| `style` | off | the style reference LoRA and `style_image` |
| `style_strength` | 1.0 | -10 to 10, step 0.01: the style LoRA's strength |
| `style_start` | 0.0 | 0 to 1, step 0.05: the share of the steps before the style starts (below) |
| `style_end` | 1.0 | 0 to 1, step 0.05: the share of the steps after which the style stops (below) |
| `degrid` | on | VAE DeGrid on the decoded image, at its defaults (`auto`, limit 0.02, clean images unchanged) |
| `positive`, `negative` | empty | the prompts (multiline) |

**`preset`** is filled in by the frontend only: choosing `turbo` sets `steps` 8 and `cfg` 1.0 (Krea 2 Turbo), choosing `raw` sets 52 and 4.5 (Krea 2 Raw: the official guidance 3.5 as ComfyUI's cfg). Loading a workflow keeps its saved `steps` and `cfg`, and the sampler always runs with `steps` and `cfg`, whatever `preset` says.

**Shift and negative.** The sampled model gets Krea 2 Shift in `auto`: below cfg 2 Turbo's mu 1.15, at 2 or more Raw's mu from the latent's size. Below cfg 2 the negative is the positive zeroed out (ConditioningZeroOut) and the `negative` prompt is not used (one console line says so when it is not empty); at 2 or more the `negative` prompt is a plain Krea 2 encode, no references.

**Features.** Only an enabled feature does any work, and its image is ignored when it is off.

- `control` `depth`: Depth Anything V2 Small makes the depth map of `control_image` at the latent's pixel size (near = white; [Depth Anything](image.md#bc_depthanythingv2--depth-anything) at resolution 518), and the depth control LoRA samples beside it at `control_strength`, as [Krea 2 Control](#bc_krea2control--krea-2-control)'s `depth`.
- `control` `pose`: `control_image` is fitted to the latent's pixel size (cover, centre crop, as the depth map) and [Pose Detection](image.md#bc_posedetection--pose-detection) (ViTPose-H, its default widgets and Pose Config) draws its pose map at that size; the pose LoRA goes on at `control_strength` with Krea 2 Ostris Edit Model Patch's `kv_cache`, and the pose map is a reference image whose reference latent keeps the latent's size.
- `style` on: the style reference LoRA at `style_strength`, and `style_image` a reference image.
- The positive is encoded as Text Encode Krea 2 Ostris Edit with `vae`, its references in this order: the style image, then the pose map (Picture 1, Picture 2). With no reference it is a plain Krea 2 encode, identical to CLIPTextEncode. It is encoded once for each set of references the steps use: once when every step uses the same, otherwise once per set (pose to step 4 of 8: with the pose map, then without it), and each model call gets the one of its step.
- The order on the model: one clone of `model`, Krea 2 Shift, the style and pose LoRAs, the depth control; then the encodes, one sampler run, VAE Decode and VAE DeGrid.
- An enabled feature without its image stops the node before any work with an error naming the input; a `control_image` or `style_image` of more than one image stops it too (one image expected).
- One console line per run names the preset, steps and cfg, the shift's side and mu, the features with their LoRA files, the control's and the style's steps, and the references of each encode in order. A feature in part of the steps adds one line with its LoRA's strength at each step.

**Step windows: `control_end`, `style_start`, `style_end`.** The node samples in one run (one KSampler), and each feature is on in a window of its steps:

- a control (depth or pose: its LoRA, its map and, for pose, the `kv_cache`) runs the first `steps × control_end` steps, rounded, at least 1. At 8 steps, 0.5 is steps 1 to 4. With `control` `none` it is not used.
- the style (its LoRA and its image) runs from step `steps × style_start` to step `steps × style_end`, both rounded: at 8 steps, 0.25 and 1 are steps 3 to 8. A window that leaves the style no step stops the node with an error. With `style` off they are not used.

A feature on in every step is merged into the weights, as before the windows. A feature on in part of them runs beside the weights (the pack's bypass LoRA engine, as [Scheduled Lora Loader](loaders.md#bc_scheduledloraloader--scheduled-lora-loader)) at its strength inside its window and 0 outside, and the steps outside get the conditioning without its reference image. Each model call's step comes from the run's own schedule, so a second-order sampler's calls between two steps follow their step.

The result matches the earlier two-sampler split (KSamplerAdvanced to `control_end` with the leftover noise, then the rest without the control and without new noise): in float32 on a tiny Krea 2 the latents agree within 1e-4 (`tests/unit/nodes/test_node_krea2_sampler_runtime.py`). At the model's own precision it differs from that split by the merge's rounding only: ComfyUI merges a LoRA's difference in float16 on a GPU and rounds the sum to the weight's type (bfloat16, or int8 requantized), while beside the weights the LoRA runs unrounded. Measured on Krea 2 Turbo int8 at 1664 × 2496 (8 steps, `control_end` 0.5, one seed), one run against the split, mean difference in 8-bit levels and the share of pixels more than 8 levels apart: depth 2.9 and 5.8 %, depth + style 2.8 and 5.4 %, depth + style from step 2 2.1 and 3.4 %, pose 8.1 and 23.5 %, pose + style 6.5 and 23.2 %; the same pose, composition and colours, the differences along edges and in fine texture. The pose LoRA merged against beside the weights on the same split alone differs by 9.7 and 23.9 %. With the control to the last step (depth, `control_end` 1) the image is identical to the earlier node's.

Why: both control LoRAs were trained at about 1 megapixel. Run to the last step at 1664 × 2496 (4 megapixels, Turbo, 8 steps), the depth LoRA turned the skin orange and over-contrasted with exaggerated freckles and pores, and the pose LoRA saturated the colours and coarsened the texture; a lower `control_strength` kept that damage and lost the pose. The composition and the pose are set in the first steps, so the control is handed over once they are: from the first half on, the image keeps the colour and texture of a run without control (measured on the skin against that run: RGB 165 / 129 / 109 without control, 152 / 122 / 103 depth to the end, 157 / 126 / 109 depth with `control_end` 0.5) and still holds the control. The images: 3 seeds, 1664 × 2496 and 832 × 1248, `control_end` 0.375, 0.5 and 1, `control_strength` 0.6, 0.8 and 1.0 (Turbo int8, 8 steps, cfg 1, euler / simple).

**Pose: what was wrong before.** The pose LoRA ran without `kv_cache` and its map was a 1 megapixel reference latent. Without `kv_cache` (the LoRA was trained with it) the map leaked into the image as black blobs and coloured patches; with `kv_cache` but a 1 megapixel map behind a larger latent, the map covered only the latent's top-left part (core gives a reference the image's y / x positions from 0) and a second person appeared there. The pose map was also stretched to the latent's aspect ratio; it is now drawn on the photo fitted (cover, centre crop) as the depth map is.

**Recommended:** depth with `control_end` 0.5 and `control_strength` 1.0, at any size up to 1664 × 2496 (1 megapixel is not needed); at 0.8 it held as well as at 1.0 (3 seeds).

**Pose is not fully tested and not reliable above 1 megapixel.** The blobs and the second person are gone, but at 1664 × 2496 the pose is still misread at times (an arm over the head where the map has it down), and the person comes out smaller in the frame than at 1 megapixel, where the same seed followed the map. Whether the pose LoRA can hold a pose at 4 megapixels is open.

**Step reuse.** ComfyUI re-runs the whole node when any widget changes, so the node keeps the last result of each step and reuses it while the inputs that decide it are unchanged, with a log line (`Krea 2 Sampler: <step> reused (inputs unchanged)`: `depth map` or `pose map`, `prompt encode`, `style-only encode`, `sampling`, `decode`). The order on the model and the outputs are a fresh run's.

| Step | Run again when one of these changes |
|---|---|
| depth / pose map | `control_image`, `control`, the latent's size |
| prompt encode | `clip`, `vae`, `positive`, the references the steps use (`style_image` with `style` on, the pose map, which steps get them: `steps`, `control_end`, `style_start`, `style_end`), `cfg` across 2, `negative` at cfg 2 or more |
| style-only encode (the `positive` output, when the sampling has none) | `clip`, `vae`, `positive`, `style`, `style_image` |
| sampling | `model`, `latent`, the prompt encode, `vae` and the depth map (depth), `seed`, `steps`, `cfg`, `sampler_name`, `scheduler`, `control`, `control_strength`, `control_end`, `style`, `style_strength`, `style_start`, `style_end` |
| decode | the sampling, `vae` |

`degrid` and `preset` reuse all five; a sampling widget reuses the map and, while the references stay the same, the encodes. An input counts as unchanged when it is the same upstream output (ComfyUI passes an unchanged output as the same object): a new output with the same content runs the step again. Like ComfyUI's own output cache, the reuse relies on no node writing into an output it was given. Only the last of each is kept, in RAM until the next run replaces it: the map (three floats per pixel at the latent's pixel size: 12 MB at 1024 × 1024), the conditioning, the latent (about 1 MB at 1024 × 1024), the decoded image (12 MB at 1024 × 1024), and the conditioning, latent and image inputs they were made from.

**Pose and style together** (untested since this change): the style image is Picture 1 and the pose map Picture 2. The `kv_cache` the pose LoRA needs is put on the pose map only (Krea 2 Ostris Edit Model Patch's `kv_cache` with its first reference left out): the style image stays in core's own pass, as the style LoRA was trained (Comfy-Org's style reference workflow has no `kv_cache`), with RoPE index 1, and the pose map is cached with index 2. Before, the `kv_cache` took both, and in one test at 1664 × 2496 the style came through weaker than with depth and style.

**The outputs for a detailer** (Face Detailer, say) carry the style only, since a control does not fit a detailer's crop: `model` is a second clone of the input with Krea 2 Shift and the style LoRA (no depth, no pose LoRA); `positive` is the positive with the style reference only (no pose map), and `negative` its negative (below cfg 2 that positive zeroed out). That positive is the sampling one of the steps without the pose map when the run has such steps; otherwise (pose on in every step, or the style off where the pose is) it is an encode of its own, run only when `positive` is linked, or `negative` below cfg 2. `model` carries the style LoRA at `style_strength` merged, without `style_start` / `style_end`. `image` is not decoded, and `positive` and `negative` come out empty, when nothing is connected to them ([Unused outputs](unused-outputs.md)).

**The LoRA files**, the pack's own names in ComfyUI's `loras` folder: a file present there is used as it is; a missing one is downloaded there from `https://huggingface.co/beycanai/image-models/resolve/main/loras/krea_2/<name>`, which mirrors the source unchanged, and every file is checked from its header for its kind (as [Krea 2 Control](#bc_krea2control--krea-2-control)'s files; the style file must be a plain LoRA, `lora_A` / `lora_B` keys only).

| Feature | File | Source |
| --- | --- | --- |
| `depth` | `loras/krea_2/krea2_depth_controlnet.safetensors` | Patil/Krea-2-depth-controlnet, `depth-control-lora.safetensors` (Krea 2 Community License) |
| `pose` | `loras/krea_2/krea2_pose_controlnet.safetensors` | thedeoxen/Krea-2-pose-controlnet, `krea2_turbo_openpose_controlnet.safetensors` (Apache-2.0) |
| `style` | `loras/krea_2/krea2_style_reference.safetensors` | Comfy-Org/Krea-2, `loras/krea2_style_reference.safetensors` (Krea 2 Community License) |
