# SeedVR2

## `BC_SeedVR2FramingDownscale` — SeedVR2 Framing Downscale

`image` (`IMAGE`, the original image or batch), `sam3_model` (a SAM 3 checkpoint under `models/checkpoints`; the default `sam3.1_multiplex_fp16.safetensors` is downloaded on first use; a checkpoint that is not SAM 3 stops the run with an error naming it), widgets below → `downscale_factor` (`FLOAT`, wire to *SeedVR2 Resize* or *SeedVR2 Preprocess (Compact)* `downscale_factor`), `face_fraction` (`FLOAT`, the measured face size, to see why).

A lower `downscale_factor` gives SeedVR2 more to restore, so more skin texture, but it also shrinks the face SeedVR2 sees, and a face that is small in the frame comes out changed. This node picks the factor from the face size: SAM 3 finds the faces (prompt `face`, up to four per frame, boxes only), and the height of the tallest box divided by the image height is `face_fraction`.

| `face_fraction` | shot | `downscale_factor` |
| --- | --- | --- |
| `close_up_min_face` (`0.3`) or more | close-up | `close_up_factor` (`0.5`) |
| `medium_min_face` (`0.18`) or more | medium | `medium_factor` (`0.75`) |
| below `medium_min_face` | far | `far_factor` (`1`: no downscale, the face is left as it is) |
| no face found | — | `no_face_factor` (`1`), with a warning in the log |

The four factors and the two bounds take `0.01`–`1`; `medium_min_face` must be below `close_up_min_face`, or the node stops with an error before SAM 3 runs. `detection_threshold` (default `0.5`, `0`–`1`) is SAM 3's. The node logs the fraction, the band and the factor on every run. A batch gets one factor, from its tallest face over every frame, because Resize takes one factor; the frames are detected four at a time.

The factors follow what was seen on SeedVR2 image upscales: a close-up at `0.5` looks best (`1` looks plastic), a medium shot at `0.75`, and a far shot at `0.5` changes the face. The two bounds are uncalibrated estimates. SAM 3's face box measured `0.37` of the image height on the chest-up shot of those observations, `0.24` on the thigh-up one and `0.14` on the knee-up one, and each bound sits between two neighbours (their geometric mean, rounded). On an image 1024 px tall the bounds keep the face at 138 px or more after the downscale (`0.18 × 1024 × 0.75`; `0.3 × 1024 × 0.5` = 154), between the 70 px face that changed and the 184 px one that held. The fraction does not see the resolution: the same fraction is twice the pixels at twice the height, so a high-resolution far shot may stand a lower factor than a low-resolution one.

**Measurement reuse.** ComfyUI re-runs the whole node when any widget changes, so the node keeps its last face measurement and reuses it while the inputs that decide it are unchanged, with a log line (`SeedVR2 Framing Downscale: face measurement reused (inputs unchanged)`). The outputs are a fresh run's.

| Step | Run again when one of these changes |
|---|---|
| face measurement (SAM 3 on every frame) | `image`, `sam3_model`, `detection_threshold` |

The two bounds and the four factors reuse it. An image counts as unchanged when it is the same upstream output (ComfyUI passes an unchanged output as the same tensor): a new output with the same pixels measures again. Only the last measurement is kept: one number.

## `BC_SeedVR2Resize` — SeedVR2 Resize

`image` (`IMAGE`, the original frames), widgets `upscale_factor` (default `2`), `downscale_factor` (default `0.5`, `1` = none), `max_resolution` (cap on the longest edge, `0` = none, default `4096`), `emulate_bf16` (default on).

| Output | Type | Value |
| --- | --- | --- |
| `image` | `IMAGE` | the frames SeedVR2 encodes: downscaled, resized, clamped to `[0, 1]`, zero-padded to a multiple of 16, frame count padded to 4n+1 by repeating the last frame; stored as float16 (VAE Encode casts to float16 anyway) — wire to *SeedVR2 VAE Encode* (video) or *VAE Encode (Tiled)* (single image) |
| `reference` | `IMAGE` | the colour-correction reference: float32 resize of the same frames stored as float16, cropped to even width / height, original frame count — wire to *SeedVR2 PostProcess* `original_resized_images` |

One node for the whole input stage of the SeedVR2 graph: `ImageScaleBy(lanczos, downscale_factor)` (PIL LANCZOS on 8-bit, exactly ComfyUI's), then a shortest-edge resize with `resolution = shortest edge of the original × upscale_factor` — `torchvision` `resize` with the shortest edge at `resolution` (the long edge is floored), `BICUBIC` with antialias, a second resize to `round(edge × max_resolution / longest)` when the longest edge exceeds `max_resolution` — then the clamp, the pad to a multiple of 16 and the 4n+1 frame padding. ComfyUI's own scale nodes cannot match the middle step: `bicubic` there is `F.interpolate` without antialias (a different cubic kernel) and *Resize Image* rounds the long edge. The resize runs in bfloat16 on the GPU for the frame that gets encoded and again in float32 on the CPU for the colour reference; with `emulate_bf16` on and a CUDA device, `image` carries the bfloat16-rounded values, otherwise it is a float32 resize. Both outputs are stored as float16 (VAE Encode casts `image` to float16 anyway; the float16 rounding of `reference` moves the colour transfer by ~0.1/255), which halves the RAM a long clip takes. Frames are downscaled and resized four at a time, so a long video batch works and the downscaled clip is never held whole: the two outputs are the only clip-sized tensors. A float16 `image` (8-bit frames stored as float16) is requantized four frames at a time to the float32 `k / 255` it stands for before anything else, so it gives exactly the frames the same clip gives as float32 (float16 `k / 255` is not float32 `k / 255`, and the lanczos, the bfloat16 cast and the reference resize would round it differently); a float32 `image` takes the same path as before.

## `BC_SeedVR2VAEEncode` — SeedVR2 VAE Encode

`pixels` (`IMAGE`, the frames from *SeedVR2 Resize* `image`), `vae` (`VAE`, the SeedVR2 VAE), widgets `tile_size` (default `1024`), `overlap` (default `256`), `temporal_size` and `temporal_overlap` (defaults `64` and `8`; the four of *VAE Encode (Tiled)*; the temporal two are ignored, as they are there for this VAE) → `LATENT` `(1, 16, T', H/8, W/8)`, float32.

The four tile widgets are advanced inputs, as on *VAE Encode (Tiled)*: the frontend keeps them among the node's advanced inputs, hidden until *Show advanced inputs*, unless the setting *Always show advanced widgets on all nodes* is on.

ComfyUI's *VAE Encode (Tiled)* moves the whole clip to the GPU first (after a full float32 `x × 2 − 1` copy in RAM), then encodes it slice by slice, so VRAM grows with the frame count on top of the encoder's fixed working set (over 28 GB for a whole 1080p frame, measured on a 32 GB card): 897 frames at 1080p do not fit a 32 GB card in one tile. This node runs the same slice loop with the same causal memory cache and the same `x × 2 − 1`, but builds each 4-frame input slice on the GPU only when its turn comes; the posterior mode, the crop to the latent size and the `× scaling_factor` follow the native path. VRAM is the encoder's working set whatever the length, and the float32 copy in RAM is gone. Spatial tiling is the native one: the same tile grid, cosine blend on the latent grid and count normalisation as `tiled_vae`, tile by tile with one causal cache at a time, the blend accumulated in float32 in RAM in the latent the node returns; a `tile_size` that covers the frame means one tile and no blend. The slice length, whether the encoder's spatial-only head takes a slice at once or a frame at a time, and where the causal caches live are ComfyUI's own plan for the tile (its `_plan_pass`, on its figures and the free VRAM, as its *VAE Encode* plans), so the latent is ComfyUI's (the unit tests run the node on ComfyUI's real VAE). `tests/parity_seedvr2_video.py --vae … --tile …` checks it against `VAE.encode_tiled` on the GPU (expected: identical latent) and prints both peak VRAMs.

## `BC_SeedVR2ChunkSize` — SeedVR2 Chunk Size

`latent` (`LATENT`, the encoded clip: *SeedVR2 Preprocess (Compact)* or *SeedVR2 VAE Encode* `latent`), widget `safety_margin` (default `0.64`) → `frames_per_chunk` (`INT`).

The longest chunk ComfyUI's SeedVR2 sampler can take on this card. Set *Split SeedVR2 Latent*'s `chunking_mode` to `manual` and wire `frames_per_chunk` into its `frames_per_chunk` socket (it appears with `manual`). Split's own `auto` budgets the memory free when it runs with a law fitted on the 3B, and ran out of memory on both cards measured (at 1080p, 281 frames on an RTX PRO 6000).

The pick is the largest 4n+1 chunk, at most the clip's frames, with

    8.36 GiB + 0.6075 GiB × megapixels × latent frames × (1 + safety_margin)  ≤  the card's total memory

where the megapixels are the DiT's frame (8 × 8 per latent cell, so 2.09 for 1088x1920) and a chunk of `n` latent frames is `4(n − 1) + 1` pixel frames. The line is the 5090's KSampler allocated peaks at 21 to 57 frames per chunk (7B int8, 1080p, dynamic VRAM, cudaMallocAsync). The card is ComfyUI's total for its device (on CUDA the driver's total, what an out-of-memory message calls the device limit), not the memory free when the node runs, so the pick is the same on every run of a card. With the Process Monitor off (on, it inflated every figure of those runs) the line holds: its part per frame is the allocator's reserve to within 3% (13.5 GiB at most at 41 frames over the 23 chunks of a 901-frame clip, 18.44 at 57, 19.72 at 61), its fixed part the DiT's resident weights and the CUDA context. `safety_margin` 0.64 picks the longest chunks measured on a long clip, 41 at 1080p on a 32 GB card and 161 on a 96 GB one. On the 5090, 0.2 would pick 57 and 0.1 61, both measured to run on an 81-frame clip; the same margins give 221 and 245 on the 96 GB card, not measured yet. The sampler is about a tenth of the upscale's time (95 s of 1017 for 901 frames at 41) and its cost grows with the frames, not the chunks, so a longer chunk saves little. Raise the margin if a chunk runs out of memory; lower it to try longer chunks.

| card (device total) | 720p → 1080p (DiT 1088x1920) | 1080p → 4K (DiT 2160x3840) |
| --- | --- | --- |
| 24 GB (23.65 GiB) | 25 frames | 1 frame |
| 32 GB (31.36 GiB, 5090) | 41 | 5 |
| 48 GB (47.50 GiB) | 69 | 13 |
| 96 GB (94.97 GiB, RTX PRO 6000) | 161 | 37 |

41 and 161 are the longest chunks measured to run on those cards' long clips. The law is the 7B's; the 3B is narrower, so it gets the same, shorter-than-needed chunks. The node logs the card, the megapixels, the margin and the pick. A card that holds no latent frame gets 1 frame and a warning.

## `BC_SeedVR2VAEDecode` — SeedVR2 VAE Decode

`samples` (`LATENT`), `vae` (`VAE`, the SeedVR2 VAE), widgets `tile_size` (default `1024`), `overlap` (default `256`), `temporal_size` and `temporal_overlap` (defaults `64` and `8`; the four of *VAE Decode (Tiled)*; the temporal two are ignored, as they are there for this VAE; all four advanced inputs, as on *SeedVR2 VAE Encode*) → `IMAGE` `(B×T, H, W, 3)`, float16, `[0, 1]`.

ComfyUI 0.47.0's *VAE Decode (Tiled)* on the SeedVR2 VAE moves the whole latent to the GPU, then decodes tile by tile and writes each decoded slice into a float32 buffer in RAM (`tiled_vae`), so its VRAM no longer grows with the frame count. Older versions (ComfyUI 0.37) decoded the whole clip in one call and kept every decoded frame on the GPU until the end (`slicing_decode` collected the slices and `torch.cat`ted them): a 32 GB card topped out near 190 frames at 1080p. This node runs the same slice loop with the same causal memory cache, the same `/ scaling_factor`, even crop and `(x + 1) / 2` clamp, moves each decoded slice to RAM as soon as it exists, and keeps the latent in RAM too: each slice of each tile goes to the GPU only when its turn comes. VRAM is then the decoder's working set for one tile and its plan (below), whatever the length; the clip length is bounded by RAM instead. The frames are stored as float16, which is what the float16 VAE produced — the native node only upcasts them. Spatial tiling is the native one (same latent-grid tiles, same pixel-grid cosine blend and count normalisation as `tiled_vae`), tile by tile with one causal cache at a time; the blend is accumulated in float16 in the output itself and normalised in place in float32 per 4-frame chunk, so the clip is in RAM once and the result equals the native tiled decode within float16 rounding. `tests/parity_seedvr2_video.py --vae … --tile …` checks it against `VAE.decode_tiled` (expected: equal after rounding to float16) and prints both peak VRAMs.

Both VAE nodes check the free VRAM against the working set first and, when it is short, unload every other model (the DiT is staged in RAM by ComfyUI and reloads on demand); ComfyUI's own loader will not evict one "dynamic" model for another, which is what made the native decode fail next to a resident DiT. With enough VRAM nothing is unloaded.

Sizing: `tile_size` 0 (auto) and the VRAM both nodes make room for come from ComfyUI's own figures (`comfy/ldm/seedvr/constants.py`: encode 576 MiB + 2,550 bytes per tile pixel, decode 384 MiB + 3,150, times ComfyUI's eager factor for a VAE that is not fp16), so a 1080p frame runs as one tile on a 24 GB card. Then each node plans its pass as ComfyUI 0.47.0 does, from the free VRAM: how many latent frames a slice takes, whether the VAE's spatial-only head (encode) or tail (decode) runs a slice at once or a frame at a time, and whether the causal caches stay on the GPU (under ComfyUI's memory compiler) or in host memory. The encode keeps that plan. The decode keeps it too, except where ComfyUI would run the tail a frame at a time and one latent per slice with the tail at once fits (an fp16 VAE with ComfyUI's compiler on: 900 MiB + 13,500 bytes per pixel and 1 GiB to spare, measured on a 5090: 27.0 GiB at 1088x1920, flat in the clip length): a 1080p decode on a 32 GB card, 453 frames in 133 s against ComfyUI's plan's 154 s, nearer a float32 decode (74.2 against 72.6 dB PSNR). A card short of that (24 GB) runs ComfyUI's plan. Each node logs its plan in one line (`SeedVR2 VAE Decode: 1 latent(s) per slice, tail at once, caches compiled on the GPU (29.4 GiB free)`).

Measured on a 5090 (32 GB, 92 GB RAM), 720p → 1080p, 7B int8 DiT, both tiles 1024/256: 901 frames (30 s at 30 fps) in one piece, 18 min end to end, linear at ~36 s per second of video; ComfyUI 0.37's native tiled decode topped out near 190 frames on the same card. VRAM is flat over the length, RAM is what bounds it (about 61 MB per 1080p frame across the graph's kept outputs, plus a fixed ~13 GB).

Both log their progress next to the progress bar: one line at the start (`81 frames, 6 tile(s), 120 slice(s)` — the tile count shows at once whether `tile_size` covers the frame; each tile size runs its own plan, as ComfyUI plans each tile) and then every 10 s and at the end (`slice 7/120, tile 1/6, frame 29/81, VRAM 26.0 GiB used, 11 s elapsed, ~174 s left`; the VRAM figure is the driver's, what `nvidia-smi` shows).

## `BC_SeedVR2PostProcess` — SeedVR2 PostProcess

`images` (`IMAGE`), `original_resized_images` (`IMAGE`, the reference), widget `color_correction_method` (`lab` / `wavelet` / `adain` / `none`) → `images` (`IMAGE`, float16).

*Post-Process SeedVR2 Output* builds five full-size float32 copies of the clip on the way through (the raw range conversion, the flattening reshape, the result buffer and the add / div / clamp chain), which is what runs a 30-second 1080p clip out of RAM. This node does the same operations in the same order — frame count and size cropped to the reference, `x × 2 − 1`, the colour transfer from `comfy/ldm/seedvr/color_fix.py` on the VAE device, `(x + 1) / 2` clamp, alpha taken from the reference, even crop — one frame at a time into a single preallocated float16 output. The colour maths itself stays float32 per frame, exactly as in the native node. `tests/parity_seedvr2_video.py` checks every method against the native node: equal after rounding to float16 (max difference 2.4e-4, a sixteenth of an 8-bit step).

## Compact: `BC_SeedVR2PreprocessCompact`, `BC_SeedVR2PostProcessCompact`

Menu `BCNodes/seedvr2/compact`. The same chain as *SeedVR2 Resize* → *SeedVR2 VAE Encode* → sampler → *SeedVR2 VAE Decode* → *SeedVR2 PostProcess*, in two nodes with no clip between them. ComfyUI keeps every node's outputs until the prompt ends, so today's chain holds Resize's `image` and `reference` and Decode's frames to the end next to the result; the compact pair holds the result only.

### `BC_SeedVR2PreprocessCompact` — SeedVR2 Preprocess (Compact)

`image` (`IMAGE`, the original frames), `vae` (`VAE`, the SeedVR2 VAE), the widgets of *SeedVR2 Resize* (`upscale_factor`, `downscale_factor`, `max_resolution`, `emulate_bf16`) and of *SeedVR2 VAE Encode* (`tile_size`, `overlap`; the two temporal widgets, which this VAE ignores, are left out), with the same names and defaults, except that `tile_size` takes `0` (auto, the default; see *Auto tile* below). `tile_size` and `overlap` are advanced inputs, as on *SeedVR2 VAE Encode*.

| Output | Type | Value |
| --- | --- | --- |
| `latent` | `LATENT` | what *SeedVR2 VAE Encode* gives for *SeedVR2 Resize* `image` — wire to the sampler |
| `plan` | `SEEDVR2_PLAN` | the resize settings and the output size, a few numbers — wire to *SeedVR2 PostProcess (Compact)* `plan` |

Resize's `image` (the padded float16 clip) exists only inside the node, while it is encoded; the colour reference is not made here.

**RAM check.** `ram_check` (optional `BOOLEAN`, default on; a saved workflow without it runs with the check on). Before any resize or encode the node estimates the RAM the compact chain will hold for this clip and compares it with what the process can use: the container's memory limit when one binds, else the machine's RAM (the Process Monitor's RAM source). The estimate is a fixed 13 GiB (ComfyUI, the DiT staged in RAM and the VAE, from the measured 7B int8 run below) plus the larger of two peaks, from the real tensor sizes: inside this node the original frames, the padded float16 clip and the latent; at the end the original frames, *PostProcess (Compact)*'s float16 output and four latents (the encoded one, the Split's chunks, the sampled chunks, the merged one), which ComfyUI keeps until the prompt ends. At 720p → 1.5x that is 25.6 MB per frame with float32 frames as *Load Video* gives them, at 2x 36.9 MB (computed). Above the limit the node stops with the estimate, the limit and what to do (split the clip into parts or use a machine with more RAM); with `ram_check` off it warns and runs. Above 85 % of the limit it warns; below, one info line. Every line says it is an estimate: other nodes and other models in the workflow are not counted.

### `BC_SeedVR2PostProcessCompact` — SeedVR2 PostProcess (Compact)

`samples` (`LATENT`, the sampler's), `vae` (`VAE`), `image` (`IMAGE`, the same original frames), `plan` (`SEEDVR2_PLAN`), widgets `color_correction_method` (`lab` / `wavelet` / `adain` / `none`), `tile_size` (`0`, auto, by default), `overlap` (both advanced inputs, as on *SeedVR2 VAE Encode*) → `images` (`IMAGE`, float16).

The decode writes only the frames, rows and columns the output keeps into the output buffer (the 4n+1 frames and the pad to 16 are decoded, never stored), and each frame is colour-corrected in place there. Its reference is rebuilt from `image` four frames at a time with Resize's own code, so it is Resize's `reference`; `none` builds none. A float16 `image` is requantized to `k / 255` first, as in Resize. The node stops with an error when `image` is not the batch the plan was made from.

### Auto tile

`tile_size` `0` (the default of a new compact node) picks the tiling that computes the fewest pixels and fits the card. The tile's two sides are chosen separately (multiples of 32), so a 1088-high frame can run in full-height strips instead of two rows of squares; the work counted is every tile in full, the overlaps computed twice included. Among tilings with the same work it takes the fewest tiles, then the smallest working set. The working set is the VAE's own estimate for the largest tile, the one both nodes compare with the free VRAM before they run (ComfyUI's figures for an fp16 VAE: the encoder 576 MiB + 2,550 bytes per tile pixel, the decoder 384 MiB + 3,150), and the card is its total less 768 MiB the driver never hands out (a 5090 shows 30.7 of its 31.36 GiB free with every model unloaded). The `overlap` stays the one set: a side that does not cover the frame is at least twice it (*VAE Decode (Tiled)* would cut the overlap of a tile under four overlaps to a quarter; the auto tile never does). The tiles are the ones `tiled_vae` makes for that (rows, columns) tile and blend the same way; when no tiling keeping the overlap fits, the largest square that does, as a typed `tile_size` runs. Any other `tile_size` is a square tile as before, so a saved workflow runs as it did.

| card | frame | encode: tile, tiles, pixels computed, working set | decode: tile, tiles, pixels computed, working set |
| --- | --- | --- | --- |
| 24 GB (23.65 GiB) | 1088x1920 | one tile, 2.09 M, 5.5 GiB | one tile, 2.09 M, 6.5 GiB |
| 24 GB | 2160x3840 | one tile, 8.29 M, 20.3 GiB | 2048 x 2176, 2, 8.85 M, 13.4 GiB |
| 32 GB (31.36 GiB) and up | 1088x1920 | one tile, 2.09 M, 5.5 GiB | one tile, 2.09 M, 6.5 GiB |
| 32 GB and up | 2160x3840 | one tile, 8.29 M, 20.3 GiB | one tile, 8.29 M, 24.7 GiB |

Tiles are width x height.

### Same output, less RAM

The pair gives the frames today's chain gives, bit for bit (`tests/unit/pipelines/test_pipe_seedvr2_compact.py`: every colour-correction method, downscale 0.5 / 0.75 / 1, upscale 1.5 / 2, padded frame counts and sizes, one tile and tiled; at 720p → 1080p with ComfyUI's own colour transfers as well).

What the output cache holds at the end, per frame of 720p → 1080p (`upscale_factor` 1.5, original frames float32 as *Load Video* gives them): today 11.1 MB of original + 12.5 (Resize `image`) + 12.4 (`reference`) + 12.5 (Decode) + 12.4 (PostProcess) + 1.0 (the encoded and the sampled latent) = 62 MB; compact 11.1 + 12.4 + 1.0 = 24.5 MB. For 902 frames that is 56 GB against 22 GB. The peak inside Preprocess (Compact) is the original, the padded clip and the latent: 24.4 MB per frame.

With `downscale_factor` below 1 the lanczos downscale runs twice per frame (once in each node; today Resize runs it once for both of its outputs), about 20 ms per 720p frame of CPU work. PostProcess (Compact) builds each four-frame reference chunk on a worker thread while the frames before it are decoded or colour-corrected, so that pass costs no measurable wall time: at 720p → 1080p on the CPU (stand-in VAE, ComfyUI's colour transfers) the compact chain measured within 2% of today's time or faster with `lab`, `wavelet` and `adain`, and 11–19% faster with `none`, which builds no reference.

