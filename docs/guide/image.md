# Image

Half-precision input (float16 or bfloat16, e.g. BCVideoNodes' Load Video or SeedVR2 PostProcess): Image Scale By Aspect Ratio, Image Resize, VAE DeGrid, Depth Anything, Pose Detection, Kandinsky Image Upscale, Skin Texture and Frequency Merge read it a frame at a time as float32 and work in float32; float32 input works as before. A float16 frame whose values all lie within 1/16 of an 8-bit level is 8-bit data (Load Video's) and is read as those levels, exactly its float32 source; any other half frame as its exact values. Image Scale By Aspect Ratio, Image Resize, VAE DeGrid, Depth Anything, Pose Detection, Kandinsky Image Upscale and Skin Texture give their outputs in the input's dtype, Frequency Merge in its two inputs' promoted dtype ([below](#bc_frequencymerge--frequency-merge)).

The 8-bit conversions (Save Image, Save Image With Caption, Social Media Export, the lanczos resizes) read a half frame the same way, then convert as for float32, so an 8-bit clip given as float16 gives exactly the uint8 of its float32 source: float16(1/255) x 255 is 0.99998, which a plain cast truncates to 0. A bfloat16 value gets 1/2 added before the truncation (its error on a level is up to 0.498).

Image Scale By Aspect Ratio, Image Resize, VAE DeGrid, Pose Detection and Skin Texture leave out an image or mask output that nothing is connected to: [Unused outputs](unused-outputs.md).

## `BC_ImageScaleByAspectRatio` — Image Scale By Aspect Ratio

`image` (`IMAGE`, optional), `mask` (`MASK`, optional), widgets `aspect_ratio` (`original` / `custom` / `1:1` / `3:2` / `4:3` / `16:9` / `2:3` / `3:4` / `9:16`), `proportional_width` and `proportional_height` (the `custom` ratio), `fit` (`letterbox` / `crop` / `fill`), `method` (`lanczos` / `bicubic` / `hamming` / `bilinear` / `box` / `nearest`), `round_to_multiple` (`8` … `512` / `None`), `scale_to_side` (`None` / `longest` / `shortest` / `width` / `height` / `total_pixel(kilo pixel)`), `scale_to_length` (default `1024`), `background_color` (default `#000000`, the letterbox fill).

| Output | Type | Value |
| --- | --- | --- |
| `image` | `IMAGE` | `(B, H, W, 3)` |
| `mask` | `MASK` | `(B, H, W)`; zeros of the output size when no usable mask came in |
| `original_size` | `BOX` | `[width, height]` of the input |
| `width` | `INT` | output width |
| `height` | `INT` | output height |

The aspect ratio fixes the shape, `scale_to_side` and `scale_to_length` fix the size (fractions truncated), then both sides are rounded **up** to `round_to_multiple`. `letterbox` fits the whole image inside and pads with `background_color`, `crop` centre-crops to the target ratio, `fill` stretches. Images and masks are resampled in float32 with the chosen PIL filter (one PIL float image per channel), never through 8 bit, so settings that change nothing return the input's values and a soft mask keeps its fine values; the result is clipped to [0, 1], as lanczos and bicubic overshoot at hard edges.

Two things worth knowing: no output is ever `None` — the `MASK` with no mask wired, or ComfyUI's 64×64 placeholder mask, is `torch.zeros((B, H, W))`; the `IMAGE` of an empty batch is an empty batch of the output size, and with no image wired (a mask alone) the node the `IMAGE` output feeds stops with a message — and a mask that does not match the image size, or no image and no mask at all, raises.

## `BC_ImageResize` — Image Resize

`image` (`IMAGE`), widgets `width` and `height` (`0..16384`, default `512`), `upscale_method` (`nearest-exact` / `bilinear` / `area` / `bicubic` / `lanczos` / `nvidia_rtx_vsr`), `keep_proportion` (default `stretch`, below), `pad_color` (default `0, 0, 0`), `crop_position` (`center` / `top` / `bottom` / `left` / `right`), `divisible_by` (`0..512`, default `2`); optional `mask` (`MASK`) and `device` (`cpu` / `gpu`).

| Output | Type | Value |
| --- | --- | --- |
| `IMAGE` | `IMAGE` | the resized batch |
| `width` | `INT` | output width |
| `height` | `INT` | output height |
| `mask` | `MASK` | the mask resized with the image; without one, in a pad mode the padding (`1` = padding; all `0` when the image fills the output), in any other mode a `(1, 64, 64)` zero mask |

| `keep_proportion` | Output |
| --- | --- |
| `stretch` | exactly `width × height`; a `0` keeps that side of the source |
| `resize` | the largest size inside `width × height` at the source aspect; a `0` side is free |
| `total_pixels` | `width × height` pixels at the source aspect |
| `crop` | `width × height`; the source is first cropped to that aspect, the window placed at `crop_position` |
| `pad` | exactly `width × height` (a `0` side: the image's at the source aspect), the image resized to the largest size inside it at the source aspect, placed at `crop_position` and padded with `pad_color` |
| `pad_edge` | as `pad`; the padding is the mean of the image's first / last row and column |
| `pad_edge_pixel` | as `pad`; the edge pixels are repeated outwards |
| `pillarbox_blur` | as `pad`; the padding is the frame itself scaled to cover, blurred, 20 % desaturated and dimmed to 35 % |

`divisible_by` (`0` or `1` = off) rounds once per family: the other modes floor both sides to a multiple of it; a pad mode rounds its output up to it, and the image is fitted inside that, so a pad mode's output size depends on the widgets alone, never on the source (1000×500 and 1000×501 into 1000×500 at `divisible_by` 64 are both 1024×512; a 2000×1000 image padded to 1000×1000 at 64 is a 1024×512 frame in a 1024×1024 output). `nearest-exact`, `bilinear`, `area` and `bicubic` resample through torch on `device`; `lanczos` through PIL on 8-bit frames, as ComfyUI's own lanczos does, on the CPU only (`gpu` with `lanczos` raises); `nvidia_rtx_vsr` through NVIDIA RTX Video Super Resolution, which needs the `nvidia-vfx` package and an NVIDIA RTX GPU and makes a frame whose sides are multiples of 8: in the other modes both sides are floored to a multiple of 8 and of `divisible_by` together; in a pad mode the image inside the output is rounded to the nearest multiple of 8 that fits, before the padding, so the output is still exactly the pad size (the model itself is not exercised by the tests, which run without one). `pad_color` takes `r, g, b` (all values in 0–1 are scaled by 255, otherwise 0–255), `#rrggbb` / `#rrggbbaa` (the `#` optional), a colour name or one grey value, with one value per image channel (four for RGBA); a value outside 0–255 is an error.

The mask follows the image: scaled bilinearly to the image's size first when it differs, then cropped and resampled with it, padded with its own edge values (`1` around the frame for `pillarbox_blur`). ComfyUI's all-zero 64×64 placeholder counts as no mask.

Frames are processed one at a time into one preallocated output; nothing is split into sub-batches and joined again. Deliberate choices:

- An image already at the output size is returned as is, without a copy; an image or crop window that needs no resampling is not resampled, so `lanczos` does not round it through 8 bit.
- Only an all-zero 64×64 mask is taken as the placeholder; a real 64×64 mask is resized like any other.
- `pillarbox_blur` returns one mask per incoming mask frame, not one per image frame.
- A `pad_color` that cannot be read, or whose value count does not match the image's channels, raises with what to fix instead of padding black; it is read in `pad` mode only, and there whether the image needs padding or not, so a bad colour never depends on the source's size.
- Settings that would give a side of 0 pixels raise.

## `BC_VAEDeGrid` — VAE DeGrid

`image` (`IMAGE`), widgets `enabled` (default on), `mode` (`auto` / `manual`, default `auto`), `limit` (0..1 image units, default `0.02`, about 5 of 255 levels), `skip_when_clean` (default on).

| Output | Type | Value |
| --- | --- | --- |
| `image` | `IMAGE` | the images without the grid, in the input's dtype |
| `removed_grid` | `IMAGE` | what was subtracted, around grey: `0.5 + 0.5 × correction / limit` (grey: nothing removed; black and white: the limit), RGB |
| `report` | `STRING` | per image: the grid strength along x, along y and as a checkerboard in 8-bit levels, and what was done |

Removes the faint 2-pixel grid the Qwen-Image VAE (also Krea 2's) leaves in flat areas such as skin and sky. **Put it right after VAE Decode, before any upscaler or sharpener (SeedVR2 included):** an upscaler makes the grid larger and a sharpener makes it stronger, and neither is then a 2-pixel pattern this node can find.

A pattern of 2-pixel period is three components: columns alternating (+/- along x), rows alternating (along y) and a checkerboard. Per image and channel, in float32:

- **Measure.** Each component's local amplitude is the image multiplied by its +/- pattern, then low-passed (a [1, 2, 1] / 4 filter, which is exactly zero at the Nyquist frequency, so flat areas and ramps give nothing, and a Gaussian of 4 px): a narrow notch at exactly that frequency.
- **Relative to the local content.** Real detail (pores, fabric, hair, edges, thin lines) has energy at that frequency too. A one-pixel line puts the most into the notch for the local energy of its second differences, so each pixel keeps only the share of the estimate that this bound (twice over) cannot explain: all of it on a grid over smooth skin or sky, none where the detail explains it. The grid next to a strong edge or inside strong texture stays, where it is not visible.
- **Correct.** That share is subtracted, each pixel's change clamped to `limit` (`manual`), or to 3 × the grid's RMS where it dominates, never above `limit` (`auto`); the result is clamped to [0, 1]. Alpha passes unchanged.
- **Skip.** With `skip_when_clean`, an image whose measured grid is below a quarter of an 8-bit level on every axis comes back unchanged, bit for bit; a batch of clean images is the input itself. `enabled` off passes every image unchanged.

Near the image edges the shading is extended outwards (reflected, its slope continued), so a grid there is removed to within half a level. On synthetic images (`tests/unit/libs/test_lib_degrid.py`): a grid of 1–2 levels per component on smooth shading comes back within 0.05 levels RMS of the image without it; 2–3 px textures, noise, edges and one-pixel lines without a grid change by less than a quarter of a level. Not yet checked on real Krea 2 or Qwen-Image decodes. A 1024 × 1024 image takes about 0.3 s on a CPU (Apple M-series). Images need at least 27 px a side.

## `BC_JoinImageLists` — Join Image Lists

Concatenates image lists (`INPUT_IS_LIST`) and returns the joined list plus each input's length:

| Output | Type | Meaning |
| --- | --- | --- |
| `Joined` | `IMAGE` list | all inputs, in slot order |
| `Sizes` | `INT` list | length of each connected input |

Slots grow on their own: the node starts with `In1` and `In2`; when both are connected `In3` appears, when `In3` is connected `In4` appears, and so on with no limit. Disconnecting a slot in the middle removes it and renumbers the rest. `In1` and `In2` are required.

The backend accepts any number of `InN` inputs, so API prompts can list `In3`, `In4`, … directly; the frontend part only manages the slots on the canvas.

## `BC_DepthAnythingV2` — Depth Anything

`image` (`IMAGE`), `resolution` (`INT`, default `518`, 14–2044, step 14); optional `model` (default `v2-small`) and `width`, `height` (`INT` sockets, both or neither) → `depth` (`IMAGE`, grayscale in all three channels).

| `model` | Model | Weights, fetched on first use |
| --- | --- | --- |
| `v2-small` | Depth-Anything-V2-Small, this pack's own code | `depth_anything_v2_vits.pth` (~99 MB) into `ComfyUI/models/geometry_estimation/` |
| `v3-small` | DA3-Small, through ComfyUI core | `depth_anything_3_small.safetensors` (137,254,980 B) |
| `v3-base` | DA3-Base, through ComfyUI core | `depth_anything_3_base.safetensors` (541,524,124 B) |
| `v3-mono-large` | DA3Mono-Large, through ComfyUI core | `depth_anything_3_mono_large.safetensors` (1,336,748,056 B) |
| `v3-metric-large` | DA3Metric-Large, through ComfyUI core | `depth_anything_3_metric_large.safetensors` (1,336,748,056 B) |

Size: with `width` and `height` not connected, the depth map's short side is `resolution` and its long side keeps the input's aspect, each side rounded half to even — the size comfyui_controlnet_aux's Depth Anything preprocessor gives for that resolution. Connected, it is exactly `width` × `height` (a ControlNet hint at the latent's pixel size, say): a frame of another aspect is covered with its aspect kept and centre-cropped, as core's ControlNet cuts a hint (`center`). The prediction is resampled once, bilinearly, straight to that size. `resolution` is also the short side the model sees, rounded to a multiple of 14: `518` is the size V2 was trained at; a higher value gives finer edges and costs more memory and time.

Values: relative, normalised per frame (min–max): nearest = white, farthest = black — the convention ControlNet depth models expect, so no invert is needed. V2 predicts relative inverse depth, used as it is. DA3 predicts depth: it is inverted (1 / depth) and clipped to its 2nd–98th percentiles, as the DA3 authors' `visualize_depth` does; the metric model gives no metres here (its scale cancels in the normalisation). The Mono and Metric models' sky (probability ≥ 0.3) is set far, as the authors' forward does.

V2: each frame is preprocessed as the authors' `image2tensor` (resized with its aspect kept so the short side is `resolution` and both sides are multiples of 14, bicubic, ImageNet-normalised). Only Depth-Anything-V2-**Small** (ViT-S) is offered: it is the only Depth Anything V2 size released under Apache-2.0 (Base, Large and Giant are CC-BY-NC). The architecture (DPT head + DINOv2 ViT-S) lives in [`models/depth_anything_v2/arch/`](../../models/depth_anything_v2/arch/) as a plain `nn.Module` — no `transformers`, no xFormers. Attention runs through torch's `scaled_dot_product_attention`, with the same formula and scale as upstream, so the `[heads, N, N]` attention matrix is never built (the memory-efficient kernel on CUDA in fp32, the flash kernel on the CPU). At resolution 1288 on a 9:16 frame (15,089 tokens) that matrix is 5.1 GiB in fp32, and the explicit path held two of them, the scores and their softmax: about 10 GiB (computed). The authors' `depth_anything_v2_vits.pth` (from `depth-anything/Depth-Anything-V2-Small`; downloaded from [`beycanai/Depth-Anything`](https://huggingface.co/beycanai/Depth-Anything), an unchanged copy) is fetched on the node's first run — never at import — through the pack's own downloader, loaded with `torch.load(weights_only=True)`, and kept loaded between runs, under ComfyUI's model management (its free, or another model needing the room, moves it off the GPU; the next run loads it back). fp32 on every device.

DA3: the v3 models run ComfyUI core's Depth Anything 3 — its loader, its preprocessing (`lower_bound_resize`) and its forward, in the dtype core loads the model in, one frame at a time — so they need a ComfyUI with core DA3 (commit 5ece24e7, 2026-06-10); without it the node says to update ComfyUI or choose `v2-small`. The weights are Comfy-Org's repackage (`Comfy-Org/Depth-Anything-3`), downloaded from [`beycanai/Depth-Anything`](https://huggingface.co/beycanai/Depth-Anything) (unchanged copies) into `ComfyUI/models/geometry_estimation/`, the folder core's Load Depth Anything 3 node reads, so the two share them. One model is kept loaded at a time.

Licenses: the Depth Anything V2 and DINOv2 code is Apache-2.0 (see [`models/depth_anything_v2/arch/LICENSE`](../../models/depth_anything_v2/arch/LICENSE)); the V2 Small checkpoint is published under Apache-2.0 by its authors. DA3-Small, DA3-Base, DA3Mono-Large and DA3Metric-Large are Apache-2.0 (the authors' model cards and the Comfy-Org repackage); DA3-Large, DA3-Giant and DA3Nested are CC-BY-NC-4.0 and not offered. No DA3 code is vendored: it is core's, imported at run time.

## `BC_PoseDetection` — Pose Detection

Ported from ComfyUI-BCVideoNodes' Pose Detection, its `pose_model` widget included: the same inputs, defaults, outputs and model files. YOLOv10x finds the person, the pose model gives the 133 COCO-WholeBody keypoints on every frame from the person box (ViTPose-H, or Sapiens2 with ViTPose-H's face), and the pose images (the skeleton on black) are drawn. The types `POSE_CONFIG`, `POSEDATA` and `BBOX` are BCVideoNodes', so its pose consumers (Face Crop, SAM 3.1 Multiplex, the guards) read this node's outputs.

- in: `images`; optional `bboxes` (`BBOX`, one `(x1, y1, x2, y2)` per frame or one for all: the detector is then skipped, and not loaded), `pose_config` (`POSE_CONFIG`), `width`, `height` (`INT` sockets, 1 to 16384, both or neither)
- out: `pose_images` (`IMAGE`), `pose_data` (`POSEDATA`), `bboxes` (`BBOX`, the person box per frame as everything downstream sees it), `key_frame_body_points` (`STRING`: frame 0's nose, neck, shoulders, hips and ankles that reach `draw_threshold` and lie in the frame, in the KJNodes PointsEditor `positive_coords` JSON format)

| widget | default | range | what it does |
|---|---|---|---|
| `body_stick_width` | -1 | -1 to 20 | the body sticks' width; 0 leaves the body out, -1 picks max(int(min(H, W) / 200) - 1, 1) from the size the pose images are drawn at, the official Wan width (2 at 720p) |
| `hand_stick_width` | -1 | -1 to 20 | the hand sticks' width; 0 leaves the hands out, -1 picks half the body's -1 width, at least 1 (1 at 720p) |
| `draw_head` | on | | draws the head keypoints |
| `draw_threshold` | 0.5 | 0 to 1, step 0.05 | a limb is drawn when both its ends reach this confidence; `key_frame_body_points` uses the same threshold; carried in `pose_data` |
| `pose_model` | `ViTPose-H` | `ViTPose-H` or a Sapiens2 model | the pose model (below); the last widget, so a workflow saved before it keeps its widget values and runs ViTPose-H |

With `width` and `height` connected the pose images are drawn at that size directly (a ControlNet hint at exactly the latent's pixel size, say): the keypoints are scaled to it, a frame of another aspect is cut centred first as core's ControlNet cuts a hint (`center`), and a -1 stick width is picked from that size. `pose_data`, `bboxes` and `key_frame_body_points` stay at the frame size. Not connected, the pose images are drawn at the frame size. `pose_images` is not drawn when nothing is connected to it ([Unused outputs](unused-outputs.md)).

The person box. The detector sees every frame resized to 640 x 640. Of the boxes scoring above Pose Config's `detection_threshold`, those whose long side is at least 0.4 of the longest compete and the largest area wins (Wan's rule): a bigger box beats a more confident one, and each frame chooses alone. A frame with no usable box (none above the threshold, or one under 10 px on a side) gets the whole frame as its box, score -1 and 0 persons in `pose_data`, and its pose is cut from the whole frame, far coarser than from a person crop. The persons count is the boxes scoring 0.3 or more, kept as data. Connected `bboxes` count as detections with score 1 and one person each, with no 10 px check; `detection_threshold` is then not read, and one console line says so. They are in the frame's own pixels: a box with no part on the frame (another frame size's coordinates, say) stops the run with an error naming the frame and the box.

`pose_model`: `ViTPose-H` (default) gives every keypoint. `Sapiens2 <model>` runs Meta's Sapiens2 for the body, the feet and the hands on the same person box (YOLOv10x, or the connected `bboxes`), with the same `pose_config`, drawing, `width` / `height` and outputs: Sapiens2 gives the body, feet and hand keypoints on its own 1024x768 crop, mapped to COCO-WholeBody by name, and the 68 face keypoints come from ViTPose-H on the same box, so BCVideoNodes' Face Crop, its guards and `back_view_face` read the same face as with ViTPose-H. The models: `5b int8 convrot`, `5b bf16`, `1b int8 convrot`, `1b bf16`, `0.8b int8 convrot`, `0.8b bf16`, `0.4b int8 convrot`, `0.4b bf16`; `int8 convrot` is the int8 ConvRot quantized file, computing in bf16. ViTPose-H is downloaded and loaded with every `pose_model`, the chosen Sapiens2 file only with it.

Half precision: a float16 or bfloat16 clip is read a frame at a time through the pack's half-frame read (above); the pose images come out in the input's dtype. BCVideoNodes requantizes every half frame to 8-bit levels instead: on an 8-bit float16 clip the two agree.

Models, downloaded on first use into `ComfyUI/models/detection/` (a file already in a folder ComfyUI lists for `detection` is used as it is), the files and folder ComfyUI-BCVideoNodes uses, so the two packs share them:

| model | file | source | license |
|---|---|---|---|
| YOLOv10x, the person detector | `yolov10x_fp32.safetensors` (fp32) | [beycanai/utility-models](https://huggingface.co/beycanai/utility-models), `detection/` | AGPL-3.0 |
| ViTPose-H wholebody | `vitpose_h_wholebody_fp16.safetensors` (fp16) | [beycanai/utility-models](https://huggingface.co/beycanai/utility-models), `detection/` | Apache-2.0 |
| Sapiens2 pose, the chosen `pose_model` | `sapiens2_pose_<size>_<precision>.safetensors` (bf16, or int8 ConvRot computing in bf16) | [beycanai/sapiens2-convrot](https://huggingface.co/beycanai/sapiens2-convrot), top level | Sapiens2 License (Meta) |

`<size>` is `5b`, `1b`, `0.8b` or `0.4b` and `<precision>` `int8_convrot` or `bf16`: one file per Sapiens2 choice ("Sapiens2 1b int8 convrot" is `sapiens2_pose_1b_int8_convrot.safetensors`). They are converted from Meta's `facebook/sapiens2-pose-<size>` checkpoints by ComfyUI-BCVideoNodes' `scripts/convert_sapiens2.py`, the int8 ConvRot ones then quantized with convert_to_quant; the repository's README has the recipe and the licence.

All are native torch modules built from the config in the file's metadata (no `onnx`), loaded once per process under ComfyUI's model management; the full clear drops them. The pose drawing and ViTPose-H's heatmap decoding are Wan2.2's (`libs/pose/wan/`, Apache-2.0); Sapiens2's crop and heatmap decoding are its official UDP pipeline's (facebookresearch/sapiens2). Needs `opencv-python`.

## `BC_PoseConfig` — Pose Config

Optional; without it Pose Detection runs with the measured defaults, which are the values the node shows (BCVideoNodes' defaults). Its widgets are generated from `PoseConfig` in `pipelines/pose.py`:

| widget | default | range | what it does |
|---|---|---|---|
| `min_keypoint_conf` | 0.3 | 0 to 1, step 0.05 | carried in `pose_data`: the keypoint threshold of BCVideoNodes' SAM 3.1 Multiplex `box_keypoint` mode |
| `detection_threshold` | 0.05 | 0 to 1, step 0.01 | the person detector's score below which a box is dropped; not read with `bboxes` connected |
| `box_window` (experimental) | 0 (off) | 0 to 30 | each frame's box widened to the union of the detected boxes within this many frames either side; supplied `bboxes` are widened too |
| `forearm_limit` (experimental) | 0.0 (off) | 0 to 10, step 0.1 | a draw rule (below) |
| `limb_dedup` (experimental) | off | | a draw rule (below) |
| `back_view_face` (experimental) | off | | a draw rule (below) |
| `edge_snap` (experimental) | off | | a box edge within 15% of the box's size from a frame edge is extended to that edge; supplied `bboxes` are snapped too |

`box_window` and `edge_snap` are experimental: in a pose comparison they gave no net gain (the errors moved between frames rather than going away). With both off the box is the detector's raw box, as the official Wan preprocess crops it.

`forearm_limit`, `limb_dedup` and `back_view_face` are draw rules (`libs/pose/draw_rules.py`), experimental: in a diffusion comparison they gave no clear gain, and each can remove a correct part. A part any rule names is left out of the pose images, with one console warning per side and part a rule fired on naming the frames; `pose_data` keeps every keypoint.

- `forearm_limit` (0, off): above 0, a drawn forearm longer than `forearm_limit` times its median drawn length over the clip has its wrist and hand left out (ViTPose puts a wrist it cannot see on the leg or the frame edge).
- `limb_dedup` (off): a hand drawn on the other hand, or a whole arm (elbow, wrist and hand) drawn along the other arm, is left out.
- `back_view_face` (off): a frame seen from behind (the model's left shoulder on the image left of its right shoulder) whose face is not seen (the mean confidence of the 17 jaw-line face keypoints under 0.835) has its nose and both eyes left out; the ears keep the head's place.

## `BC_PoseJitter` — Pose Jitter

One pose in, a sequence of `frame_count` poses out that drifts slowly away from it: the head turns, the torso sways, the arms lift, lower and bend, the knees open and close. The skeleton is turned at its joints in 3D and projected back, so a bone keeps its length and an arm that comes forward gets shorter in the image as it would in a photo. Frame 0 is the input pose exactly.

- in: `pose_data` (`POSEDATA`, Pose Detection's, of one image), `mhr_pose_data` (`MHR_POSE_DATA`, core's Run SAM3D Body Prediction on the same image)
- out: `pose_images` (`IMAGE`, drawn as Pose Detection draws them at its default stick widths, at the image's size), `pose_data` (`POSEDATA`, a pose per frame)

| widget | default | range | what it does |
|---|---|---|---|
| `frame_count` | 81 | 1 to 10000, step 4 | the poses made, the input pose included; the step keeps to the 4n + 1 lengths video models take |
| `strength` | 1.0 | 0 to 3, step 0.05 | scales every movement; 0 repeats the input pose |
| `seed` | 0 | | another seed, another movement; the same seed gives the same one, and a longer `frame_count` continues it |

Where a keypoint is comes from `pose_data`; how far from the camera it is comes from `mhr_pose_data`, whose own position is used only for a keypoint under `pose_data`'s `draw_threshold`. With several people in `mhr_pose_data` the one nearest to the pose is taken. The keypoints' confidences stay the input's on every frame.

The movement. Every joint angle follows its own slow curve: it starts at 0 and eases from one random value to the next over 30 to 60 frames, never past either, so nothing turns back abruptly. The pace is in frames: a short sequence shows only the start of the movement.

The rules, on every frame:

- The feet stay where they are; the legs follow the hips and the knees open or close.
- An elbow never bends backwards or past 150 degrees, and the head stays within 70 degrees of yaw and 40 of pitch from the torso (or where the input has it, when that is further).
- A hand, an elbow or a knee never comes nearer to the torso, the head, a leg or the other arm than the body's thickness, or than it is in the input pose when that is nearer: a hand resting on a thigh can slide or lift, not sink in.
- A hand that touches the body in the input pose moves with what it touches and only a little on its own; two hands that touch stay together.

It runs on the CPU, no model of its own. `pose_images` is not drawn when nothing is connected to it ([Unused outputs](unused-outputs.md)).

## `BC_PoseRetarget` — Pose Retarget

One person taken through the poses of other photos. Each joint turns as it does on the photo and each bone keeps the person's own length, so the proportions stay theirs; the poses between are filled in, as a video model needs them. Frame 0 is the person's own pose exactly.

- in: `pose_data` (`POSEDATA`, Pose Detection's, of one image), `mhr_pose_data` (`MHR_POSE_DATA`, core's Run SAM3D Body Prediction on the same image), `target_mhr_pose_data` (`MHR_POSE_DATA`, the same node on the photos whose poses are taken, one batch)
- out: `pose_images` (`IMAGE`, drawn as Pose Detection draws them), `mask` (`MASK`, one: the area the person covers over the whole sequence), `key_frames` (`STRING`, the frame that rests on each photo's pose, from 1, as Batch Gallery's `preselected` takes them), `pose_data` (`POSEDATA`, a pose per frame)

| widget | default | range | what it does |
|---|---|---|---|
| `frames_per_pose` | 20 | 8 to 400, step 4 | the frames from one pose to the next; the sequence is 1 + photos x this long |

The first 60% of a pose's frames move to it, eased; the rest stay on it, and `key_frames` names the middle of that rest.

- The camera stays the image's. A body turned away from the camera on the photo is turned away here too, but a photo taken from above or below gives a tilted body.
- The feet keep their place: their middle across the image and in depth, the lower one in height. When an ankle is not seen in the image, the hips keep theirs.
- A head that shows its back has no face in `pose_images`.
- `mask` is thick lines on the bones, wide enough for ordinary clothes. It does not know the person's outline in the image: add the person's own mask to it, and grow both for wide clothes or long hair.
- A joint hidden on the photo (a hand behind the back) is drawn as if it were seen.
- With several people on a photo the largest one's pose is taken; a photo with nobody on it stops the run.

It runs on the CPU, no model of its own. `pose_images` is not drawn when nothing is connected to it ([Unused outputs](unused-outputs.md)).

## `BC_KandinskyImageUpscale` — Kandinsky Image Upscale

`image` (`IMAGE`, RGB) → `image` (`IMAGE`, `(B, H × scale, W × scale, 3)`).

| Widget | Default | Range | Meaning |
| --- | --- | --- | --- |
| `model` | `kandinsky_imagesr_2.0_int8_convrot.safetensors` | a file under `models/diffusion_models` (or ComfyUI's legacy `models/unet`) | The transformer. The default is downloaded into `models/diffusion_models` when it is in neither; the official bfloat16 file runs too. |
| `vae` | `kandinsky_imagesr_2.0_vae.safetensors` | a file under `models/vae` | The FLUX.1 VAE the model was trained with; downloaded when missing. Another VAE than a 16-channel 8x one stops the run. |
| `scale` | `x4` | `x1` / `x2` / `x4` | The output's size: 2 or 4 times the input's width and height, or `x1`, the image enhanced at its own size. |
| `creativity` | `4` | 0–8 | How much detail the model adds: the official calibrated levels (below). |
| `overlap` | `0.25` | 0–0.95 | How much neighbouring tiles overlap, as a fraction of a tile (the official default). |
| `attention` | `comfyui` | `comfyui` / `sage` | `comfyui`: ComfyUI's attention, as ComfyUI was started. `sage`: this pack's SageAttention kernel, as [Patch Sage Attention](model.md) applies it with its defaults (mode `auto`, `qk_quant` `auto`, `nan_guard` on, the Triton cache); when it cannot run here the run stops with the reason and how to install it. |

[Kandinsky ImageSR 2.0](https://github.com/kandinskylab/kandinsky-image-sr) (kandinskylab) is a prompt-free one-step super-resolution model: a Kandinsky 5 transformer (50 blocks, 2560 wide) whose empty-text conditioning is baked into per-timestep tables, with the FLUX.1 VAE. Each image of the batch is run in turn, as the official pipeline runs one image:

1. The image is clamped to 0–1 (an image holding NaN or infinity stops the run), padded by repeating its edge to one input tile when smaller, and cut into input tiles of 1024 / scale px (256 at `x4`, 512 at `x2`, 1024 at `x1`), `int(tile × (1 − overlap))` apart, the last one flush with the edge.
2. Each tile is resized to 1024 px with bicubic (at `x1` it is taken as it is), encoded by the VAE (the posterior's mode) and scaled by 0.3611.
3. One transformer call per tile at the creativity's timestep `t` predicts a velocity `v`; the tile's latent becomes `latent − t × v`.
4. Each latent is decoded, weighted by a Hann window (held at 1 on the image's outer edges) and added up; the sum is divided by the summed windows and cropped to the input's size × scale.

The output tile is fixed at 1024 px by the model (its tables were baked for 128 × 128 latents), one tile per transformer call. The tiles of one image go through each step together (every encode, then every transformer call, then every decode), so ComfyUI swaps the VAE and the transformer at most twice per image.

| `creativity` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `x1` | 0.005 | 0.015 | 0.025 | 0.035 | 0.05 | 0.07 | 0.086 | 0.10 | 0.118 |
| `x2` | 0.07 | 0.086 | 0.118 | 0.134 | 0.15 | 0.18 | 0.21 | 0.27 | 0.30 |
| `x4` | 0.17 | 0.1885 | 0.207 | 0.2255 | 0.244 | 0.278 | 0.312 | 0.346 | 0.38 |

The timestep of each level, from the official pipeline. Its older `x1` table is only for an old bundle whose `x1` default is 0.025; this release's is 0.05, so `x1` runs on the table above. Every timestep is one of the 26 the transformer was baked for.

`overlap`: neighbouring tiles are blended where they overlap. At overlap 0 the tiles abut; the official windows leave black seams there, this node weights a side without overlap flat. More overlap means more tiles: slower, the same output size.

Requirements: a CUDA GPU with native bfloat16 (NVIDIA Ampere or newer), as the official model; on any other device the node stops with an error. The transformer runs in bfloat16 as the official model does under bfloat16 autocast: norms, AdaLN and the residual sums in float32, projections, attention and the feed-forward in bfloat16. The output comes back in the input's dtype when that is float16 or bfloat16, float32 otherwise.

Files: the default transformer is the official INT8 ConvRot export and the default VAE the official bundle's FLUX.1 VAE (bfloat16), both downloaded unchanged from [`beycanai/image-models`](https://huggingface.co/beycanai/image-models) into `models/diffusion_models` and `models/vae` on the node's first run. The transformer is built on ComfyUI core's Kandinsky 5 layers and operations, so its int8 layers load as core's quantized weights (int8 matrix multiplication where ComfyUI runs it, else the weights dequantized); the VAE is ComfyUI core's. Both stay loaded between runs under ComfyUI's model management, one transformer file and one VAE file at a time; the Process Monitor's full clear drops them.

Licenses: the Kandinsky ImageSR 2.0 code and weights are MIT (kandinskylab); the FLUX.1 VAE is Apache-2.0 (FLUX.1 [schnell], Black Forest Labs). No Kandinsky code is vendored: the transformer is the pack's own code on ComfyUI core's layers.

## `BC_SocialMediaExport` — Social Media Export

An output node: a full-quality master image in, one platform-ready derivative per ticked platform out, with the **minimum possible cropping** and a controlled, high-fidelity encode — so the platform serves the file as-is instead of re-cropping and re-compressing it. Wire the master into your normal save node *and* into this one; the input passes through untouched on the `images` output and `report` lists one aligned line per (image, platform).

`images` (`IMAGE`), one checkbox per platform (below; `instagram_feed` and `instagram_story` start ticked), widgets `resize_mode` (`crop` / `pad`, default `crop`), `quality` (1–100, default `92`), `allow_upscale` (default off), `filename_prefix` (default `social/export`) → `images` (`IMAGE`, the input as it came in), `report` (`STRING`). A run with no platform ticked stops with an error. The files are written inside ComfyUI's output directory: a `filename_prefix` that leads out (an absolute path, a `..` step, a link) stops the run before any file is written, and a file name that is a link leading out stops it before that file, naming it.

Each platform is an **aspect-ratio band** inside a pixel envelope (`nodes/social_specs.json`, re-read on every execution): a master inside the band is scaled only; outside it, `resize_mode` decides. `crop` trims the minimum on one axis to reach the nearest band edge: a width cut is centred, a height cut takes 40 % from the top and 60 % from the bottom (slightly top-weighted, for faces). `pad` keeps every pixel: the image is centred on a canvas of the nearest band-edge aspect whose background is a cover-scaled copy of the image, blurred by 4 % of the canvas width. Without `allow_upscale` the output is scaled down to fit the envelope, never enlarged. With it the output is scaled to fit the envelope, up or down; where the platform sets `min_w`, a scaled or cropped output is also at least `min_w` wide, past the envelope's height if need be (a padded one is not).

Encoding: JPEG at `quality` with 4:4:4 chroma, progressive and optimized; WebP at `quality`; PNG lossless. Every file carries the sRGB ICC profile and no other metadata (no prompt, no workflow); a Pillow built without littleCMS writes no profile and says so once in the console. A platform with a byte cap steps the quality down by 5 until the file fits, to no lower than 70 (a `quality` of 70 or less is not stepped); a file still over the cap is written anyway and its report line says so. An RGBA image is flattened onto white, a one-channel image made RGB. Files land under `output/` as `<filename_prefix>_<platform>_00001_.<ext>`, numbered by ComfyUI's counter; a `/` in the prefix makes subfolders (the default writes `output/social/export_instagram_feed_00001_.jpg`). `report` is a header plus one line per (image, platform): the image's index, the platform, input → crop → output size, the share cropped, the mode (`scale`, `crop` or `pad`), the final quality, the format and the file size.

The fields of a platform in `nodes/social_specs.json` (keys starting with `_`, such as `_comment` and `_schema`, are not platforms):

| Field | Meaning |
| --- | --- |
| `ar_min`, `ar_max` | The band: the smallest and largest width / height kept without a crop. Equal for a fixed shape. |
| `max_w`, `max_h` | The envelope: the largest output, px. |
| `min_w` | Optional. The smallest width of a scaled or cropped output when `allow_upscale` is on. |
| `format` | `jpg` (when absent; `jpeg` too), `webp` or `png`, in any case. |
| `max_bytes` | Optional. The byte cap; `null` is no cap. |
| `_source`, `_verified`, `_note` | Not read: where the numbers come from, the date they were checked, which ones are estimates. |

Each platform is checked on its own: `ar_min`, `ar_max`, `max_w` and `max_h` must be there, every number field (`min_w` and `max_bytes` too, when given) a number above `0`, `ar_min` no larger than `ar_max`, and `format` one of the values above. A platform that fails keeps its checkbox, whose tooltip and an error line in the console name the platform and the field; a run that ticks it stops with that error before any file is written, and runs that tick only other platforms are not affected. A file that is not valid JSON stops every run with the JSON error; the node still loads, with no platform checkbox and an error line in the console naming the file and the reason.

The platforms the file ships with, all JPEG, checked on 2026-07-23:

| Platform | Band (w / h) | Envelope (px) | `min_w` | Byte cap | Status |
| --- | --- | --- | --- | --- | --- |
| `instagram_feed` | 0.8–1.91 | 1440 × 1800 | 1080 | 8 MiB | Verified. `min_w` is a quality floor (the platform's minimum is 320); 1800 is 4:5 at 1440 wide. |
| `instagram_story` | 0.5625 (9:16) | 1080 × 1920 | 1080 | 8 MiB | Verified. The cap is Instagram's image limit. |
| `x_timeline` | 0.75–2.0 | 2048 × 2048 | – | 5 MiB | Band verified; envelope and cap estimated. |
| `tiktok_photo` | 0.4545–2.2 | 1080 × 1920 | – | none | Band verified; envelope estimated. |
| `tiktok_vertical` | 0.5625 (9:16) | 1080 × 1920 | 1080 | none | A design choice: the full-screen feed shape. Envelope estimated, as `tiktok_photo`. |
| `pinterest_pin` | 0.476–0.6667 | 1000 × 1500 | 1000 | 20 MiB | Verified (2:3 at 1000 × 1500 recommended, pins taller than 0.476 truncated, 20 MB). The band, truncation floor to 2:3, is a design choice. |
| `facebook_feed` | 0.8–1.91 | 1440 × 1800 | 1080 | 30 MiB | Verified. `min_w` is a quality floor (the platform's minimum is 600). |
| `facebook_story` | 0.5625 (9:16) | 1080 × 1920 | 1080 | 30 MiB | Verified. |
| `threads_feed` | 0.01–10.0 | 1080 × 1920 | – | 8 MiB | Band and cap verified; envelope estimated. |
| `bluesky` | 0.5–2.0 | 2000 × 2000 | – | 1,000,000 B | Cap verified; band and envelope estimated. |
| `reddit` | 0.5–1.91 | 1200 × 1600 | – | none | Unverified: every number is an estimate. |

The sources and the reasoning behind each number are in the file's `_source` and `_note` fields. Edit the file to change a platform or add one: a changed value applies on the next run; a new platform gets its checkbox once the page is reloaded, and until then ComfyUI refuses a queued prompt with "Required input is missing".

## `BC_SaveImage` — Save Image

`images` (`IMAGE`), optional `positive_text_opt` / `negative_text_opt` (`STRING`, saved into the job data), no outputs. Widgets, in this order:

| Widget | Default | Meaning |
| --- | --- | --- |
| `filename_prefix` | `ComfyUI` | Fixed text the file name starts with; with a `%` in it, a `strftime` format. |
| `filename_keys` | `sampler_name, cfg, steps, %F %H-%M-%S` | The keys of the file name (below). |
| `foldername_prefix` | empty | Fixed text the folder name starts with, as `filename_prefix`. |
| `foldername_keys` | `ckpt_name` | The keys of the folder name. |
| `delimiter` | `-` | The character between the parts; only the first character is used. |
| `save_job_data` | `disabled` | `disabled` / `prompt` / `basic, prompt` / `basic, sampler, prompt` / `basic, models, sampler, prompt` (below). |
| `job_data_per_image` | off | One `<image>.json` per image instead of `jobs.json`. |
| `job_custom_text` | empty | Free text saved with the job data. |
| `save_metadata` | on | The prompt and workflow embedded in the file (below); ComfyUI's `--disable-metadata` turns it off. |
| `counter_digits` | `4` | 0–8 digits of the counter; `0` writes one fixed name, replaced on every run, and takes one image per batch. |
| `counter_position` | `last` | `last` / `first`: the counter after or before the name. |
| `one_counter_per_folder` | on | Unused, kept for widget order. |
| `image_preview` | on | The saved images listed in the queue / history gallery. |
| `output_ext` | `.webp` | The file format (below). |
| `quality` | `90` | 0–100, used per format (below); `0` is replaced by `90`. |
| `named_keys` | off | `seed=123` instead of `123`. |

Folder and file names are built from comma-separated keys. Each key is one of:

| Key | Gives |
| --- | --- |
| `cfg`, `sampler_name`, `ckpt_name`, any widget name | that widget's value; when several nodes have it, the highest-numbered node wins |
| `13.cfg` | the widget of node 13 (falls back to the search above when node 13 is absent) |
| `ckpt_path`, `lora_path`, `control_net_path` | the folder part of the matching `*_name` widget |
| `resolution` | `WxH` of the first image |
| `%F %H-%M-%S` | `strftime` of the run's timestamp |
| `'text'` | a fixed string, quotes kept |
| `/key`, `./key` | steps into a subfolder before `key`; a bare `/` is a separator |
| `sub/deeper`, `/a/b` | one subfolder per step, each step read as a key or a literal |
| anything else | kept as a literal |

Every folder and file is written inside ComfyUI's output directory, read as the file system resolves it: a `..` step in a key, a prefix or a value, or a link in the output directory that leads out (a folder, an image or job file name), stops the save with an error naming it, before that is read or written (a `jobs.json` that leads out, before any image).

A widget converted to an input and fed by a link takes the value the link brings, followed in the executed prompt the way it reaches the node: through core's primitive nodes (`PrimitiveInt`, `PrimitiveFloat`, `PrimitiveString`, `PrimitiveStringMultiline`, `PrimitiveBoolean`) and the pack's Seed, a chain of them too; Reroutes and the frontend's widget primitives are already gone from that prompt, and a subgraph arrives flattened into it. A value that exists only at run time (another node's output, Seed at `-1`) keeps the key as a literal, with a console line naming the node the link comes from; another node's widget of that name still wins. Each key is looked up on its own: `3.seed` with node 3's seed linked to such a node is the literal, never the value an earlier `seed` key found on another node. Model names lose their `.safetensors` / `.ckpt` / `.pt` / `.bin` / `.pth` extension, floats are trimmed to 10 significant digits, `named_keys` writes `seed=123` instead of `123`, and `*?:"<>|` are dropped. The counter continues from the highest number already in the folder for that name, delimiter and extension, read whole once it has grown past `counter_digits` (`img-1000` at 3 digits); a name that exists anyway is passed over, so no image is written over. `counter_digits` `0` writes one fixed name and replaces it on every run; a batch of more than one image then stops with an error, as its images would overwrite each other. Every folder and image stays inside ComfyUI's output directory: one that would land outside it (a `..` step, a widget value that leads out) stops the save with an error naming it, before anything is written.

`output_ext` lists `.webp` (default), `.png`, `.jpg`, `.jpeg`, `.j2k`, `.jp2`, `.gif`, `.tiff`, `.bmp`, plus `.avif` and `.jxl` when `pillow-avif-plugin` / `pillow-jxl-plugin` are installed. What each format does with `quality` (after a `0` is replaced by `90`):

| Format | `quality` |
| --- | --- |
| JPEG | The encoder quality (4:4:4 chroma, optimized). |
| WebP, JXL | The encoder quality; `100` = lossless. |
| AVIF | The encoder quality, with the writer's 4:2:0 chroma; `100` is its highest quality with full-resolution 4:4:4 chroma, the closest to lossless (the AVIF writers have no lossless mode). |
| JPEG 2000 | Not read by Pillow's JPEG 2000 writer: below `100` the lossy (irreversible) wavelet at Pillow's default rate, so every value below `100` gives the same file; `100` lossless. |
| PNG | Compression level in steps of 20: quality 1–19 level `0`, 20–39 `1`, 40–59 `2`, 60–79 `3`, 80–100 `4` (ComfyUI's own Save Image level; the default 90 and 100 both). PNG is lossless at every level: a lower level writes faster and a larger file, and above `4` zlib takes many times longer for well under 1% smaller files (a 3328×4992 image: level 4 1.5 s, level 6 3.9 s). |
| TIFF, GIF, BMP | Not used. |

With `save_metadata` on (and ComfyUI not started with `--disable-metadata`, which turns it off with a console line), the prompt and workflow go into PNG text chunks or, for WebP, AVIF, JXL, JPEG and TIFF, into the EXIF `Make` and `ImageDescription` tags; JPEG 2000, GIF and BMP get neither. JPEG's EXIF holds at most 64 KB: a larger prompt and workflow stop the save with an error (turn `save_metadata` off or save as PNG / WebP). ComfyUI loads PNG and WebP back into the editor.

`save_job_data` appends an entry per run to `jobs.json` in the folder (or one `<image>.json` per image with `job_data_per_image`): `basic` = prefix + resolution, `models` = checkpoint / LoRAs / VAE / upscale model, `sampler` = seed / steps / cfg / sampler / scheduler / denoise, `prompt` = the two `*_text_opt` inputs or, when neither is wired, the texts found in the prompt: the `positive` / `negative` widgets of an `Efficient Loader` or `Eff. Loader SDXL` node, and the `text` widget behind the `positive` / `negative` links of a `KSampler`, `KSamplerAdvanced` or `UltimateSDUpscale` node (with several such nodes, the last in the prompt wins). The LoRAs are every LoRA name widget in the prompt (`lora_name`, `lora_1` …; a Power Lora Loader row only when it applies: on, at a strength other than 0; `None` left out). A widget fed by a link, a LoRA name's and a prompt text's too, takes the value the link brings, as in the names; one that exists only at run time is left out of the job data, with a console line. A `jobs.json` (or `<image>.json`) that is not valid JSON is kept as `jobs.json.bad-<date-time>`, named in a console line, and a new one is started; one that holds JSON other than an object (`null` too) stops the save before any image is written, naming the file. The file is replaced in one step, so an interrupted write leaves the old one.

`image_preview` only decides whether the saved images are listed in the queue / history gallery. Nothing is ever drawn under the node, so the node keeps the size it was given (`web/js/save_image.js` switches the frontend's output preview off for this node type). Errors while writing raise.

## `BC_SaveImageWithCaption` — Save Image With Caption

`images` (`IMAGE`), optional `caption` (`STRING` input) → `filename` (the last image's file name). Saves each image as a PNG with ComfyUI's own naming, `prefix_00001_.png`, and, with `caption` connected, the caption next to it under the same name, `prefix_00001_.txt`: the layout a training dataset needs. A small node on purpose; Save Image is the one with the name grammar, the formats and the job data.

| Widget | Default | Meaning |
| --- | --- | --- |
| `filename_prefix` | `ComfyUI` | The name before the counter. Takes `%date:yyyy-MM-dd%` and `%Node.widget%` (filled in by the frontend when the prompt is queued, as for ComfyUI's Save Image), `%year%` … `%second%`, `%width%`, `%height%`, `%batch_num%` (the image's index in the batch) and `sub/` folders. |
| `output_folder` | `output` | `output` is ComfyUI's output folder; `output/my_dataset` or `my_dataset` a folder inside it, created when missing; an absolute path only inside it. A folder outside it (an absolute path elsewhere, `..` steps, a link that leads out) is an error naming it. |
| `caption_file_extension` | `.txt` | One of `.txt`, `.caption`, `.json`, `.yaml`, `.yml`, `.md`, `.csv`, `.tsv`, `.xml`, `.log`, `.ini`, `.toml` (the dot may be left out); anything else is an error. |

The counter continues from the files in the folder and never overwrites one: a name whose image or caption file exists already is passed over. Every file lands inside ComfyUI's output directory, read as the file system resolves it: a `filename_prefix` folder or a file name that is a link leading out stops the save before that file is written, naming it. The prompt and the workflow are embedded in the PNG unless ComfyUI runs with `--disable-metadata`. Nothing is drawn under the node.

## `BC_SkinTexture` — Skin Texture

`image` (`IMAGE`); optional `mask` and `exclude_mask` (`MASK`) → `image` (`IMAGE`), `skin_mask` (`MASK`).

| Widget | Default | Range | Meaning |
| --- | --- | --- | --- |
| `sam3_model` | `sam3.1_multiplex_fp16.safetensors` | a file under `models/checkpoints` | The SAM 3 checkpoint; one that is not SAM 3 stops the run with an error naming it. Unused when `mask` is connected. |
| `texture` | `0.35` | 0–1 | The pore field's strength: `0` off, `1` ±6% luminance modulation. |
| `detail` | `0.45` | 0–2 | The gain on the image's own fine detail: `0` off. |
| `pore_scale` | `1.0` | 0.5–4 | The pore size: `1` is about one pixel at a 1024 px long edge, scaled with the image. The detail high-pass scales with it. |
| `feather` | `8` | 0–64 | The mask edge's softening (a Gaussian sigma), px at a 1024 px long edge, scaled with the image; `0` off. |
| `seed` | `0` | 0–2^64 − 1 | The seed of the pore field's noise. |
| `threshold` | `0.5` | 0–1 | SAM 3's detection threshold, for the skin, the exclusions and the face. |

Rendered skin comes out as a smooth gradient, and grain laid on top of it reads as noise over plastic. This node puts a surface under the grain. Inside a skin mask it does two things, both in linear light and both as ratios, so colour is untouched and nothing moves:

- **detail** — boosts the image's own high-frequency luminance (a 2 px high-pass at a 1024 px long edge, scaled with the image) so the fine structure the model did render stops being flat.
- **texture** — multiplies in a synthetic pore field: two band-passed noise octaves at pore scale plus sparse darker pits, unit variance, `1.0` = ±6% luminance modulation. `pore_scale` sets the pore size (1 = about one pixel at 1024 px, scaled with the image).

The mask comes from ComfyUI core's SAM 3 (its checkpoint loader and its SAM 3 detection). The default `sam3.1_multiplex_fp16.safetensors` is downloaded into `models/checkpoints` when missing, from [`beycanai/utility-models`](https://huggingface.co/beycanai/utility-models) (`checkpoints/`, an unchanged copy of `Comfy-Org/sam3.1`'s file); any other checkpoint must already be there. SAM 3 is prompted with `skin` minus `eyes, eyebrows, lips, teeth`; a `face` detection sets the strength — full when the tallest face box spans 30% of the frame height or more, fading linearly as it gets smaller (two small faces far apart count as small faces), full with no face, because pore-scale detail has nowhere to live on a small face; a batch takes its frames' lowest strength. Connect `mask` to skip both detections (body masks from your own SAM 3 prompts, for instance; the strength is then full); `exclude_mask` is subtracted either way; `feather` softens the edge. Highlights get 30% of the effect and black none. The mask that was used, after `exclude_mask` and `feather`, comes out as `skin_mask`.

Order in a still pipeline: Skin Texture → upscale → PostFx grain last. Keep the clean image for I2V; texture and grain are for the published still.

## `BC_FrequencyMerge` — Frequency Merge

`base` (`IMAGE`), `detail` (`IMAGE`, the same size and image count), widgets `split_sigma` (px, default `3`, `0.5`–`64`), `detail_strength` (default `1`, `0`–`2`), optional `device` (`cpu` / `gpu`, default `cpu`) → `image` (`IMAGE`).

The structure, shading and colour of `base` with the fine detail of `detail`:

`image = G(base) + detail_strength × (detail − G(detail))`, clamped to `[0, 1]`,

where `G` is a Gaussian blur with sigma `split_sigma` pixels (reflect-padded at the borders), image by image. Made for two upscales of one image, which line up pixel for pixel — SeedVR2 at `downscale_factor` 1 as `base` (the face stays right, the skin looks plastic) and at a lower factor as `detail` (more skin texture, but a face can change). Two images that do not line up give double edges.

- `split_sigma` sets what counts as fine: a pattern that repeats every 5.3 × `split_sigma` pixels is split half and half, anything finer comes from `detail`, anything coarser from `base`. At `3` the split sits at about 16 px. Keep 5.3 × `split_sigma` well below the size of what must not change (eyes, mouth); raise it to take more of `detail`.
- `detail_strength` `1` takes `detail`'s fine detail as it is; `0` takes none, which leaves the blurred `base`; above `1` it is sharper than `detail`.
- `detail` = `base` gives `base` back (up to float rounding): low + high of one image is the image.
- A Gaussian because it does not ring (an ideal frequency cut-off rings around every edge), it is the same in every direction, and the split is exact.

The merge runs in float32, one image at a time, into one output in the two inputs' promoted dtype: float16 when both are float16 (SeedVR2 PostProcess gives float16), bfloat16 when both are bfloat16, float32 otherwise. A half-precision input is read as the top of this page describes: a float16 image of 8-bit data as its levels (exactly its float32 source), any other as its exact values. Alpha is dropped. Inputs of another size or image count stop the run with an error that says so. A `split_sigma` whose blur (3 × sigma) does not fit inside the image is refused with the largest value that fits. On a CPU, a 3840x2160 image takes 0.3 s at `split_sigma` 3 and 2.5 s at 32, with about 0.5 GB of working memory besides the inputs and the output (Apple M-series CPU).
