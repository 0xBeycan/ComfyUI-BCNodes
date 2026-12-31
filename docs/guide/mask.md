# Mask

Half-precision input (float16 or bfloat16, e.g. BCVideoNodes' Load Video): Mask Fill Holes, MaskGrow, Blockify Mask, Repeat Mask Batch, Draw Mask On Image and BiRefNet Remove Background read it a frame at a time as float32, work in float32 and give their outputs in the input's dtype (Draw Mask On Image and BiRefNet: the image's); float32 input works as before. A float16 frame whose values all lie within 1/16 of an 8-bit level is 8-bit data and is read as those levels, exactly its float32 source; any other half frame as its exact values.

## `BC_IsMaskEmpty` — Is Mask Empty

`MASK` → `BOOLEAN`. `True` when the mask is missing or every pixel is `0`.

## `BC_MaskFillHoles` — Mask Fill Holes

`masks` (`MASK`, optional) → `MASKS`. Fills every fully enclosed hole of each mask in the batch: the mask is quantised to 8 bit, and the background regions that cannot reach the border in 4-connected steps (OpenCV connected components) become foreground. A hole closed only by diagonal steps is filled; a gap touching the border is not enclosed and stays open. Output is hard `0/1`, shape `(B, H, W)`, in a half-precision input's dtype and `float32` otherwise. An empty mask returns `torch.zeros((1, 64, 64))`; no mask (nothing wired, or `None` from the node before) stops the node with an error naming the input.

## `BC_MaskGrow` — MaskGrow

`mask` (`MASK`, optional), widgets `invert_mask` (default `False`), `grow` (`-999..999`, default `4`), `blur` (`0..999`, default `4`) → `mask`.

Optional inversion, then `|grow|` iterations of grey dilation (positive) or erosion (negative) with a cross-shaped 3×3 kernel on the 8-bit mask (OpenCV), then a Gaussian blur of radius `blur` (PIL). Frames are written into one preallocated output. An empty mask returns `torch.zeros((1, 64, 64))`; no mask (nothing wired, or `None` from the node before) stops the node with an error naming the input.

## `BC_DrawMaskOnImage` — Draw Mask On Image

`image` (`IMAGE`, RGB or RGBA), `mask` (`MASK`), `color` (`STRING`, default `0, 0, 0`), `device` (`cpu` / `gpu`, optional) → `images`.

Each frame is blended towards `color` by `m = mask × alpha`: `rgb × (1 − m) + color × m`; an RGBA frame keeps the larger of its own alpha and `m`. `color` is 1 (grey), 3 (RGB) or 4 (RGBA) comma-separated values on one scale for the whole colour, as Image Resize's `pad_color` reads it — 0–1 when every value, the alpha included, is at most 1, otherwise all 0–255 (`255, 1, 0` is red, `255, 0, 0, 0.5` an almost transparent red); a value below 0 or above 255 is an error — or `#rgb` / `#rgba` / `#rrggbb` / `#rrggbbaa`; the alpha is the opacity, `1` when absent. A mask of another size is scaled to the image (nearest), fewer masks than frames repeat in order, extra masks are ignored.

Frames are blended one at a time on `device` into one preallocated output; the inputs are never copied. An empty mask returns the image unchanged, an empty image batch passes through; no mask (`None` from the node before) stops the node with an error naming the input. A colour in another form, and an image that is neither RGB nor RGBA, raise with what to fix.

## `BC_BlockifyMask` — Blockify Mask

`masks` (`MASK`), `block_size` (`8..512`, default `32`), `device` (`cpu` / `gpu`, optional) → `mask`.

Per mask: the bounding box of its pixels above `0` is cut into `side // block_size` blocks per axis (at least one) of equal size, the last row / column of blocks taking the remainder; a block is `1` when any of its pixels is above `0`, everything else is `0`. Integer counts per frame into one preallocated output, returned on the CPU. An empty mask returns `torch.zeros((1, 64, 64))`; no mask (`None` from the node before) stops the node with an error naming the input.

## `BC_RepeatMaskBatch` — Repeat Mask Batch

`mask` (`MASK`), `amount` (`1..4096`, default `1`) → `mask`. The whole batch repeated `amount` times in order (`m0 m1 m0 m1 …`), as ComfyUI's Repeat Image Batch does for images: one allocation, and `amount = 1` passes the input on without a copy. An empty mask returns `torch.zeros((1, 64, 64))`; no mask (`None` from the node before) stops the node with an error naming the input.

## `BC_SAM3Detect` — SAM 3 Detect

Core's SAM3 Detect with the checkpoint picked on the node and loaded inside: `sam3_model` lists `models/checkpoints` and downloads the default (`sam3.1_multiplex_fp16.safetensors`) when it is missing, and the model is the one every BC node that uses SAM 3 runs (Face Detailer, Skin Texture, SeedVR2 Framing Downscale, ComfyUI-BCVideoNodes' tracker): one copy in memory. The prompts are core's: the text in `prompt` (empty by default), and the optional `bboxes` (segment within them) and `positive_coords` / `negative_coords` (points on / off the object, JSON `[{"x": int, "y": int}, ...]` in pixels, Points Editor's format), links only; at least one of them. `threshold`, `refine_iterations` and `individual_masks` are core's. Outputs: `masks` (a union mask per frame, or one per detection) and `bboxes`, as core gives them.

## `BC_BiRefNetRemoveBackground` — BiRefNet Remove Background

`image` (`IMAGE`), `model` (combo) → `IMAGE` (RGBA with alpha = matte, or RGB over a solid colour), `MASK` (the matte, `(B, H, W)`), `MASK_IMAGE` (the matte as an RGB image).

Options, applied to the matte in this order: `sensitivity` (below 1 the matte is amplified, so faint areas count as foreground), `mask_blur` (Gaussian blur of the edges, pixels), `mask_offset` (grow / shrink by one pixel per step), `invert_output` (keep the background instead), `refine_foreground` (hardens the matte edge and scales the colours by it, for cleaner cut-outs on transparent output), `background` (`Alpha` → RGBA output; `Color` → RGB output over `background_color`), `background_color` (colour picker, `#rrggbb`; the picker needs frontend 1.28 or newer — older frontends show the input as a socket and the default `#222222` is used).

The BiRefNet architecture lives in [`models/birefnet/arch/`](../../models/birefnet/arch/) as a plain `nn.Module` and the weights are loaded straight from safetensors — no `transformers`, no `trust_remote_code`, no `timm`.

| Model | Backbone | Inference size |
| --- | --- | --- |
| `BiRefNet-general` (default) | swin_v1_l | 1024 |
| `BiRefNet_512x512` | swin_v1_l | 512 |
| `BiRefNet-HR` | swin_v1_l | 2048 |
| `BiRefNet-portrait` | swin_v1_l | 1024 |
| `BiRefNet-matting` | swin_v1_l | 1024 |
| `BiRefNet-HR-matting` | swin_v1_l | 2048 |
| `BiRefNet_lite` | swin_v1_t | 1024 |
| `BiRefNet_lite-2K` | swin_v1_t | 2048 |
| `BiRefNet_dynamic` | swin_v1_l | 1024 |
| `BiRefNet_lite-matting` | swin_v1_t | 1024 |
| `Lucida` | swin_v1_l | 1024 |

Weights are fetched from [`beycanai/BiRefNet`](https://huggingface.co/beycanai/BiRefNet) (the authors' checkpoints, all in fp16: `BiRefNet-portrait`, `BiRefNet-matting`, `BiRefNet_lite`, `BiRefNet_lite-2K` and `Lucida`, released in fp32, as `<name>_fp16.safetensors`; their fp32 files from earlier versions are used where they are) on the node's first run — never at import — into `ComfyUI/models/background_removal/` (ComfyUI's own folder for its core BiRefNet nodes, so the weights are shared), through the pack's own downloader (resumable). The model stays loaded between runs and is swapped when a different one is selected; it is under ComfyUI's model management, so ComfyUI's free, or another model needing the room, moves it off the GPU, and the next run loads it back. fp16 on CUDA, fp32 elsewhere.

Licenses: the BiRefNet and Swin Transformer code is MIT (see [`models/birefnet/arch/LICENSE`](../../models/birefnet/arch/LICENSE)); the checkpoints are published under MIT by their authors.

**Matte reuse.** ComfyUI re-runs the whole node when any widget changes, so the node keeps its last raw mattes (BiRefNet on every frame, before the options) and reuses them while the inputs that decide them are unchanged, with a log line (`BiRefNet Remove Background: matte reused (inputs unchanged)`). The options and the composite run on every run. The outputs are a fresh run's.

| Step | Run again when one of these changes |
|---|---|
| raw mattes | `image`, `model` |

`sensitivity`, `mask_blur`, `mask_offset`, `invert_output`, `refine_foreground`, `background` and `background_color` reuse them. An image counts as unchanged when it is the same upstream output (ComfyUI passes an unchanged output as the same tensor): a new output with the same pixels mattes again. Like ComfyUI's own output cache, the reuse relies on no node writing into a tensor it was given. Only the last mattes are kept, in RAM until the next matting replaces them: one float per pixel per frame (8 MB at 1920 × 1080).
