"""The SeedVR2 DiT's VRAM law: what one temporal chunk of the sampler needs on the card.

FIXED_GIB + GIB_PER_MPX_LATENT_FRAME x latent frames x megapixels of the DiT's frame, the latter times
1 + safety_margin. Fitted on an RTX 5090 (32 GB, device limit 31.36 GiB), ComfyUI 0.48.2 (dynamic VRAM on, its
default), 7B int8 DiT, fp16 VAE, a 720p source downscaled 0.5 and upscaled 1.5x / 2x / 3x, one chunk per run
(the clip as long as the chunk), Process Monitor on: the KSampler's allocated peak (torch's, which the DiT's
weights stay out of: dynamic VRAM keeps them outside torch's allocator and evicts them when the activations need
the room) at

  - 1088x1920 (2.09 Mpx): 81 / 161 frames per chunk (21 / 41 latent frames) 9.39 / 18.27 GiB, both ran;
  - 1440x2560 (3.69 Mpx): 81 / 121 frames 16.54 / 24.37 GiB, both ran; 161 ran out of memory (28.24 allocated,
    3.45 more asked);
  - 2160x3840 (8.29 Mpx): 33 / 49 frames 16.16 / 23.17 GiB, both ran; 65 ran out of memory (26.89 allocated,
    3.28 more asked).

The six peaks that ran lie on 0.068 GiB + 0.2134 GiB per megapixel per latent frame within 0.17 GiB, at every
size: the DiT's tokens are latent frames x latent area, and the peak follows the tokens. At both failures the
allocator held 30.47 GiB with under 30 MiB free on the card: 0.88 GiB of the card is outside torch (the CUDA
context, what dynamic VRAM keeps resident), and the 3x failure came at 30.17 GiB allocated and asked, 0.3 GiB
below the 30.47 torch held: the last 0.3 GiB is not usable. FIXED_GIB (1.3) is those three parts: 0.88 + 0.07 +
0.35, so the line itself (safety_margin 0) stops below both failures (61 frames at 3x, 149 at 2x on the 5090).

SAFETY_MARGIN (0.25) is the line's distance to the largest peak that ran: 1.25 x the part per frame keeps every
5090 pick at or below a chunk measured to run, its part per frame 20% under the line: 117 at 2x (121 ran, 161 failed),
49 at 3x (49 ran, 65 failed), 209 at 1.5x (161 ran; 209 is predicted at 23.7 GiB allocated, under the 24.37 that
ran at 2x). The runs were one chunk each; a long clip's many chunks are not measured on 0.48.2, and the margin is
their room. Bigger cards get the same law and margin, not measured on 0.48.2 (the 96 GB card picks 669 frames at
1.5x).

The law before this one, 8.36 GiB + 0.6075, was fitted in October 2026 on the ComfyUI of then (0.37, as the docs
of that time name it) with the Process Monitor's leak keeping the running node's frames alive: 0.37's DiT kept its window copies, q / k / v and a concatenated
attention output alive through each block (ComfyUI's "Optimize Seedvr2", #16530, first in 0.38, frees them), the
leak inflated every peak, and 8.36 GiB counted the weights, which dynamic VRAM does not keep on the card. It asked
55.4 GiB for 81 frames at 2x, which ran on the 32 GB card, and picked 33 there.
"""

FIXED_GIB = 1.3
GIB_PER_MPX_LATENT_FRAME = 0.2134
SAFETY_MARGIN = 0.25
