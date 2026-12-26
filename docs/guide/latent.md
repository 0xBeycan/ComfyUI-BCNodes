# Latent

## `BC_LatentUpscale` — Latent Upscale

`samples` (`LATENT`) + `model` + `upscale_model_name` (a weights file in `models/latent_upscale_models`) → `LATENT`, larger on height and width. The other fields of the latent (batch index, noise mask, …) are kept, as ComfyUI's own *Upscale Latent* keeps them; the sampler fits a noise mask to the new size itself.

| `model` | Latents | What it does |
| --- | --- | --- |
| Wan 2.1 2x | Wan 2.1, Wan 2.2 T2V / I2V A14B, Qwen-Image (16 channels, the Wan 2.1 VAE's latent space) | A small convolution network (2.6M parameters, float32) doubles the latent: the nearest-upscaled latent plus what the network adds, much closer to a real latent than bilinear or bislerp |

Use it between two sampling passes (hires fix): sample, *Latent Upscale*, sample again at a low denoise, decode. Without the second pass the decoder gets the upscaled latent as it is and adds no detail of its own.

An image latent (4D, e.g. *Empty SD3 Latent Image*'s) and a video latent (5D) both work. The whole latent goes through the network in one call, as it was trained: the convolutions work frame by frame, and the channel attention pools each batch item whole, frames included. ComfyUI is asked to free room for that call's activations (about 5.6 KB per latent cell of the input, all frames counted: 1,408 float32 channel maps) when it loads the network. A latent with other than 16 channels (the Wan 2.2 TI2V-5B VAE's 48) stops the run with an error.

The weights file is yours to put in `models/latent_upscale_models`, ComfyUI's own folder for latent upscalers (Wan 2.1 2x: spacepxl's `wan21_latent_upscale_2x.safetensors`, 10 MB, under any name, or [`qwen_image_latent_upscale_wan2.1_2x.safetensors`](https://huggingface.co/beycanai/image-models/blob/main/latent_upscale_models/qwen_image_latent_upscale_wan2.1_2x.safetensors) from beycanai/image-models); nothing is downloaded. The file picked stays loaded until another is picked, under ComfyUI's model management (its free, or another model needing the room, moves it off the GPU; the next run loads it back). Each run loads it with the VRAM its whole-clip pass needs, freeing what ComfyUI's other models still hold when that VRAM is short (also under dynamic VRAM, where core's own load would leave an idle model resident); the Process Monitor's full clear drops it. A file whose weights do not fit the model stops the run with an error naming it. The architecture is the author's (spacepxl, MIT), vendored in `models/wan_latent_upscale/arch/`.
