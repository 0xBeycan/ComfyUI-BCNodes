"""One sampler run as core's KSampler node makes it: common_ksampler (ComfyUI's nodes.py, which this pack may not
import), restated; core's VAE Decode of a sampler's LATENT, and the 0-frame IMAGE of a decode not wanted; a batch's
VAE encode image by image (encode_each); core's ConditioningZeroOut. comfy.sample, comfy.utils and latent_preview are
imported on first use."""


def ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0, sigmas=None,
             disable_noise=False):
    """core's common_ksampler on the LATENT dict `latent`: its empty-latent channel fix, its noise (seed, the
    latent's batch_index), its noise_mask, the preview callback and progress bar -> the LATENT dict it returns
    (`latent`'s other fields kept, the downscale ratios dropped). `sigmas`: a schedule of the caller's in place of
    the one steps, scheduler and denoise give (core's KSampler.sample takes it as it is); the progress bar counts the
    steps of the schedule the sampler runs. `disable_noise`: core's all-zero noise on the CPU (KSamplerAdvanced's
    add_noise off), the latent continued as it is."""
    import comfy.sample
    import comfy.utils
    import latent_preview

    latent_image = comfy.sample.fix_empty_latent_channels(model, latent["samples"], latent.get("downscale_ratio_spacial", None),
                                                          latent.get("downscale_ratio_temporal", None))
    if disable_noise:
        import torch

        noise = torch.zeros(latent_image.size(), dtype=latent_image.dtype, layout=latent_image.layout, device="cpu")
    else:
        noise = comfy.sample.prepare_noise(latent_image, seed, latent.get("batch_index", None))
    samples = comfy.sample.sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image,
                                  denoise=denoise, noise_mask=latent.get("noise_mask", None), sigmas=sigmas,
                                  callback=latent_preview.prepare_callback(model, steps),
                                  disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples
    return out


def decode(vae, latent):
    """core's VAE Decode of a LATENT dict: (B, H, W, C), a video VAE's frames joined into the batch."""
    samples = latent["samples"]
    if samples.is_nested:
        samples = samples.unbind()[0]
    images = vae.decode(samples)
    if len(images.shape) == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


def encode_each(vae, pixels):
    """Each image of `pixels` (B, H, W, C) VAE-encoded on its own, the latents joined in the batch's order: a video VAE
    such as Krea 2's reads a batch as the frames of one video."""
    import torch

    return torch.cat([vae.encode(pixels[i:i + 1]) for i in range(pixels.shape[0])])


def zero_out(conditioning):
    """core's ConditioningZeroOut: the cond tensor zeroed, and pooled_output, conditioning_lyrics,
    conditioning_scale and direct_context when present; any other entry kept as it is."""
    import torch

    out = []
    for cond, meta in conditioning:
        meta = meta.copy()
        for key in ("pooled_output", "conditioning_lyrics", "conditioning_scale", "direct_context"):
            if meta.get(key, None) is not None:
                meta[key] = torch.zeros_like(meta[key])
        out.append([torch.zeros_like(cond), meta])
    return out


def undecoded(vae, latent):
    """The 0-frame IMAGE a decode of `latent` would fill: its size, channels and dtype, for an output not wanted."""
    import torch

    ratio = vae.spacial_compression_decode()
    height, width = latent["samples"].shape[-2:]
    return torch.empty((0, height * ratio, width * ratio, vae.output_channels), dtype=vae.vae_output_dtype())
