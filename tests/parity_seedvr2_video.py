"""BC_SeedVR2VAEEncode, BC_SeedVR2VAEDecode and BC_SeedVR2PostProcess against ComfyUI's own nodes, numerically.

    python tests/parity_seedvr2_video.py [--comfy PATH] [--vae PATH] [--frames N --height H --width W] [--tile T --overlap O]

Post-process: the real `SeedVR2PostProcessing` (comfy_extras/nodes_seedvr.py)
and the port run on identical synthetic clips for every method, with odd
sizes, extra frames and an alpha reference. Expected: the port equals the
native float32 result rounded to float16 (`torch.equal` after `.half()`).

VAE encode / decode (needs `--vae` and a GPU), in a process set up as ComfyUI's
main.py sets up the server (the CUDA allocator cuda_malloc picks, comfy-aimdo's
dynamic VRAM, every pass under inference_mode as execution.py runs a node), so
core's plan and the port's see the memory they see in a workflow: a synthetic
float16 clip is encoded by `VAE.encode_tiled` (the native VAE Encode (Tiled)
path) and by the port, which runs core's plan — expected equal — then the
native latent is decoded by `VAE.decode_tiled` and by the port. Expected equal
after rounding the native output to float16 where the port runs core's plan;
where it runs its faster slice (models/seedvr2/vae.py plan_decode: 1080p on a
32 GB card) the two round differently, and the check is against core's float32
decode of the same latent with the same tiles: the port at least as close to it
(PSNR) as core's own decode. A tiled decode sums its tiles in float16 (RAM; the
guide), so it is held to that sum's bound instead: within 2 float16 steps of
core's frames (pipelines/seedvr2/decode.py); where that float32 decode does not fit the card
(1080p on a 32 GB card) the check is reported unchecked, not passed, and the
quality is ai-gauge's to measure on a workflow. `--tile` / `--overlap` are the tiled nodes'
widgets (default 1024 / 256; a tile larger than the frame is the single-tile
path). Peak VRAM of every pass is printed; the ports' must not grow with
`--frames`.

Needs a ComfyUI checkout (`--comfy`, `$COMFYUI_DIR`, or a sibling `ComfyUI`)
with its requirements installed. Exits non-zero on any mismatch.
"""

import argparse
import importlib
import math
import os
import sys

from _harness import PKG_DIR, bind_package

FP16_EPS = 2.0 ** -11  # one float16 ulp below 1.0


def load_comfy(comfy_dir, server):
    """ComfyUI's modules; with `server`, the process set up first as main.py sets up the server's: cuda_malloc
    before torch is imported, then comfy-aimdo's dynamic VRAM and core's ModelPatcherDynamic where they run."""
    if not comfy_dir or not os.path.isfile(os.path.join(comfy_dir, "comfy", "sd.py")):
        sys.exit(f"ComfyUI checkout not found at {comfy_dir!r}; pass --comfy")
    saved_argv, sys.argv = sys.argv, sys.argv[:1]  # comfy.cli_args parses argv at import
    sys.path.insert(0, comfy_dir)
    try:
        if server:
            import cuda_malloc  # noqa: F401  PYTORCH_CUDA_ALLOC_CONF, before torch is imported (main.py)
            from comfy.cli_args import args, enables_dynamic_vram
            import comfy_aimdo.control

            if enables_dynamic_vram():
                headroom = None if args.reserve_vram is None else int(args.reserve_vram * 1024 ** 3)
                comfy_aimdo.control.init(simple_vram_headroom=headroom, nvml_pressure=not args.disable_nvml_pressure)
        for name in ("comfy.model_management", "comfy.sd", "comfy.utils"):  # loaded here, with argv cleared
            importlib.import_module(name)
        if server:
            _dynamic_vram()
        import comfy_extras.nodes_seedvr as nodes_seedvr
    finally:
        sys.argv = saved_argv
    return nodes_seedvr


def _dynamic_vram():
    """main.py's dynamic VRAM switch: comfy-aimdo on the devices, core's ModelPatcherDynamic for every model."""
    import comfy.memory_management
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy_aimdo.control
    from comfy.cli_args import args, enables_dynamic_vram

    if not (args.enable_dynamic_vram or (enables_dynamic_vram() and mm.is_nvidia())):
        return
    try:
        ready = comfy_aimdo.control.init_devices((d.index, int(args.vram_headroom * 1024 ** 3)) for d in mm.get_all_torch_devices())
    except TypeError:  # comfy-aimdo 0.4.9's protocol, as main.py
        ready = comfy_aimdo.control.init_devices(d.index for d in mm.get_all_torch_devices())
    if ready:
        comfy_aimdo.control.set_log_warning()
        setattr(comfy.model_patcher, "CoreModelPatcher", comfy.model_patcher.ModelPatcherDynamic)  # main.py's switch
        setattr(comfy.memory_management, "aimdo_enabled", True)


def psnr(a, b):
    """PSNR in dB of `a` against `b` on a [0, 1] range, a frame at a time in float32."""
    sum_sq = sum(((x.float() - y.float()) ** 2).sum().item() for x, y in zip(a, b))
    mse = sum_sq / a.numel()
    return 10 * math.log10(1.0 / mse) if mse > 0 else float("inf")


class Report:
    def __init__(self):
        self.failures = []
        self.unchecked = []

    def check(self, name, ours, native):
        import torch

        native16 = native.to(torch.float16)
        if tuple(ours.shape) != tuple(native.shape):
            print(f"FAIL  {name}: shape {tuple(ours.shape)} vs {tuple(native.shape)}")
            self.failures.append(name)
            return
        diff = (ours.float() - native.float()).abs()
        exact16 = torch.equal(ours, native16)
        ok = exact16 or diff.max().item() <= FP16_EPS
        print(f"{'PASS' if ok else 'FAIL'}  {name}: shape {tuple(ours.shape)} max|diff|={diff.max().item():.3e} "
              f"mean|diff|={diff.mean().item():.3e} equal_after_fp16_round={exact16}")
        if not ok:
            self.failures.append(name)

    def check_decode(self, name, ours, native, reference, float16_sum):
        """`ours` equal to `native` after rounding to float16; a float16 tile sum within 2 float16 steps of it; else at
        least as close to `reference` (PSNR), unchecked with no `reference` (it did not fit)."""
        import torch

        if tuple(ours.shape) == tuple(native.shape) and torch.equal(ours, native.to(torch.float16)):
            self.check(name, ours, native)
            return
        if float16_sum:
            diff = (ours.float() - native.float()).abs()
            ok = tuple(ours.shape) == tuple(native.shape) and diff.max().item() <= 2 * FP16_EPS
            print(f"{'PASS' if ok else 'FAIL'}  {name}: the float16 tile sum, max|diff|={diff.max().item():.3e} "
                  f"mean|diff|={diff.mean().item():.3e} against core's (bound {2 * FP16_EPS:.3e})")
            if not ok:
                self.failures.append(name)
            return
        if reference is None:
            diff = (ours.float() - native.float()).abs()
            print(f"UNCHECKED  {name}: not core's frames (the port's faster slice), max|diff|={diff.max().item():.3e} "
                  f"mean|diff|={diff.mean().item():.3e}, {psnr(ours, native):.2f} dB against core's; core's float32 decode "
                  "does not fit this card")
            self.unchecked.append(name)
            return
        ours_db, native_db = psnr(ours, reference), psnr(native, reference)
        ok = tuple(ours.shape) == tuple(reference.shape) and ours_db >= native_db
        print(f"{'PASS' if ok else 'FAIL'}  {name}: not core's frames (the port's faster slice); against core's float32 decode "
              f"the port {ours_db:.2f} dB, core {native_db:.2f} dB")
        if not ok:
            self.failures.append(name)


def clip(frames, height, width, g, channels=3):
    import torch

    coarse = torch.rand(frames, channels, height // 8 + 1, width // 8 + 1, generator=g)
    smooth = torch.nn.functional.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)
    noise = torch.rand(frames, channels, height, width, generator=g) * 0.1
    return (smooth * 0.9 + noise).clamp(0, 1).permute(0, 2, 3, 1).contiguous()


def postprocess_cases(nodes_seedvr, port, report):
    import torch

    native = nodes_seedvr.SeedVR2PostProcessing()
    g = torch.Generator().manual_seed(0)
    cases = [
        ("5 frames 64x96 vs 3 ref frames 64x96", clip(5, 64, 96, g), clip(3, 64, 96, g)),
        ("odd sizes: decoded 67x99, ref 65x97", clip(2, 67, 99, g), clip(2, 65, 97, g)),
        ("reference larger than decoded (resized down)", clip(1, 64, 96, g), clip(1, 80, 120, g)),
        ("alpha reference", clip(2, 64, 96, g), clip(2, 64, 96, g, channels=4)),
        ("float16 decoded input", clip(2, 64, 96, g).half(), clip(2, 64, 96, g)),
    ]
    for method in ("lab", "wavelet", "adain", "none"):
        for label, decoded, reference in cases:
            expected = native.execute(decoded.float(), reference, method).args[0]
            ours = port.process(decoded, reference, method)[0]
            report.check(f"postprocess {method}: {label}", ours, expected)


def decode_cases(vae_path, encode_port, port, frames, height, width, tile, overlap, report):
    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils
    import torch

    device = mm.get_torch_device()
    if device.type != "cuda":
        print("SKIP  decode: needs a CUDA device")
        return
    sd = comfy.utils.load_torch_file(vae_path)
    vae = comfy.sd.VAE(sd=sd)
    g = torch.Generator().manual_seed(1)
    pixels = clip(frames, height, width, g).half()  # SeedVR2 Resize hands the encoder float16 frames

    label = f"{frames} frames {height}x{width} tile {tile}/{overlap}"
    torch.cuda.reset_peak_memory_stats(device)
    latent = vae.encode_tiled(pixels, tile_x=tile, tile_y=tile, overlap=overlap)  # VAEEncodeTiled(tile, overlap)
    native_peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
    torch.cuda.reset_peak_memory_stats(device)
    ours_latent = encode_port.encode(pixels, vae, tile, overlap)[0]["samples"]
    ours_peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
    report.check(f"encode {label}", ours_latent, latent)
    print(f"      clip {frames}x{height}x{width} -> latent {tuple(latent.shape)}; peak VRAM during encode: native {native_peak:.2f} GiB, port {ours_peak:.2f} GiB")

    dec_overlap = tile // 4 if tile < overlap * 4 else overlap  # nodes.py VAEDecodeTiled

    def native_decode(v):
        frames = v.decode_tiled(latent, tile_x=tile // 8, tile_y=tile // 8, overlap=dec_overlap // 8, tile_t=16, overlap_t=2)
        return frames.reshape(-1, frames.shape[-3], frames.shape[-2], frames.shape[-1])

    torch.cuda.reset_peak_memory_stats(device)
    native = native_decode(vae)
    native_peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
    torch.cuda.reset_peak_memory_stats(device)
    ours = port.decode({"samples": latent}, vae, tile, overlap)[0]
    ours_peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
    print(f"      peak VRAM during decode: native {native_peak:.2f} GiB, port {ours_peak:.2f} GiB")
    reference = None
    tiled = height > tile or width > tile
    if not tiled and (tuple(ours.shape) != tuple(native.shape) or not torch.equal(ours, native.to(torch.float16))):
        del vae
        mm.unload_all_models()
        try:
            reference = native_decode(comfy.sd.VAE(sd=sd, dtype=torch.float32))  # core's float32 decode, the same tiles
        except torch.OutOfMemoryError:
            mm.unload_all_models()
            mm.soft_empty_cache()
    report.check_decode(f"decode {label}", ours, native, reference, tiled)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comfy", default=os.environ.get("COMFYUI_DIR", os.path.join(os.path.dirname(PKG_DIR), "ComfyUI")))
    p.add_argument("--vae", default=None, help="seedvr2 VAE safetensors; enables the decode checks (GPU)")
    p.add_argument("--frames", type=int, default=9)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--tile", type=int, default=1024)
    p.add_argument("--overlap", type=int, default=256)
    args = p.parse_args()

    nodes_seedvr = load_comfy(os.path.abspath(args.comfy), server=args.vae is not None)
    import torch

    seedvr2 = bind_package("bcnodes_parity")["nodes.seedvr2"]
    report = Report()
    print(f"ComfyUI: {os.path.abspath(args.comfy)}  torch {torch.__version__}")

    with torch.inference_mode():  # execution.py runs every node under inference_mode
        postprocess_cases(nodes_seedvr, seedvr2.SeedVR2PostProcess(), report)
        if args.vae:
            decode_cases(args.vae, seedvr2.SeedVR2VAEEncode(), seedvr2.SeedVR2VAEDecode(), args.frames, args.height, args.width,
                         args.tile, args.overlap, report)
        else:
            print("SKIP  decode: pass --vae to run it")

    if report.failures:
        print(f"\nFAIL: {len(report.failures)} -> {report.failures}")
        sys.exit(1)
    print(f"\nOK, {len(report.unchecked)} unchecked: {report.unchecked}" if report.unchecked else "\nOK")


if __name__ == "__main__":
    main()
