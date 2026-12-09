"""Kandinsky ImageSR 2.0 (kandinskylab, MIT): a prompt-free one-step super-resolution transformer with the FLUX.1
VAE. Its baked transformer on ComfyUI core's Kandinsky 5 layers (net.py), the official numbers (config.py) and
tiling (tiling.py), the files (weights.py) and the loader into the model center (loader.py). One model, so no
registry family; the pipeline imports the modules it uses. Everything beyond torch (comfy, folder_paths) is imported
on the first run.
"""
