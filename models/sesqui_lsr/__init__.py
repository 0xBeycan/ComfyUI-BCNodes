"""SesquiLSR's Wan 2.1 latent upscaler, an optional dependency: the network and its weights come from the SesquiLSR
custom node (its `sesqui_lsr` package, on sys.path once ComfyUI has loaded it, and its models/upscaler_Wan21.safetensors);
nothing is vendored or downloaded. Its loader into the model center, under ComfyUI's model management (loader.py),
and the upscale to any latent size (inference.py), for the Krea stage samplers' sesquilsr_wan21 method. No registry:
its one caller picks it by name."""
