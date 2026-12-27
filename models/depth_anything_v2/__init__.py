"""Depth Anything V2 Small: the vendored architecture (arch/, Apache-2.0), the weights
(weights.py), the loader into the model center (loader.py) and the inference (inference.py), registered as
"v2-small" in the depth family.

Only the ViT-S checkpoint is supported: it is the only Depth Anything V2 size released under
Apache-2.0 (Base / Large / Giant are CC-BY-NC). The weights are the authors' .pth converted to
safetensors (every tensor unchanged), fetched from Hugging Face through the pack's own downloader
and loaded with safetensors into a plain nn.Module — no transformers, no xFormers. Everything
beyond torch (folder_paths, comfy.model_management, safetensors) is imported on the first run.
"""

from ..common.registry import DEPTH, register
from .inference import predictor

register(DEPTH, "v2-small", predictor)
