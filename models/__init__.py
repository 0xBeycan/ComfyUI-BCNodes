"""One package per model plus common/; a model package imports libs/ and models/common/ only,
never pipelines/, nodes/ or another model package.

This file is the registration hub: it imports every model package that registers a family
member in common/registry.py, so the registry is filled before any lookup.
"""

from . import birefnet  # noqa: F401  (registers the matting checkpoints)
from . import pose  # noqa: F401  (registers Pose Detection's pose models)
from . import depth_anything_v2  # noqa: F401  (registers v2-small in the depth family)
from . import depth_anything_3  # noqa: F401  (registers the v3 models in the depth family)
from . import qwen_lm  # noqa: F401  (registers the Qwen LM family; its common/lm import registers the core LM backend)
from . import wan_vae  # noqa: F401  (registers Wan 2.1 in the VAE family)
from . import wan_latent_upscale  # noqa: F401  (registers Wan 2.1 2x in the latent upscale family)
from . import z_image  # noqa: F401  (registers Z-Image in the dype family)
from . import qwen_image  # noqa: F401  (registers Qwen-Image in the dype family)
