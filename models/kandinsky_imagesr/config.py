"""Kandinsky ImageSR 2.0's numbers, from the official code (kandinskylab/kandinsky-image-sr at ef545de,
src/kandinsky_image_sr/pipeline.py) and the official bundle (kandinskylab/Kandinsky-ImageSR-2.0): the
transformer config and its check, the creativity -> timestep tables, the VAE latent scale and the tile."""

import json

# The header metadata key the INT8 ConvRot export stores its transformer config under (official
# quantization.py GGUF_CONFIG).
CONFIG_KEY = "kandinsky-imagesr.transformer_config"
# transformer_config.json of the official bundle: the config of a file whose header does not carry one (the
# bundle's own bf16 transformer).
OFFICIAL_CONFIG = {
    "attention_type": "regular",
    "axes_dims": [32, 48, 48],
    "baked_latent_size": 128,
    "baked_timesteps": [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18,
                        0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38],
    "baked_visual_modulation": True,
    "ff_dim": 10240,
    "in_visual_dim": 16,
    "model_dim": 2560,
    "num_visual_blocks": 50,
    "out_visual_dim": 16,
    "patch_size": [1, 2, 2],
    "time_dim": 512,
    "visual_cond": False,
}

# pipeline.py CREATIVITY_TIMESTEPS: the one-step timestep of each creativity level 0..8, per scale.
CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
# The official _resolve_timestep takes another x1 table (LEGACY_X1_CREATIVITY_TIMESTEPS) only for an old bundle whose
# x1 default (model_index.json one_step_t_by_factor["1"]) is that table's level 4, 0.025; this release's is 0.05,
# CREATIVITY_TIMESTEPS[1][4], so every scale runs on CREATIVITY_TIMESTEPS.
CREATIVITY_LEVELS = len(CREATIVITY_TIMESTEPS[1])
# pipeline.py _timestep_indices: how far a timestep may be from a baked one.
BAKED_TOLERANCE = 1e-6

# The bundle's vae_config.json scaling_factor: the official pipeline scales the latent by it and applies no
# shift_factor.
VAE_SCALING_FACTOR = 0.3611
# The FLUX.1 VAE's spatial factor: the output tile is baked_latent_size x this (1024 px).
VAE_FACTOR = 8


def timestep(factor, creativity):
    """The one-step timestep of `creativity` (0..8) at `factor` (1, 2, 4): CREATIVITY_TIMESTEPS, as the official
    pipeline resolves it for this release (its x1 default is 0.05, not the old bundle's 0.025)."""
    if factor not in CREATIVITY_TIMESTEPS:
        raise ValueError(f"scale x{factor} has no creativity presets: use x1, x2 or x4.")
    if type(creativity) is not int or not 0 <= creativity < CREATIVITY_LEVELS:
        raise ValueError(f"creativity must be an integer from 0 to {CREATIVITY_LEVELS - 1}, got {creativity!r}.")
    return CREATIVITY_TIMESTEPS[factor][creativity]


def timestep_index(baked, t):
    """The row of the baked tables for timestep `t`: the baked timestep within BAKED_TOLERANCE of it, as the official
    _timestep_indices finds it; ValueError naming the baked ones when none is."""
    index = min(range(len(baked)), key=lambda i: abs(t - baked[i]))
    if abs(t - baked[index]) > BAKED_TOLERANCE:
        raise ValueError(f"timestep {t} is not baked in this transformer; it has {list(baked)}: pick the official "
                         f"Kandinsky ImageSR 2.0 file.")
    return index


def transformer_config(metadata, name):
    """The transformer config of the file `name`: its header's (CONFIG_KEY), else OFFICIAL_CONFIG. ValueError when
    the header's is not JSON or lacks a key, or describes a transformer this node does not run (not baked, a visual
    condition, another attention)."""
    stored = (metadata or {}).get(CONFIG_KEY)
    if stored is None:
        return dict(OFFICIAL_CONFIG)
    try:
        config = json.loads(stored)
    except ValueError as e:
        raise ValueError(f"{name}: its {CONFIG_KEY} header is not JSON ({e}): pick the official file.") from e
    missing = [key for key in OFFICIAL_CONFIG if key not in config]
    if missing:
        raise ValueError(f"{name}: its {CONFIG_KEY} header lacks {', '.join(missing)}: pick the official file.")
    if not config["baked_visual_modulation"] or config["visual_cond"] or config["attention_type"] != "regular":
        raise ValueError(f"{name} is not the baked Kandinsky ImageSR 2.0 transformer (baked_visual_modulation "
                         f"{config['baked_visual_modulation']}, visual_cond {config['visual_cond']}, attention "
                         f"{config['attention_type']}): pick the official file.")
    return config
