"""Z-Image's DyPE adapter (registered as "Z-Image" in the dype family): which models it takes, their values and
the embedder of one call. The model is core's: comfy.supported_models.ZImage (Lumina 2's NextDiT at dim 3840,
the Flux VAE's latent at 8 px per cell), its rotary embedder at diffusion_model.rope_embedder (EmbedND) and the
RoPE length of an image axis in diffusion_model.axes_lens. Lumina 2, Ming-Image and the pixel-space Z-Image are
other model configs and are not taken. Z-Image's ControlNets in core are model patches running inside the model
(they take its embedder's rotations): none carries an embedder of its own."""

from typing import TYPE_CHECKING

from .dype import DyPERope

if TYPE_CHECKING:  # the registry fill imports this module; models/common/dype.py loads at the first DyPE use
    from ..common.dype import ConfigValues


class ZImageDyPE:
    name = "Z-Image"
    attribute = "rope_embedder"  # the diffusion model's rotary embedder, replaced during a step
    latent_scale = 8             # px per latent cell
    # no yarn_alt_scaling: Z-Image's yarn has no alternative scaling (the original's Z-Image embedder ignores it)
    defaults: "ConfigValues" = {"method": "vision_yarn", "base_resolution": 1024, "dype_scale": 2.0}

    def matches(self, model):
        """Whether the ModelPatcher `model` is a Z-Image model."""
        from comfy.supported_models import ZImage

        return type(getattr(model.model, "model_config", None)) is ZImage

    def own_embedder(self, control_model):
        return False

    def embedder(self, module, rope, settings, height, width, scale, t, dype_exponent):
        """The rotary embedder of one call of `module` (core's NextDiT), from `rope`, its own (core's EmbedND)."""
        # both image axes take the longer of their two RoPE lengths (512 each on Z-Image), as the original
        return DyPERope(rope.theta, rope.axes_dim, max(module.axes_lens[1:3]), settings.method, scale, t,
                        settings.start_sigma, settings.dype_scale, dype_exponent)


ADAPTER = ZImageDyPE()
