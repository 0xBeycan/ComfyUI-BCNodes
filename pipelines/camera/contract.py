"""What the stages of pipelines/camera/simulate.py read of one frame: its scene and its exposure plan."""

from dataclasses import dataclass


@dataclass
class SceneInfo:
    cls: str           # one of presets.LIGHTS; "flash" when the frame is already flash-lit
    ambient: str       # the class without the flash
    ev100: float       # scene EV100 of the ambient class
    shift_ev: float    # darken-first correction to the class's own brightness (negative: the render is too bright)
    features: dict     # libs/camera/scene.features


@dataclass
class ExposurePlan:
    params: dict       # the preset resolved for the light the photo is taken in
    scene: SceneInfo
    ambient: str
    iso: float         # per-frame ISO (film speed for film)
    shutter: float | None  # seconds per frame; None for a film camera's unknown shutter
    f_number: float
    frames: int        # frames merged (night mode), 1 otherwise
    flash: bool        # the device's flash fires (the frame gets relit)
    under_ev: float    # stops short of the AE target, digital gain after the noise
    exposure_ev: float  # brightness change applied in linear before the optics
    noise_ratio: float  # the capture's relative noise over the class's typical capture (ISP NR and residue)
