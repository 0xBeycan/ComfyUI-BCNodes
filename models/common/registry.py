"""Model registry: a family key maps model names to their entries, in registration order.

A model package registers its members when it is imported; models/__init__.py imports every
such package, so any import of this module has filled the registry before a lookup. Node combo
lists come from names(), name lookups from get().

A family key is a Family[T]: register takes a T, so the checker sees every registration, and get
returns a T, checked at run time against the family's class (a function family's is a Protocol of
its call, which any callable passes): an entry put in past register that is not one raises
TypeError naming the family and the entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Generic, Protocol, TypeVar, runtime_checkable

if TYPE_CHECKING:
    import torch

    from .dype import Adapter
    from .lm.backend import LMBackend
    from .lm.family import LMFamily

T = TypeVar("T")


@dataclass(frozen=True)
class Family(Generic[T]):
    """A family key: its name, and the class of its entries, imported when a lookup first asks for it (the
    entry classes of models/common/lm and models/common/dype.py import this module)."""
    key: str
    kind: Callable[[], type[T]]


class DepthPredict(Protocol):
    """predict(frame, resolution, size) -> the relative inverse depth (near = larger) of one (H, W, C) frame, run at
    short side `resolution` and resampled to size = (height, width), float32 on the compute device."""

    def __call__(self, frame: torch.Tensor, resolution: int, size: tuple[int, int], /) -> torch.Tensor: ...


@runtime_checkable
class DepthLoader(Protocol):
    """A depth entry: a zero-argument loader: it loads its model (kept between runs) and returns its predict."""

    def __call__(self) -> DepthPredict: ...


@runtime_checkable
class VAELoader(Protocol):
    """A VAE entry: load(path) -> (vae, note): the file loaded as core's comfy.sd.VAE, with what the model's
    special files need done to it; note says what was done ("" for the model's plain VAE). A file that is not a
    VAE of the entry's model raises ValueError naming it."""

    def __call__(self, path: str, /) -> tuple[object, str]: ...


@runtime_checkable
class LatentUpscaler(Protocol):
    """A latent upscale entry: upscale(samples, path) -> samples: a latent tensor of the entry's model, larger on
    height and width by the weights file at path, in the input's dtype on ComfyUI's intermediate device. A file
    whose weights do not fit the entry's model raises ValueError naming it."""

    def __call__(self, samples: torch.Tensor, path: str, /) -> torch.Tensor: ...


def _lm_family() -> type[LMFamily]:
    from .lm.family import LMFamily

    return LMFamily


def _lm_backend() -> type[LMBackend]:
    from .lm.backend import LMBackend

    return LMBackend


def _dype_adapter() -> type[Adapter]:
    from .dype import Adapter

    return Adapter


# A matting entry is a row of models/birefnet/checkpoints (matting's one implementation), which narrows it there:
# the registry takes any object.
MATTING = Family("matting", lambda: object)
# A pose entry is a row of models/pose/choices (Pose Detection's pose_model: ViTPose-H, then the Sapiens2 models),
# which narrows it there: the registry takes any object.
POSE = Family("pose", lambda: object)
DEPTH = Family("depth", lambda: DepthLoader)
# An LM family entry is a models.common.lm.family.LMFamily: one family of chat models (its folder, built-in
# catalog, prompt templates, image preparation and output split), served by one LM node.
LM_FAMILY = Family("lm_family", _lm_family)
# An LM backend entry is an object of the models.common.lm.backend.LMBackend protocol: what loads a model
# file, applies a LoRA, generates and unloads. A catalog model names its backend.
LM_BACKEND = Family("lm_backend", _lm_backend)
VAE = Family("vae", lambda: VAELoader)
LATENT_UPSCALE = Family("latent_upscale", lambda: LatentUpscaler)
# A DyPE entry is a model's DyPE adapter (models.common.dype.Adapter): which ModelPatchers it takes (matches), their
# DyPE values (defaults), the latent's px per cell, the diffusion model's rotary embedder
# attribute, which ControlNet models carry their own (own_embedder), and the embedder of one call.
# models/common/dype.py picks the first entry that takes the model; its name is DyPE Config's model.
DYPE = Family("dype", _dype_adapter)

_FAMILIES: dict[Family, dict[str, object]] = {}


def register(family: Family[T], name: str, model: T) -> None:
    members = _FAMILIES.setdefault(family, {})
    if name in members:
        raise ValueError(f"{family.key} model {name!r} is already registered")
    members[name] = model


def names(family: Family) -> list[str]:
    """A new list of the family's names, in registration order; KeyError for an unknown family."""
    return list(_FAMILIES[family])


def get(family: Family[T], name: str) -> T:
    """The entry registered under name; KeyError(name) for an unknown name, TypeError for an entry that is not of
    the family's class."""
    entry = _FAMILIES[family][name]
    kind = family.kind()
    if isinstance(entry, kind):
        return entry
    raise TypeError(f"the {family.key} entry {name!r} is of type {type(entry).__name__}, not {kind.__name__}")
