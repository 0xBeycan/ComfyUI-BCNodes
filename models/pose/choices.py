"""Pose Detection's pose models, one typed row each, registered under the pose family in the order its pose_model
widget lists them: ViTPose-H, then the Sapiens2 models, the largest first, int8 ConvRot before bf16 (their names, files
and repository: models/shared/sapiens2.py, the names ComfyUI-BCVideoNodes' pose_model shows)."""

from dataclasses import dataclass

from ..common.registry import POSE, get, register
from ..shared import pose_checkpoint, sapiens2


@dataclass(frozen=True)
class PoseModel:
    """A pose_model choice: its name, its file in ComfyUI's detection folder and the URL of the folder it is
    downloaded from. `sapiens2`: Sapiens2 gives the body, the feet and the hands and ViTPose-H the face
    (pipelines/pose.py sapiens2_pose); otherwise ViTPose-H gives every keypoint (pose_detection there)."""
    name: str
    file: str
    url: str
    sapiens2: bool


VITPOSE = "ViTPose-H"
POSE_MODELS = (
    PoseModel(VITPOSE, pose_checkpoint.VITPOSE_H, pose_checkpoint.URL, sapiens2=False),
    *(PoseModel(name, file, sapiens2.URL, sapiens2=True) for name, file in sapiens2.FILES.items()),
)

for _model in POSE_MODELS:
    register(POSE, _model.name, _model)


def pose_model(name: str) -> PoseModel:
    """The pose entry `name` (the registry's pose family takes any object; its entries are these rows); KeyError(name)
    for an unknown name, TypeError for an entry that is not a PoseModel."""
    entry = get(POSE, name)
    if not isinstance(entry, PoseModel):
        raise TypeError(f"pose model {name!r} is a {type(entry).__name__}, not a PoseModel")
    return entry
