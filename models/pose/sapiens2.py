"""Sapiens2 pose as the pose pipeline calls it: the native module loaded from its model file, managed by ComfyUI like
any other model, run on a batch of person crops and decoded to COCO-WholeBody keypoints. Ported from
ComfyUI-BCVideoNodes' models/sapiens2/wrapper.py: the same module from the same file (models/shared/sapiens2.py: the
file, its two kinds, plain and int8 ConvRot, the module's build and its load through the model center, one per file in
the process with ComfyUI-BCVideoNodes' Pose Detection), the same crop decode (sapiens2_decode.py) and keypoint table
(sapiens2_keypoints.py)."""
import numpy as np

from ..shared import sapiens2 as shared
from .native import NativeModel
from .sapiens2_decode import udp_decode
from .sapiens2_keypoints import SAPIENS2_70_NAMES, to_coco133


class Sapiens2Pose(NativeModel):
    """The model of one file: `self(crops, centers, scales)` -> [N, 133, 3] keypoints."""

    architecture = shared.ARCHITECTURE

    def __init__(self, path, dtype=None):
        # forces a plain file's precision (float32 for a parity check); None is core's choice
        self.dtype = dtype
        super().__init__(path)

    def load_patcher(self, path):
        """(the ModelPatcher of the module in `path`, its compute dtype), from the model center (the shared Sapiens2
        kind, one per file and forced precision): the input is cast to the compute dtype, since a quantized module
        computes in its orig_dtype, not in its int8 weights' dtype. A file of another format version is refused with
        the advice to delete it, so the node downloads the current file again."""
        held, compute, self.quantized = shared.patcher(path, self.dtype)
        return held, compute

    def forward(self, crops, centers, scales):
        """`crops` [N, 3, 1024, 768] float32 (sapiens2_decode.crop_input), `centers` and `scales` [N, 2] of the crops
        -> [N, 133, 3] COCO-WholeBody x and y in frame pixels and the confidence (the raw heatmap peak); the face rows
        23-90 are 0 (sapiens2_keypoints.to_coco133). Only the heatmaps of keypoints 0-69, the ones the table reads, are
        decoded: the decode treats every keypoint on its own."""
        heatmaps = self.run(crops)[:, :len(SAPIENS2_70_NAMES)]
        return to_coco133(np.stack([udp_decode(h, c, s) for h, c, s in zip(heatmaps, centers, scales)]))
