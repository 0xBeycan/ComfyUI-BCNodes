# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""ViTPose-H as the pose pipeline calls it: the heatmap keypoints of a crop.

The weights, and so the forward, are fp16; Wan and Kijai run the fp32 ONNX model. Against onnxruntime fp32 on the
3,073 crops of ComfyUI-BCVideoNodes' base run, 27 draw decisions flip (4 body, 23 hand keypoints, all near the draw
threshold); the same native module in fp32 flips none (largest move 0.065 px), so the flips are fp16's, not the
port's. A pose-parity measurement ran fp32 as its own arm and found no net gain; the owner ruled that fp16 stays."""
import numpy as np

from .native import NativeModel


def decode_heatmaps(heatmaps, center, scale):
    """ViTPose's raw output, heatmaps, to keypoints in frame coordinates, [N, K, 3] rows of x, y and a 0..1-ish
    confidence: DARK-refined heatmap maxima mapped back through the crop. The maxima are the confidences as they are.
    A maximum at or below 0 puts its keypoint at heatmap cell -1, just off the crop's top-left, with that confidence
    (pose2d_utils._get_max_preds), as in Wan and Kijai; it is drawn only at draw threshold 0 and a confidence of
    exactly 0."""
    from ...libs.pose.wan.pose2d_utils import keypoints_from_heatmaps

    points, prob = keypoints_from_heatmaps(heatmaps=heatmaps,
                                           center=center,
                                           scale=scale*200,
                                           unbiased=True,
                                           use_udp=False)
    return np.concatenate([points, prob], axis=2)


class ViTPose(NativeModel):
    architecture = "vitpose"

    def forward(self, img, center, scale, **kwargs):
        return decode_heatmaps(self.run(img), center, scale)
