"""Helpers the camera ops share: the blur, luma and the normalised radius grid."""

import torch

from ..filters import gauss_reflect

LUMA = (0.2126, 0.7152, 0.0722)


def blur(x, sigma):
    """Gaussian blur of a (C, H, W) frame, reflect-padded (libs/filters.gauss_reflect); sigma in px, held
    below a third of the shorter side so the reflection fits a small frame."""
    sigma = min(float(sigma), (min(x.shape[-2:]) - 1) / 3.0)
    return gauss_reflect(x.unsqueeze(0), sigma)[0]


def luma(x):
    """(3, H, W) -> (H, W) Rec. 709 luma."""
    return x[0] * LUMA[0] + x[1] * LUMA[1] + x[2] * LUMA[2]


def radius_grid(h, w, device, norm="diagonal"):
    """(H, W) distance of each pixel centre from the frame centre, 1 at the corner ("diagonal") or at the
    middle of the long edge ("long")."""
    ys = torch.arange(h, device=device, dtype=torch.float32) - (h - 1) / 2.0
    xs = torch.arange(w, device=device, dtype=torch.float32) - (w - 1) / 2.0
    r = torch.sqrt(ys.view(-1, 1) ** 2 + xs.view(1, -1) ** 2)
    scale = ((h - 1) ** 2 + (w - 1) ** 2) ** 0.5 / 2.0 if norm == "diagonal" else (max(h, w) - 1) / 2.0
    return r / max(scale, 1e-6)
