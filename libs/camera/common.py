"""Helpers the camera ops share: the blur and luma."""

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
