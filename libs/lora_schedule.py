"""A LoRA's strength through a sampler run, and per-block multipliers (Scheduled Lora Loader; the strengths run on
libs/bypass_lora.py). Ported from ComfyUI-ZQX's Scheduled LoRA (Bypass).

Three phases in sigma, the model's own noise level: `early` for sigma >= sigma_early_end (the first steps, where the
layout and the pose are set), `late` for sigma <= sigma_late_start (the last steps: texture, detail), `mid` between.
Sigma and not a share of the steps: an img2img pass that starts at sigma 0.55 never runs a window set above it, where
a share of its steps would be remapped to other noise levels. For a flow model sigma is the flow time, x = (1 - sigma)
x0 + sigma noise.

Block weights: a spec such as "0-19:1, 20-59:0.3, other:1, refiner:0.8" gives every LoRA key a multiplier from the
block its weight is in (numbered blocks) or its group; a key in neither gets 1, and a later entry overrides an earlier
one. The block of a weight key comes from the model's key layout (BLOCKS); its groups are `block` (the numbered
blocks no range names), `refiner` (Z-Image's noise / context / siglip refiners) and `other` (every key outside a
numbered block: input and output layers, embedders). Any other group name is an error.
"""

import math
import re
from typing import Dict, Optional, Tuple

_RANGE = re.compile(r"^(\d+)(?:-(\d+))?$")
# (pattern, block index group or None, group): the first that matches a weight key gives its block
BLOCKS = (
    (re.compile(r"(?:^|\.)transformer_blocks\.(\d+)\."), "block"),     # Qwen-Image
    (re.compile(r"(?:^|\.)layers\.(\d+)\."), "block"),                 # Z-Image (Lumina 2)
    (re.compile(r"(?:^|\.)blocks\.(\d+)\."), "block"),                 # Krea 2, Wan
    (re.compile(r"(?:^|\.)(?:noise_refiner|context_refiner|siglip_refiner)\."), "refiner"),  # Z-Image
)
# the groups block_of_key gives a key: a spec naming any other would change nothing
GROUPS = tuple(dict.fromkeys([group for _, group in BLOCKS] + ["other"]))


def validate_three_phase(sigma_early_end: float, sigma_late_start: float, blend: float, node: str) -> None:
    """0 <= sigma_late_start < sigma_early_end <= 1 and 0 <= blend <= 0.2, else an error prefixed with `node`."""
    for name, value in (("sigma_early_end", sigma_early_end), ("sigma_late_start", sigma_late_start), ("blend", blend)):
        if not math.isfinite(value):
            raise ValueError(f"{node}: {name} must be a finite number.")
    if not 0.0 <= sigma_late_start < sigma_early_end <= 1.0:
        raise ValueError(f"{node}: sigma_late_start ({sigma_late_start:g}) must be below sigma_early_end "
                         f"({sigma_early_end:g}), both in [0, 1]: sigma_early_end is the high-noise boundary.")
    if not 0.0 <= blend <= 0.2:
        raise ValueError(f"{node}: blend ({blend:g}) must be in [0, 0.2].")


def three_phase_half_widths(sigma_early_end: float, sigma_late_start: float, blend: float) -> Tuple[float, float]:
    """The two ramps' half widths: each centred on its boundary, `blend` wide, shrunk (still centred) until the two
    do not overlap and stay inside [0, 1]."""
    gap = 0.5 * (sigma_early_end - sigma_late_start)
    half = 0.5 * blend
    return max(0.0, min(half, 1.0 - sigma_early_end, gap)), max(0.0, min(half, sigma_late_start, gap))


def three_phase_curve(sigma: float, early: float, mid: float, late: float, sigma_early_end: float,
                      sigma_late_start: float, blend: float = 0.0) -> float:
    """The strength at `sigma`: `early` for sigma >= sigma_early_end, `late` for sigma <= sigma_late_start, `mid`
    between. blend 0: hard steps, a boundary in its outer phase. blend above 0: a linear ramp centred on each
    boundary (three_phase_half_widths), the mean of the two phases at the boundary."""
    h_hi, h_lo = three_phase_half_widths(sigma_early_end, sigma_late_start, blend)
    if h_hi == 0.0:
        if sigma >= sigma_early_end:
            return float(early)
    else:
        top, bottom = sigma_early_end + h_hi, sigma_early_end - h_hi
        if sigma >= top:
            return float(early)
        if sigma > bottom:
            return float(mid + (sigma - bottom) / (top - bottom) * (early - mid))
    if h_lo == 0.0:
        if sigma <= sigma_late_start:
            return float(late)
    else:
        top, bottom = sigma_late_start + h_lo, sigma_late_start - h_lo
        if sigma <= bottom:
            return float(late)
        if sigma < top:
            return float(late + (sigma - bottom) / (top - bottom) * (mid - late))
    return float(mid)


def parse_block_weights(spec: str, node: str) -> Tuple[Dict[int, float], Dict[str, float]]:
    """A block-weight spec -> ({block index: multiplier}, {group: multiplier}); an empty spec gives two empty dicts. An
    element that is not `range:weight` or `group:weight`, or a group not in GROUPS, is an error prefixed with `node`."""
    blocks: Dict[int, float] = {}
    groups: Dict[str, float] = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"{node}: block_weights element {part!r} is not 'range:weight' (e.g. '0-9:0.5').")
        selector, value = (s.strip() for s in part.rsplit(":", 1))
        try:
            weight = float(value)
        except ValueError:
            raise ValueError(f"{node}: block_weights element {part!r}: {value!r} is not a number.") from None
        if not math.isfinite(weight):
            raise ValueError(f"{node}: block_weights element {part!r}: the weight must be finite.")
        selector = selector.lower()
        span = _RANGE.match(selector)
        if span:
            first, last = int(span.group(1)), int(span.group(2) or span.group(1))
            if last < first:
                raise ValueError(f"{node}: block_weights range {selector!r} ends before it starts.")
            blocks.update(dict.fromkeys(range(first, last + 1), weight))
        elif re.fullmatch(r"[a-z_]+", selector):
            if selector not in GROUPS:
                raise ValueError(f"{node}: block_weights group {selector!r} is not one of {', '.join(GROUPS)}; a layer "
                                 "it does not name keeps 1.")
            groups[selector] = weight
        else:
            raise ValueError(f"{node}: block_weights selector {selector!r} is neither a block range nor a group name.")
    return blocks, groups


def block_of_key(weight_key: str) -> Tuple[Optional[int], str]:
    """(block index or None, group) of a model weight key, from BLOCKS; ("other") outside them."""
    for pattern, group in BLOCKS:
        found = pattern.search(weight_key)
        if found:
            return (int(found.group(1)) if found.groups() else None), group
    return None, "other"


def block_weight(weight_key: str, blocks: Dict[int, float], groups: Dict[str, float]) -> float:
    """The multiplier of `weight_key` under a parsed spec: its block's, else its group's, else 1."""
    index, group = block_of_key(weight_key)
    if index is not None and index in blocks:
        return blocks[index]
    return groups.get(group, 1.0)
