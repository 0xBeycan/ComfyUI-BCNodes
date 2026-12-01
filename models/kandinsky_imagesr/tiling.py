"""Kandinsky ImageSR 2.0's tiles: the official boundary-aware Hann tiling (src/kandinsky_image_sr/tiling.py:
tile_positions, pad_to_min_tile and boundary_aware_window as written there), and one image size's tiles with
their blend weights (plan).

A tile's window is a Hann window whose halves at the image's edges are held at 1. At overlap 0 the tiles abut;
the official windows leave black seams there (a Hann window is 0 at its first pixel and nothing else covers that
pixel), so this node weights a side without overlap flat as well (sides). Where every neighbouring tile overlaps,
the windows are the official ones.

The official pipeline adds each tile's window into a weight map of the output's size and divides the blended
tiles by it. Each window is the outer product of a row window and a column window, and every row of tiles meets
every column of tiles, so the map is the outer product of two sums along the axes (axis_weights): two vectors
instead of a map of the output's size. Every covered pixel has a positive weight: a window is 0 only at a tile's
first pixel, and only when that side is a Hann half, that is when the previous tile overlaps that pixel, inside
its own window, where its weight is positive. So the official clamp of the map to at least 1e-6 is left out:
where a tiny overlap takes the map under it, the clamp would only darken the blend."""

import dataclasses
import math

import torch
import torch.nn.functional as F


def tile_positions(length, tile, stride):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def pad_to_min_tile(image, tile):
    _, _, height, width = image.shape
    pad_h = max(0, tile - height)
    pad_w = max(0, tile - width)
    if pad_h == 0 and pad_w == 0:
        return image, height, width
    return F.pad(image, (0, pad_w, 0, pad_h), mode="replicate"), height, width


def boundary_aware_window(height, width, *, top, bottom, left, right, device):
    wy = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(height, device=device) / height)
    wx = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(width, device=device) / width)
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2 :] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2 :] = 1.0
    return wy[:, None] * wx[None, :]


def sides(starts, tile):
    """(start half flat, end half flat) of each tile `tile` long at `starts` along one axis: flat at the image's
    edges, as the official window holds them, and where the neighbouring tile on that side does not overlap it
    (it ends at or before this tile's start, or starts at or after its end)."""
    last = len(starts) - 1
    return [(i == 0 or starts[i - 1] + tile <= start, i == last or starts[i + 1] >= start + tile)
            for i, start in enumerate(starts)]


def axis_weights(starts, flat, tile, length):
    """The blend weight of the first `length` output pixels of one axis: the sum of the windows of the tiles `tile`
    long at `starts` (output pixels), each half held at 1 where `flat` (sides) says so, as boundary_aware_window
    holds it."""
    hann = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(tile) / tile)
    total = torch.zeros(max(length, starts[-1] + tile))
    for start, (flat_start, flat_end) in zip(starts, flat):
        window = hann.clone()
        if flat_start:
            window[: tile // 2] = 1.0
        if flat_end:
            window[tile // 2 :] = 1.0
        total[start : start + tile] += window
    return total[:length]


@dataclasses.dataclass(frozen=True)
class Tiles:
    """The tiles of one image size at one scale and overlap."""
    factor: int
    tile: int                # output pixels of a tile's side (the transformer's baked size)
    lq_tile: int             # input pixels of a tile's side: tile / factor
    tops: list               # tile rows in the padded input, input pixels
    lefts: list              # tile columns
    row_sides: list          # (top half flat, bottom half flat) per tile row (sides)
    col_sides: list          # (left half flat, right half flat) per tile column
    rows: torch.Tensor       # the blend weight of each output row (axis_weights)
    cols: torch.Tensor       # of each output column

    @property
    def cells(self):
        """(row, column) of every tile, row by row, as the official pipeline runs them."""
        return [(r, c) for r in range(len(self.tops)) for c in range(len(self.lefts))]

    def window(self, row, col):
        """Tile (row, col)'s blend window, (tile, tile) float32 on the CPU: boundary_aware_window with its flat
        sides."""
        (top, bottom), (left, right) = self.row_sides[row], self.col_sides[col]
        return boundary_aware_window(self.tile, self.tile, top=top, bottom=bottom, left=left, right=right, device="cpu")


def plan(height, width, factor, overlap, tile):
    """The tiles of a height x width input at `factor` (an output tile `tile` px), their LQ tiles `int(lq_tile x
    (1 - overlap))` apart as the official pipeline places them, with their sides and blend weights."""
    lq_tile = tile // factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    tops = tile_positions(max(height, lq_tile), lq_tile, stride)
    lefts = tile_positions(max(width, lq_tile), lq_tile, stride)
    row_sides, col_sides = sides(tops, lq_tile), sides(lefts, lq_tile)
    return Tiles(factor, tile, lq_tile, tops, lefts, row_sides, col_sides,
                 axis_weights([t * factor for t in tops], row_sides, tile, height * factor),
                 axis_weights([left * factor for left in lefts], col_sides, tile, width * factor))
