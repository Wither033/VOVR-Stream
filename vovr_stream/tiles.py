"""Spatial crops and two-stage blending. Geometry is fixed for a whole file."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


def starts(length, size, overlap):
    if size >= length:
        return (0,)
    positions = list(range(0, length - size + 1, size - overlap))
    if positions[-1] != length - size:
        positions.append(length - size)
    return tuple(positions)


def feather(coords, i, size):
    """Cosine ramps use actual overlap, including a shifted far-edge tile."""
    result = torch.ones(size)
    for delta in (-1, 1):
        j = i + delta
        if not 0 <= j < len(coords):
            continue
        n = size - abs(coords[i] - coords[j])
        if n <= 0:
            continue
        ramp = 0.5 - 0.5 * torch.cos(torch.linspace(0, math.pi, n + 2)[1:-1])
        part = result[:n] if delta == -1 else result[-n:]
        torch.minimum(part, ramp if delta == -1 else ramp.flip(0), out=part)
    return result


@dataclass(frozen=True)
class Tile:
    y: int
    x: int
    h: int
    w: int

    def region(self, divisor=1):
        return (slice(self.y // divisor, (self.y + self.h) // divisor),
                slice(self.x // divisor, (self.x + self.w) // divisor))

    def crop(self, data, divisor=1):
        return data[(...,) + self.region(divisor)]


class Grid:
    def __init__(self, source_hw, scale, size=512, overlap=128):
        if size % 16 or size < 64 or size > 512 or overlap % 16 or not 0 <= overlap < size:
            raise ValueError("Tile size must be 64..512 and overlap smaller, both multiples of 16")
        if scale not in (1, 2, 4) or min(source_hw) <= 0:
            raise ValueError("Expected positive input dimensions and scale 1, 2 or 4")
        self.scale = scale
        self.source_hw = tuple(source_hw)
        self.hw = tuple(d * scale for d in source_hw)
        self.padded = tuple((d + 15) // 16 * 16 for d in self.hw)
        self.latent_hw = tuple(d // 8 for d in self.padded)
        self.tile_hw = tuple(min(size, d) for d in self.padded)
        if any(dst - src >= src for src, dst in zip(self.hw, self.padded)):
            raise ValueError("Image is too small for reflect padding")
        ys, xs = (starts(d, t, overlap) for d, t in zip(self.padded, self.tile_hw))
        if len(ys) * len(xs) > 512:
            raise ValueError("Excessive tile count. Reduce output dimensions or increase tile stride.")
        self.tiles = [Tile(y, x, *self.tile_hw) for y in ys for x in xs]
        self.shape = (len(ys), len(xs))
        self.axes = (ys, xs)
        self._weights = {}

    def full_view(self):
        grid = copy(self)
        grid.tile_hw = self.padded
        grid.tiles = [Tile(0, 0, *self.padded)]
        grid.axes = ((0,), (0,))
        grid.shape = (1, 1)
        grid._weights = {}
        return grid

    def weights(self, divisor):
        if divisor not in self._weights:
            vectors = []
            for coords, size in zip(self.axes, self.tile_hw):
                loc = [x // divisor for x in coords]
                vectors.append([feather(loc, i, size // divisor) for i in range(len(loc))])
            total = torch.zeros(*(d // divisor for d in self.padded))
            weights = [y[:, None] * x[None, :] for y in vectors[0] for x in vectors[1]]
            for tile, weight in zip(self.tiles, weights):
                tile.crop(total, divisor).add_(weight)
            if not total.min().item() > 0:
                raise ArithmeticError("Tile grid leaves uncovered pixels")
            self._weights[divisor] = (weights, total)
        return self._weights[divisor]

    def resize(self, rgb, device):
        """Reproduce the release's order of normalization, resize and padding."""
        if tuple(rgb.shape) != (*self.source_hw, 3) or str(rgb.dtype) != "uint8":
            raise ValueError("Input changed resolution or pixel layout during decoding")
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device).float().div_(127.5).sub_(1)
        if self.scale != 1:
            x = F.interpolate(x, size=self.hw, mode="bilinear", align_corners=False)
        ph, pw = self.padded
        h, w = self.hw
        return F.pad(x, (0, pw - w, 0, ph - h), mode="reflect")


class Blend:
    """One temporal group on the host. Never allocates by file duration."""
    def __init__(self, grid, divisor):
        self.grid, self.divisor = grid, divisor
        self.buffer = None
        self.index = 0

    def add(self, value):
        if self.index >= len(self.grid.tiles):
            raise RuntimeError("Duplicate tile")
        tile = self.grid.tiles[self.index]
        self.index += 1
        if value.shape[-2:] != tuple(d // self.divisor for d in self.grid.tile_hw):
            raise RuntimeError("Unexpected tile shape")
        value = value.detach().to(device="cpu", dtype=torch.float32)
        if len(self.grid.tiles) == 1:
            self.buffer = value
            return
        weights, _ = self.grid.weights(self.divisor)
        if self.buffer is None:
            self.buffer = torch.zeros(*value.shape[:-2], *(d // self.divisor for d in self.grid.padded))
        dst = tile.crop(self.buffer, self.divisor)
        if dst.shape != value.shape:
            raise RuntimeError("Tiles emitted different temporal extents")
        dst.addcmul_(value, weights[self.index - 1])

    def finish(self):
        if self.index != len(self.grid.tiles):
            raise RuntimeError("Incomplete tile group")
        if self.index > 1:
            self.buffer.div_(self.grid.weights(self.divisor)[1])
        value, self.buffer = self.buffer, None
        return value
