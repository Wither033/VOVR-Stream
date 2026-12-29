"""Estimate a job's working set without changing ComfyUI's process limits."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import psutil
import torch

MIB = 1024 ** 2


@dataclass(frozen=True)
class Plan:
    storage: str
    resident: int
    tiled: bool
    ram_mib: int
    vram_mib: int


def plan_for(grid, device, ram_mib, vram_mib):
    """Use actual free memory and requested budgets as planning targets."""
    if min(ram_mib, vram_mib) < 0:
        raise ValueError("Memory budgets cannot be negative.")
    host = psutil.virtual_memory().available // MIB - 4096
    allowed = min(host, ram_mib) if ram_mib else host
    area = math.prod(grid.padded)
    pixels = math.prod(grid.tile_hw)
    tiles = len(grid.tiles)
    tiled = area > 512 ** 2
    enc_pixels = pixels if tiled else area

    # Two retained latent frames, keys and values, 30 blocks, BF16 on CUDA.
    kv = pixels // 256 * 2 * 2 * 30 * 1536 * 2
    codec = 360 * enc_pixels * (tiles if tiled else 1) + 640 * pixels * tiles
    state = math.ceil((tiles * (kv + 2 * 1024 * 768 * 4) + codec) / MIB)
    canvas = math.ceil(area * (32 * 12 + 14 * 12 + 100) / MIB)
    resident, storage, budget = 30, "cpu", 0
    if device.type == "cuda":
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("VOVR-Fast requires native BF16 support on CUDA. Select cpu.")
        free = torch.cuda.mem_get_info(device)[0] // MIB - 1536
        budget = min(free, vram_mib or 6400)
        transient = 960 + math.ceil((2100 * max(pixels, enc_pixels) + 20 * area) / MIB)
        if tiles == 1 and budget >= transient + 30 * 94 + state:
            storage = str(device)
        room = budget - transient - (state if storage != "cpu" else 0)
        resident = min(30, room // 94)
        if resident < 1:
            raise MemoryError("Insufficient free VRAM for the selected tile. Reduce tile size or select cpu.")
        weights = 2100 + (30 - resident) * 94
        ram = weights + canvas + (state if storage == "cpu" else 0)
    else:
        # The CPU route retains FP32 weights and computes in FP32.
        ram = 9800 + canvas + 2 * state
    if ram > allowed:
        raise MemoryError(f"Estimated working RAM {ram} MiB, job allowance {max(0, allowed)} MiB. "
                          "Preserve 4096 MiB for the host. Reduce scale or overlap, or free RAM.")
    return Plan(storage, resident, tiled, ram, budget)


class JobProgress:
    """Translate engine boundaries into host cancellation and progress events."""
    def __init__(self, device, total, interrupt, report):
        self.device = device
        self.total = total
        self.interrupt = interrupt
        self.report = report
        self.next_check = 0.0

    def guard(self):
        self.interrupt()
        now = time.monotonic()
        if now < self.next_check:
            return
        self.next_check = now + 2
        if psutil.virtual_memory().available < 2048 * MIB:
            raise MemoryError("Low system RAM. The unfinished video will be discarded.")
        if self.device.type == "cuda" and torch.cuda.mem_get_info(self.device)[0] < 768 * MIB:
            raise MemoryError("Low GPU headroom. Lower the VRAM budget or select cpu.")

    def loading(self, name, index=0, total=0):
        self.guard()
        if total:
            self.report(50 + 100 * index // total)

    def __call__(self, stats):
        self.guard()
        if self.total:
            self.report(min(990, 150 + 840 * stats.frames_returned // self.total))
