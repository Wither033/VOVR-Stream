"""Time and memory boundaries for the VOVR-Fast transformer."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def active_ranges(start: int, count: int, sizes=(2, 2, 2)):
    """Global half-open query ranges and first visible key, in latent frames.

    A partial last chunk is valid only at EOS. Cost depends on this call's
    windows, even when the global index has crossed the original 1024 limit.
    """
    first, width, window = sizes
    if start < 0 or count < 1 or min(sizes) < 1:
        raise ValueError("Expected a positive window and a non-negative offset")
    if start and (start < first or (start - first) % width):
        raise ValueError(f"Unaligned latent offset {start}")
    history = (window - 1) * width
    stop = start + count
    result = []
    while start < stop:
        end = min(stop, start + (width if start else first))
        result.append((start, end, max(0, start - history)))
        start = end
    return result


def _axis(start, length, pairs, device):
    # Wan's frequencies, in float64 to retain the absolute phase at large PTS.
    exponents = torch.arange(pairs, dtype=torch.float64, device=device) / pairs
    inv = 1.0 / torch.pow(10000.0, exponents)
    pos = torch.arange(start, start + length, device=device, dtype=torch.float64)
    a = torch.outer(pos, inv)
    return torch.polar(torch.ones_like(a), a)


def phases(grid_size, dim, frame_offset, device):
    """Materialize only the positions actually used by this spatial tile."""
    t, h, w = grid_size
    nh = dim // 6
    nt = dim // 2 - 2 * nh
    tt = _axis(frame_offset, t, nt, device).view(t, 1, 1, nt).expand(t, h, w, nt)
    yy = _axis(0, h, nh, device).view(1, h, 1, nh).expand(t, h, w, nh)
    xx = _axis(0, w, nh, device).view(1, 1, w, nh).expand(t, h, w, nh)
    return torch.cat((tt, yy, xx), -1).reshape(1, t * h * w, 1, dim // 2)


def rope_apply(x, grid_size, freqs, frame_offset=0):
    # The caller has already incorporated frame_offset and grid_size into freqs.
    with torch.autocast(x.device.type, enabled=False):
        xc = torch.view_as_complex(x.double().reshape(*x.shape[:-1], -1, 2))
        return torch.view_as_real(xc * freqs).flatten(3).float()


def attention(q, k, v):
    """No causal mask within the current window. The KV range is preselected."""
    dtype = v.dtype
    q, k, v = (x.transpose(1, 2).to(dtype) for x in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous()


def execute_block(block, args, *, offload):
    if not offload:
        return block(*args)
    # Only CUDA runs with some DiT blocks on the host need staging.
    weights = {name: p.to(args[0].device) for name, p in block.named_parameters()}
    return torch.func.functional_call(block, weights, args, strict=True)
