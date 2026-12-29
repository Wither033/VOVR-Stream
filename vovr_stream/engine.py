"""Bounded file-order VOVR-Fast scheduler. Only one timeline per Stream."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache
import time

import torch

from .models import CFG, Models
from .tiles import Blend, Grid
from .upstream.lrdec import StreamingLRDecoder
from .upstream.tae import StreamingTAEBi
from .windows import active_ranges


def group_first(index):
    return 0 if not index else 4 * index - 3


def padded_length(n):
    if n < 1:
        raise ValueError("The video contains no decodable frames")
    return ((n - 1 + 3) // 4) * 4 + 1


def _to_device(seq, device):
    """Move *only* state, never shared module weights or an entire video."""
    for state in seq.states:
        for name in ("past", "pending"):
            x = getattr(state, name, None)
            if x is not None:
                setattr(state, name, x.to(device))
        if hasattr(state, "buf"):
            state.buf = [x.to(device) for x in state.buf]


@dataclass
class Counters:
    frames_read: int = 0
    frames_returned: int = 0
    padded_frames: int = 0
    latents: int = 0
    windows: int = 0
    frames_before_first_output: int = 0
    outputs_before_eof: int = 0
    max_reference_frames: int = 0
    max_encoder_group: int = 0
    max_output_group: int = 0
    max_dino_range: int = 0
    max_kv_latents: int = 0
    kv_reuses: int = 0
    dino_calls: int = 0

    def snapshot(self):
        return asdict(self)


class TileState:
    def __init__(self, model, tile, refs, storage):
        self.kv = model.dit.new_kv_cache()
        for layer in self.kv:
            layer["store"] = storage
        self.history = None
        self.offset = 0

        @lru_cache(maxsize=16)
        def lr_frame(i):
            # Original fast decoder uses a half-precision host reference,
            # converted to float32 at injection. A missing index is an error.
            x = tile.crop(refs[i])
            return x.to(device=model.device, dtype=torch.float16).float()

        self.get_ref = lr_frame
        self.decoder = StreamingLRDecoder(model.decoder, lr_frame)

    def close(self):
        self.kv.clear()
        self.history = None
        self.get_ref.cache_clear()
        # Break the LRDec injection callbacks' cycle on cancellation or EOF.
        self.decoder.seq.states.clear()


class Stream:
    """Frame-order driver. State survives every window, including tile switches.

    Input and output iterators contain HWC uint8 RGB arrays. The caller can
    attach arbitrary monotonically ordered timestamps in a bounded FIFO.
    """
    def __init__(self, model: Models, grid: Grid, *, seed=0, storage="cpu",
                 tiled_encoder=None, pause=0.0, progress=None):
        self.model, self.grid = model, grid
        self.device, self.storage = model.device, torch.device(storage)
        self.pause = pause
        self.progress = progress
        self.guard = getattr(progress, "guard", lambda: None)
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.stats = Counters()
        self.refs = {}
        self.started = False
        self.eof = False
        self.future = model.future["enc_future_frames"]
        self.first, self.width, self.window = CFG["chunk_attn_sizes"]
        if (self.first, self.width, self.window, self.future) != (2, 2, 2, 12):
            raise ValueError("This schedule requires VOVR-Fast with its release lookahead")
        # An aligned landscape near a split boundary can still use the
        # untiled release encoder. Large frames use synchronized tile states.
        if tiled_encoder is None:
            tiled_encoder = grid.padded[0] * grid.padded[1] > 512 * 512
        self.enc_grid = grid
        if not tiled_encoder and len(grid.tiles) > 1:
            self.enc_grid = grid.full_view()
        self.encoders = [StreamingTAEBi(model.encoder) for _ in self.enc_grid.tiles]
        self.states = [TileState(model, tile, self.refs, self.storage) for tile in grid.tiles]
        self._fed = 0
        self._decoded = 0
        self._discarded = 0

    def _read_group(self, source):
        """Read just enough samples to resolve the next complete DiT query."""
        s = self.stats
        count = self.first if s.latents == 0 else self.width
        target = 4 * (s.latents + count - 1) + 1 + self.future
        while self._fed < target:
            try:
                frame = next(source)
            except StopIteration:
                self.eof = True
                padded = padded_length(s.frames_read)
                s.padded_frames = padded - s.frames_read
                while self._fed < padded:
                    self.refs[self._fed] = self.refs[s.frames_read - 1]
                    self._fed += 1
                break
            self.refs[self._fed] = self.grid.resize(frame, self.device).cpu()
            self._fed += 1
            s.frames_read += 1
        s.max_reference_frames = max(s.max_reference_frames, len(self.refs))
        # 12 future input frames + delay of the decoder + a whole
        # 8-frame query + first-frame alignment and up to 3 repeated samples.
        if len(self.refs) > 32:
            raise RuntimeError("Reference ring exceeded the release dependency bound")

    def _encode(self, begin):
        blend = Blend(self.enc_grid, 8)
        for tile, encoder in zip(self.enc_grid.tiles, self.encoders):
            self.guard()
            _to_device(encoder.enc, self.device)
            values = []
            with self.model.autocast():
                for idx in range(begin, self._fed):
                    x = tile.crop(self.refs[idx]).to(self.device).contiguous()
                    values.extend(encoder.encode(x))
                if self.eof:
                    values.extend(encoder.flush_encoder())
            _to_device(encoder.enc, self.storage)
            if not 1 <= len(values) <= 5:
                raise RuntimeError(f"Unexpected number of resolved latents: {len(values)}")
            blend.add(torch.stack(values, 2))
        raw = blend.finish()
        available = (self._fed - 1) // 4 + 1
        expected = available - self.stats.latents if self.eof else self.width
        if raw.size(2) != expected:
            raise RuntimeError(f"Encoder produced {raw.size(2)} latents, expected {expected}")
        self.stats.max_encoder_group = max(self.stats.max_encoder_group, raw.size(2))
        return (raw - self.model.mean) / self.model.std

    def _predict(self, chunk):
        s = self.stats
        count, start = chunk.size(2), s.latents
        _, end, lo = active_ranges(start, count, CFG["chunk_attn_sizes"])[0]
        # One CPU draw per absolute latent, then crop. Independent of movie
        # duration, tiling, tile order, EOS truncation and GPU residency.
        noise = torch.stack([torch.randn(1, 16, *self.grid.latent_hw, generator=self.rng)
                             for _ in range(count)], 2) * CFG["gan_noise_scale"]
        blend = Blend(self.grid, 8)
        for tile, state in zip(self.grid.tiles, self.states):
            self.guard()
            if state.offset != start:
                raise RuntimeError("Tile state was advanced out of order")
            with self.model.autocast():
                current = torch.stack([
                    self.model.dino(tile.crop(self.refs[group_first(i)]).to(self.device).contiguous())
                    for i in range(start, end)
                ], 1)
            s.dino_calls += count
            context = current
            if start:
                if state.history is None or state.history.size(1) != start - lo:
                    raise RuntimeError("DINO history is out of sync")
                if not all("k" in cache and "v" in cache for cache in state.kv):
                    raise RuntimeError("Lost temporal attention history")
                context = torch.cat((state.history.to(self.device), current), 1)
                s.kv_reuses += 1
            if context.size(1) != end - lo:
                raise RuntimeError("Unexpected visual context")
            s.max_dino_range = max(s.max_dino_range, context.size(1))
            state.history = current.to(self.storage)
            context = context.mean(1, keepdim=True)
            v = self.model.denoise(tile.crop(chunk, 8).to(self.device),
                                   tile.crop(noise, 8).to(self.device), context, state.kv, start)
            state.offset = end
            tokens = tile.h * tile.w // 256
            expected = min(end, self.width * (self.window - 1))
            if not all(c["k"].size(1) == c["v"].size(1) == expected * tokens for c in state.kv):
                raise RuntimeError("KV capacity or alignment error")
            s.max_kv_latents = max(s.max_kv_latents, expected)
            blend.add(v)
            if self.pause:
                time.sleep(self.pause)
        s.latents = end
        s.windows += 1
        return blend.finish() * self.model.std + self.model.mean

    def _decode(self, z, final):
        blend = Blend(self.grid, 1)
        count = None
        for tile, state in zip(self.grid.tiles, self.states):
            self.guard()
            dec = state.decoder
            _to_device(dec.seq, self.device)
            with self.model.autocast():
                frames = []
                for latent in tile.crop(z, 8).to(self.device).unbind(2):
                    frames.extend(dec.decode(latent.contiguous()))
                if final:
                    frames.extend(dec.flush())
            state.get_ref.cache_clear()
            _to_device(dec.seq, self.storage)
            if count is not None and count != len(frames):
                raise RuntimeError("Decoders emitted inconsistent frame counts")
            count = len(frames)
            if count:
                blend.add(torch.cat(frames, 0))
        if count:
            self.stats.max_output_group = max(self.stats.max_output_group, count)
            return blend.finish()
        return ()

    @torch.inference_mode()
    def frames(self, source):
        if self.started:
            raise RuntimeError("Start a new Stream for each input")
        self.started = True
        source = iter(source)
        s = self.stats
        h, w = self.grid.hw
        try:
            while not self.eof:
                begin = self._fed
                self._read_group(source)
                resolved = self._encode(begin)
                for i in range(0, resolved.size(2), self.width):
                    chunk = resolved[:, :, i:i + self.width]
                    final = self.eof and i + self.width >= resolved.size(2)
                    z = self._predict(chunk)
                    out = self._decode(z, final)
                    for rgb in out:
                        self._decoded += 1
                        # All LR injection stages have consumed this reference.
                        del self.refs[self._discarded]
                        self._discarded += 1
                        if self._decoded > s.frames_read:
                            if not self.eof:
                                raise RuntimeError("Decoder advanced ahead of the source")
                            continue
                        if not s.frames_returned:
                            s.frames_before_first_output = s.frames_read
                        s.frames_returned += 1
                        if not self.eof:
                            s.outputs_before_eof += 1
                        view = rgb[:, :h, :w]
                        if not torch.isfinite(view).all().item():
                            raise FloatingPointError("The model emitted non-finite pixels")
                        yield ((view * 0.5 + 0.5).clamp_(0, 1).mul_(255).round_()
                               .to(torch.uint8).permute(1, 2, 0).contiguous().numpy())
                    del z, out
                    if self.progress is not None:
                        self.progress(s)
                del resolved, chunk
            if self.refs or self._decoded != self._fed or s.frames_read != s.frames_returned:
                raise RuntimeError(f"Unbalanced stream at EOF: {s.snapshot()}")
        finally:
            self.refs.clear()
            self.encoders.clear()
            for state in self.states:
                state.close()
            self.states.clear()
