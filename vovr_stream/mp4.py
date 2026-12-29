"""Finalize our own no-B-frame fMP4 with bounded RAM and no media copy.

libavformat can stream fragments, but a normal MP4 writer keeps length-sized
sample tables in memory. Some readers also forget the AAC tail discard of a
fragmented track. Keep mdat and every sample offset in place, write the sample
tables incrementally on scratch storage, then append a normal moov with finite
edit lists. Only generated, private .part files are processed here.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from fractions import Fraction
import math
from pathlib import Path
import shutil
import struct
import tempfile

U32 = struct.Struct(">I")
U64 = struct.Struct(">Q")
HEADER = struct.Struct(">I4s")
MAX_BOX = 16 * 1024 * 1024


def u32(buf, pos):
    return U32.unpack_from(buf, pos)[0]


def check(test, message):
    if not test:
        raise ValueError("Unexpected local MP4 structure: " + message)


def children(body):
    pos = 0
    while pos < len(body):
        size, kind = HEADER.unpack_from(body, pos)
        check(8 <= size <= len(body) - pos, repr(kind))
        yield kind, body[pos + 8:pos + size]
        pos += size


def find(body, kind):
    return next(item for key, item in children(body) if key == kind)


@contextmanager
def atom(file, kind):
    start = file.tell()
    file.write(HEADER.pack(0, kind))
    yield
    stop = file.tell()
    file.seek(start)
    file.write(U32.pack(stop - start))
    file.seek(stop)


def small(file, kind, data):
    file.write(HEADER.pack(len(data) + 8, kind))
    file.write(data)


def clock_offset(body):
    return 20 if body[0] == 1 else 12


def with_duration(body, value, track=False):
    """Rewrite mvhd/mdhd/tkhd and promote long durations to version 1."""
    n = 8 if track else 4  # track id + reserved, or timescale
    off = clock_offset(body) + n
    if body[0] == 1:
        return body[:off] + U64.pack(value) + body[off + 8:]
    if value < 2**32:
        return body[:off] + U32.pack(value) + body[off + 4:]
    return (b"\x01" + body[1:4] + U64.pack(u32(body, 4)) + U64.pack(u32(body, 8))
            + body[12:off] + U64.pack(value) + body[off + 4:])


def edits(body):
    if body is None:
        return 0, 0
    elst = find(body, b"elst")
    row = struct.Struct(">Qqhh" if elst[0] == 1 else ">Iihh")
    n = u32(elst, 4)
    check(n in (1, 2), "edit count")
    delay, media_start = 0, 0
    for i in range(n):
        duration, start, speed, frac = row.unpack_from(elst, 8 + i * row.size)
        check(speed == 1 and frac == 0, "edit rate")
        if start == -1:
            delay = duration
        else:
            media_start = start
    return delay, media_start


class Tables:
    def __init__(self, stack, scratch, body, movie_scale):
        self.body = body
        self.movie_scale = movie_scale
        entries = dict(children(body))
        tk = entries[b"tkhd"]
        mdia = entries[b"mdia"]
        md = find(mdia, b"mdhd")
        self.video = find(mdia, b"hdlr")[8:12] == b"vide"
        self.id = u32(tk, clock_offset(tk))
        self.scale = u32(md, clock_offset(md))
        self.delay, self.trim_start = edits(entries.get(b"edts"))
        self.data = {}
        for key in (b"stts", b"stsc", b"stsz", b"co64", b"stss"):
            self.data[key] = stack.enter_context(
                tempfile.SpooledTemporaryFile(max_size=64 * 1024, mode="w+b", dir=scratch))
        self.chunks = self.samples = self.duration = 0
        self.last_count = self.last_duration = self.run = 0
        self.last_pending = 0

    def chunk(self, n, offset):
        self.chunks += 1
        self.data[b"co64"].write(U64.pack(offset))
        if n != self.last_count:
            self.data[b"stsc"].write(struct.pack(">III", self.chunks, n, 1))
            self.last_count = n

    def _duration(self, dt):
        if self.run and dt != self.last_duration:
            self.data[b"stts"].write(struct.pack(">II", self.run, self.last_duration))
            self.run = 0
        self.last_duration = dt
        self.run += 1

    def sample(self, size, dt, flags):
        check(dt > 0 and size > 0, "zero-length sample")
        if self.last_pending:
            self._duration(self.last_pending)
        self.last_pending = dt
        self.duration += dt
        self.samples += 1
        self.data[b"stsz"].write(U32.pack(size))
        if self.video and not flags & 0x10000:
            self.data[b"stss"].write(U32.pack(self.samples))

    def complete(self, timing):
        check(self.samples > 0 and self.last_pending > 0, "empty track")
        end = self.duration
        if timing is not None:
            span, coded = timing
            actual = round(span * self.scale)
            # A finite edit preserves AAC's final padding without changing
            # the coded samples or compressed payloads in the media stream.
            if coded:
                self.duration += max(0, coded - self.last_pending)
                self.last_pending = max(self.last_pending, coded)
            if 0 < actual <= self.duration and self.duration - actual <= max(4096, self.last_pending):
                end = actual
        self._duration(self.last_pending)
        self.data[b"stts"].write(struct.pack(">II", self.run, self.last_duration))
        check(end > self.trim_start, "invalid edit end")
        self.visible = round(Fraction((end - self.trim_start) * self.movie_scale, self.scale))
        self.movie_end = self.delay + self.visible

    def write_edits(self, out):
        entries = [(self.visible, self.trim_start)]
        if self.delay:
            entries.insert(0, (self.delay, -1))
        version = int(max(self.visible, self.delay) >= 2**32 or self.trim_start >= 2**31)
        fmt = ">Qqhh" if version else ">Iihh"
        with atom(out, b"edts"), atom(out, b"elst"):
            out.write(struct.pack(">II", version << 24, len(entries)))
            for duration, start in entries:
                out.write(struct.pack(fmt, duration, start, 1, 0))

    def write_table(self, out, body):
        small(out, b"stsd", find(body, b"stsd"))
        for key, width in ((b"stts", 8), (b"stss", 4), (b"stsc", 12), (b"stsz", 4), (b"co64", 8)):
            table = self.data[key]
            count = table.tell() // width
            if key == b"stss" and not self.video:
                continue
            check(count > 0, f"empty {key!r}")
            with atom(out, key):
                out.write(b"\x00" * (8 if key == b"stsz" else 4))
                out.write(U32.pack(count))
                table.seek(0)
                shutil.copyfileobj(table, out, length=65536)

    def write(self, out, body):
        for key, data in children(body):
            if key == b"tkhd":
                small(out, key, with_duration(data, self.movie_end, track=True))
                self.write_edits(out)
            elif key == b"edts":
                continue
            elif key == b"mdhd":
                small(out, key, with_duration(data, self.duration))
            elif key in (b"mdia", b"minf"):
                with atom(out, key):
                    self.write(out, data)
            elif key == b"stbl":
                with atom(out, key):
                    self.write_table(out, data)
            else:
                small(out, key, data)


def fragment(body, origin, tracks, length):
    for kind, traf in children(body):
        if kind != b"traf":
            continue
        head = find(traf, b"tfhd")
        flags = u32(head, 0) & 0xffffff
        track = tracks[u32(head, 4)]
        check(flags & 0x020000 and not flags & 1, "tfhd base")
        pos = 8
        defaults = {}
        for flag in (2, 8, 16, 32):
            if flags & flag:
                defaults[flag] = u32(head, pos)
                pos += 4
        check(defaults.get(2, 1) == 1, "sample description switch")
        tfdt = find(traf, b"tfdt")
        decode = (U64 if tfdt[0] else U32).unpack_from(tfdt, 4)[0]
        check(decode == track.duration, f"non-contiguous tfdt on track {track.id}")
        for name, trun in children(traf):
            if name != b"trun":
                continue
            flags = u32(trun, 0) & 0xffffff
            n = u32(trun, 4)
            check(0 < n <= 1_000_000 and flags & 1, "trun sample layout")
            start = origin + struct.unpack_from(">i", trun, 8)[0]
            check(origin < start < length, "invalid data offset")
            track.chunk(n, start)
            pos = 12
            first_flags = None
            if flags & 4:
                first_flags = u32(trun, pos)
                pos += 4
            for i in range(n):
                dt = defaults.get(8, 0)
                size = defaults.get(16, 0)
                status = defaults.get(32, 0)
                if flags & 0x100:
                    dt, pos = u32(trun, pos), pos + 4
                if flags & 0x200:
                    size, pos = u32(trun, pos), pos + 4
                if flags & 0x400:
                    status, pos = u32(trun, pos), pos + 4
                if flags & 0x800:
                    check(u32(trun, pos) == 0, "composition offset")
                    pos += 4
                if i == 0 and first_flags is not None:
                    status = first_flags
                track.sample(size, dt, status)
                start += size
            check(pos == len(trun) and start <= length, "invalid fragment extent")


def finalize(path, audio_timing):
    """Index a file in-place, skipping over the mdat payloads using seeks."""
    path = Path(path)
    length = path.stat().st_size
    with ExitStack() as stack:
        file = stack.enter_context(path.open("r+b"))
        tracks = {}
        movie = None
        pos = fragments = 0
        while pos < length:
            file.seek(pos)
            size, key = HEADER.unpack(file.read(8))
            header = 8
            if size == 1:
                size = U64.unpack(file.read(8))[0]
                header = 16
            check(header <= size <= length - pos, "truncated top-level atom")
            if key in (b"moov", b"moof"):
                check(size <= MAX_BOX, "oversized fragment metadata")
                body = file.read(size - header)
                if key == b"moov":
                    check(movie is None, "duplicate moov")
                    movie = body
                    mvhd = find(body, b"mvhd")
                    scale = u32(mvhd, clock_offset(mvhd))
                    for name, value in children(body):
                        if name == b"trak":
                            track = Tables(stack, path.parent, value, scale)
                            tracks[track.id] = track
                else:
                    fragment(body, pos, tracks, length)
                    fragments += 1
                file.seek(pos + 4)
                file.write(b"free")
            pos += size
        check(movie and fragments, "no fragments")
        for key, table in tracks.items():
            table.complete(audio_timing.get(key))
        duration = max(t.movie_end for t in tracks.values())
        file.seek(length)
        with atom(file, b"moov"):
            for key, data in children(movie):
                if key == b"mvhd":
                    small(file, key, with_duration(data, duration))
                elif key == b"trak":
                    tk = find(data, b"tkhd")
                    table = tracks[u32(tk, clock_offset(tk))]
                    with atom(file, key):
                        table.write(file, data)
                elif key != b"mvex":
                    small(file, key, data)
        return {"fragments": fragments, "index_bytes": file.tell() - length}
