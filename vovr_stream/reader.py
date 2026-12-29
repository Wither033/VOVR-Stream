"""Forward-only reader for non-fragmented AVC MP4, with optional AAC.

FFmpeg MOV normally creates a random-access index for all packets. Here, keep
only table offsets, read entries through independent buffered cursors, and
ask libavcodec to decode packets in DTS order. A tiny MP4 header carries the
actual stsd entries into PyAV, without exposing the duration-sized tables.
Unsupported layouts fail explicitly. Users can choose the standard reader.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from itertools import islice, repeat
from pathlib import Path
import struct

import av

from .mp4 import HEADER, U64, clock_offset, u32


class Unsupported(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Unsupported("MP4 cursor: " + reason)


def pack(name, payload):
    return HEADER.pack(8 + len(payload), name) + payload


FTYP = pack(b"ftyp", b"isom\0\0\0\0isommp42")
VIDEO_ENTRIES = {b"avc1": ({"h264"}, 1)}


@dataclass(frozen=True)
class Box:
    file: object
    offset: int
    end: int

    @property
    def size(self):
        return self.end - self.offset

    def read(self, n=None):
        n = self.size if n is None else n
        require(0 <= n <= self.size and n <= 1024 * 1024, "unsupported metadata size")
        self.file.seek(self.offset)
        value = self.file.read(n)
        require(len(value) == n, "short metadata read")
        return value

    def children(self):
        pos = self.offset
        while pos + 8 <= self.end:
            self.file.seek(pos)
            n, key = HEADER.unpack(self.file.read(8))
            prefix = 8
            if n == 1:
                n = U64.unpack(self.file.read(8))[0]
                prefix = 16
            elif not n:
                n = self.end - pos
            require(prefix <= n <= self.end - pos, "invalid atom size")
            yield key, Box(self.file, pos + prefix, pos + n)
            pos += n

    def find(self, key):
        for name, box in self.children():
            if name == key:
                return box
        raise Unsupported(f"Missing MP4 box {key!r}")

    def selected(self, wanted):
        result = {}
        for name, box in self.children():
            if name in wanted:
                require(name not in result, "duplicate table")
                result[name] = box
        return result


def rows(owner, box, fmt, header=8):
    """Stream one fixed-width table. At most one 32 KiB page is live."""
    parser = struct.Struct(">" + fmt)
    n = u32(box.read(header), header - 4)
    require(n * parser.size == box.size - header, "inconsistent sample table")
    cursor = owner.stack.enter_context(owner.path.open("rb", buffering=32768))
    cursor.seek(box.offset + header)
    while n:
        batch = min(n, 32768 // parser.size)
        raw = cursor.read(batch * parser.size)
        require(len(raw) == batch * parser.size, "truncated sample table")
        yield from parser.iter_unpack(raw)
        n -= batch


def expand(owner, box, signed=False):
    for count, delta in rows(owner, box, "Ii" if signed else "II"):
        require(count > 0, "empty time run")
        yield from repeat(delta, count)


def unpack_edits(edts):
    if edts is None:
        return 0, 0, 0
    data = edts.find(b"elst").read()
    n = u32(data, 4)
    require(n in (1, 2) and data[0] in (0, 1), "complex edit list")
    fmt = struct.Struct(">Qqhh" if data[0] else ">Iihh")
    delay = 0
    for i in range(n):
        duration, start, speed, fraction = fmt.unpack_from(data, 8 + i * fmt.size)
        require((speed, fraction) == (1, 0), "non-unit edit rate")
        if i < n - 1:
            require(start == -1, "discontinuous edits")
            delay = duration
        else:
            require(start >= 0, "empty edit")
            return delay, start, duration


def clock(data):
    off = clock_offset(data)
    scale = u32(data, off)
    require(0 < scale <= 2**31 - 1, "invalid track clock")
    duration = U64.unpack_from(data, off + 4)[0] if data[0] else u32(data, off + 4)
    return scale, duration


class Track:
    def __init__(self, owner, trak, movie_scale):
        self.owner = owner
        part = trak.selected({b"tkhd", b"edts", b"mdia"})
        header = part[b"tkhd"].read()
        mdia = part[b"mdia"]
        mdhd, handler = mdia.find(b"mdhd").read(), mdia.find(b"hdlr").read()
        self.scale, self.duration = clock(mdhd)
        self.tb = Fraction(1, self.scale)
        kind = handler[8:12]
        require(kind in (b"vide", b"soun"), "additional track type")
        self.video = kind == b"vide"
        if self.video:
            matrix = struct.unpack_from(">9i", header, clock_offset(header) + (32 if header[0] else 28))
            require(matrix == (65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30),
                    "display matrix needs native handling")
        delay, self.start, visible = unpack_edits(part.get(b"edts"))
        self.delay = round(Fraction(delay * self.scale, movie_scale))
        self.visible = round(Fraction(visible * self.scale, movie_scale)) if visible else self.duration
        require(0 < self.visible and 0 < self.duration, "unknown clip duration")
        minf = mdia.find(b"minf")
        tables = minf.find(b"stbl")
        q = self.tables = tables.selected({b"stsd", b"stts", b"ctts", b"stsc", b"stsz",
                                          b"stco", b"co64", b"stss", b"senc", b"saiz"})
        require(not ({b"senc", b"saiz"} & set(q)), "encrypted or auxiliary samples")
        require((b"stco" in q) != (b"co64" in q), "chunk offset layout")
        desc = q[b"stsd"].read()
        self.entry = desc[12:16]
        allowed = VIDEO_ENTRIES if self.video else {b"mp4a"}
        require(u32(desc, 4) == 1 and self.entry in allowed, "unsupported codec or sample description change")
        require(b"sinf" not in desc, "protected sample entry")
        self.fixed, self.count = struct.unpack_from(">II", q[b"stsz"].read(12), 4)
        require(self.count > 0 and self.count <= owner.size, "invalid sample count")
        require(q[b"stsz"].size == 12 + (0 if self.fixed else 4 * self.count), "invalid stsz")
        require(b"stsc" in q and b"stts" in q, "missing timing table")
        if self.video:
            cts = q[b"ctts"].read(16) if b"ctts" in q else None
            require(cts is None or cts[0] == 0, "signed composition offsets")
            require(self.start == (u32(cts, 12) if cts else 0), "cut within GOP or nonstandard preroll")
        else:
            require(self.start <= 1024 and b"ctts" not in q, "complex audio timing")
        # No externally supplied data references are used. The header
        # describes a local media stream for codec setup only.
        base = b"vmhd" if self.video else b"smhd"
        dref = pack(b"dref", struct.pack(">II", 0, 1) + pack(b"url ", b"\0\0\0\1"))
        table = (pack(b"stsd", desc) + pack(b"stts", bytes(8)) + pack(b"stsc", bytes(8))
                 + pack(b"stsz", bytes(12)) + pack(b"stco", bytes(8)))
        edit = b""
        if not self.video and self.start:
            # An empty audio table loses codecpar.initial_padding, needed
            # when Matroska translates AAC priming into CodecDelay. Probe
            # at most two real packets with the original timeline edit.
            require(not owner.audio_probe, "multiple AAC tracks")
            sizes = []
            for offset, size in islice(self.offsets(), 2):
                require(size <= 65536, "oversized AAC sample")
                trak.file.seek(offset)
                owner.audio_probe += trak.file.read(size)
                sizes.append(size)
            n = len(sizes)
            require(n >= 1 and len(owner.audio_probe) == sum(sizes), "missing AAC preroll")
            table = (pack(b"stsd", desc) + pack(b"stts", struct.pack(">4I", 0, 1, n, 1024))
                     + pack(b"stsc", struct.pack(">5I", 0, 1, 1, n, 1))
                     + pack(b"stsz", struct.pack(f">{3+n}I", 0, 0, n, *sizes))
                     + pack(b"stco", struct.pack(">3I", 0, 1, len(FTYP) + 8)))
            edit = pack(b"edts", part[b"edts"].read())
        info = pack(base, minf.find(base).read()) + pack(b"dinf", dref) + pack(b"stbl", table)
        media = pack(b"mdhd", mdhd) + pack(b"hdlr", handler) + pack(b"minf", info)
        self.header = pack(b"trak", pack(b"tkhd", header) + edit + pack(b"mdia", media))

    def offsets(self):
        owner, q = self.owner, self.tables
        chunks = rows(owner, q[b"stco"], "I") if b"stco" in q else rows(owner, q[b"co64"], "Q")
        layout = rows(owner, q[b"stsc"], "III")
        first = next(layout, None)
        require(first and first[0] == 1, "first chunk missing")
        sizes = repeat((self.fixed,)) if self.fixed else rows(owner, q[b"stsz"], "I", 12)
        n = 0
        for index, (offset,) in enumerate(chunks, 1):
            if first and index == first[0]:
                _, count, description = first
                require(description == 1 and 0 < count <= self.count - n, "chunk layout")
                first = next(layout, None)
            for _ in range(count):
                row = next(sizes, None)
                require(row is not None and n < self.count, "incomplete size table")
                size = row[0]
                require(0 < size <= 64 * 1024 * 1024 and offset + size <= owner.size, "invalid packet extent")
                yield offset, size
                n += 1
                offset += size
        require(n == self.count, "truncated chunk sequence")

    def packets(self):
        q = self.tables
        dt = expand(self.owner, q[b"stts"])
        cts = expand(self.owner, q[b"ctts"]) if b"ctts" in q else repeat(0)
        sync = rows(self.owner, q[b"stss"], "I") if b"stss" in q else None
        key = next(sync, (0,))[0] if sync is not None else 0
        dts = self.delay - self.start
        cursor = self.owner.stack.enter_context(self.owner.path.open("rb", buffering=65536))
        for i, (offset, size) in enumerate(self.offsets(), 1):
            duration, composition = next(dt, None), next(cts, None)
            require(duration and composition is not None, "missing sample timing")
            cursor.seek(offset)
            data = cursor.read(size)
            require(len(data) == size, "short packet payload")
            packet = av.Packet(data)
            packet.stream = self.stream
            packet.time_base = self.tb
            packet.pts, packet.dts = dts + composition, dts
            packet.duration = duration
            packet.is_keyframe = sync is None or key == i
            if key == i:
                key = next(sync, (0,))[0]
            if not self.video:
                skip = self.start if i == 1 else 0
                trim = 0
                if i == self.count:
                    keep = min(duration, self.delay + self.visible - dts)
                    require(0 < keep <= 1024, "unsupported AAC tail edit")
                    trim = 1024 - keep
                    packet.duration = 1024
                if skip or trim:
                    data_type = av.packet.packet_sidedata_type_from_literal("skip_samples")
                    side = av.packet.PacketSideData(data_type, 10)
                    side.update(struct.pack("<IIBB", skip, trim, 0, 0))
                    packet.set_sidedata(side)
            dts += duration
            yield packet
        tail = av.Packet()
        tail.stream = self.stream
        tail.time_base = self.tb
        yield tail


class IndexedMP4:
    """Decode using one rolling cursor per sample table rather than an AVIndex."""
    def __init__(self, path):
        self.path = Path(path)
        self.stack = ExitStack()
        try:
            self._open()
        except (Unsupported, KeyError, struct.error, av.error.FFmpegError, ValueError) as e:
            self.close()
            raise Unsupported(str(e)) from e
        except BaseException:
            self.close()
            raise

    def _open(self):
        self.size = self.path.stat().st_size
        file = self.stack.enter_context(self.path.open("rb"))
        root = Box(file, 0, self.size)
        movie = root.find(b"moov")
        mvhd = movie.find(b"mvhd").read()
        movie_scale, _ = clock(mvhd)
        self.audio_probe = b""
        tracks = []
        for kind, box in movie.children():
            require(kind != b"mvex", "fragmented input")
            if kind == b"trak":
                require(len(tracks) < 2, "additional tracks")
                tracks.append(Track(self, box, movie_scale))
        require(sum(t.video for t in tracks) == 1, "expected one video track")
        header = (FTYP + pack(b"mdat", self.audio_probe) +
                  pack(b"moov", pack(b"mvhd", mvhd) + b"".join(t.header for t in tracks)))
        self.meta = self.stack.enter_context(av.open(BytesIO(header), mode="r", format="mp4"))
        self.streams = self.meta.streams
        require(len(self.streams) == len(tracks), "incomplete codec metadata")
        self.tracks = tracks
        for t, stream in zip(tracks, self.streams):
            t.stream = stream
            codec = stream.codec_context
            if t.video:
                names, version = VIDEO_ENTRIES[t.entry]
                require(codec.name in names and codec.extradata and codec.extradata[0] == version,
                        "unsupported video codec configuration")
                self.video = t
                self.rate = Fraction(t.count * t.scale, t.duration).limit_denominator(1_000_000)
                self.video_end = (t.delay + t.visible) * t.tb
            else:
                require(codec.initial_padding == t.start, "AAC priming mismatch")
                require(codec.name == "aac" and codec.extradata and codec.extradata[0] >> 3 == 2
                        and codec.sample_rate == t.scale, "requires AAC-LC with sample clock")
        self.start_time = round(min(t.delay * t.tb for t in tracks) * av.time_base)

    def close(self):
        self.stack.close()

    def decode(self, stream):
        require(stream is self.video.stream, "unexpected video stream")
        for packet in self.video.packets():
            for frame in packet.decode():
                frame.time_base = self.video.tb
                require(frame.pts is not None, "missing video timestamp")
                yield frame

    def demux(self, *streams):
        require(len(streams) == 1 and streams[0].type == "audio", "expected a single audio stream")
        yield from self.tracks[streams[0].index].packets()
