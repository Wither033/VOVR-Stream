"""Timestamped, bounded PyAV I/O. No frame directories or full-length concat."""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
import math
import os
from pathlib import Path
import tempfile

import av
from av.video.reformatter import Colorspace
import numpy as np

from .reader import IndexedMP4, Unsupported


@dataclass(frozen=True, slots=True)
class Stamp:
    time: Fraction
    duration: Fraction


def _seconds(frame):
    if frame.pts is None or frame.time_base is None:
        raise ValueError("Missing video presentation timestamp. Remux the source with valid timestamps.")
    return frame.pts * frame.time_base


class Source:
    """Decode in presentation order with one frame of duration lookahead."""
    def __init__(self, path, reader="standard"):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(str(self.path))
        if reader not in ("standard", "mp4_cursor"):
            raise ValueError("Unknown video reader")
        self.bounded = reader == "mp4_cursor"
        self.reader_name = reader
        try:
            self.container = (IndexedMP4(self.path) if self.bounded else
                              av.open(str(self.path), "r", options={"protocol_whitelist": "file"}))
        except Unsupported as error:
            raise ValueError(f"{error}. Select the standard reader for other layouts.") from error
        try:
            self.video = next((v for v in self.container.streams.video
                               if not v.disposition & av.stream.Disposition.attached_pic), None)
            if self.video is None:
                raise ValueError("No video stream")
            self.video.thread_count = 2
            self.decode = self.container.decode(self.video)
            self.first = next(self.decode, None)
            if self.first is None:
                raise ValueError("Empty video stream")
            if self.first.color_trc in (16, 18):
                raise ValueError("PQ/HLG input needs SDR tone mapping before VOVR-Fast")
            self.rotation = self.first.rotation
            if self.rotation % 90:
                raise ValueError("Only right-angle rotation metadata is supported")
            self.hw = self.first.height, self.first.width
            sar = Fraction(self.video.sample_aspect_ratio or 1)
            if self.rotation % 180:
                self.hw = self.hw[::-1]
                sar = 1 / sar
            self.sar = sar
            self.rate = (self.container.rate if self.bounded else
                         Fraction(self.video.average_rate or self.video.guessed_rate or 25))
            if not 0 < self.rate <= 1000:
                raise ValueError(f"Invalid nominal source rate {self.rate}")
            start = self.container.start_time
            self.origin = Fraction(start, av.time_base) if start is not None else _seconds(self.first)
            self.pending = deque()
            self.high_water = 0
            self.done = False
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.container.close()

    def frames(self):
        prev, self.first = self.first, None
        if prev is None:
            raise RuntimeError("Source already consumed")
        last_duration = 1 / self.rate
        while prev is not None:
            curr = next(self.decode, None)
            pts = _seconds(prev)
            if curr is not None:
                duration = _seconds(curr) - pts
            else:
                duration = (prev.duration * prev.time_base if prev.duration and prev.duration > 0
                            else last_duration)
            if duration <= 0:
                raise ValueError("Video timestamps are duplicate or decreasing")
            if prev.rotation != self.rotation:
                raise ValueError("Mid-stream rotation change")
            if prev.is_corrupt:
                raise ValueError(f"Corrupt source frame at {float(pts):.6f}s")
            if len(self.pending) >= 36:
                raise RuntimeError("Timestamp queue exceeded the video dependency bound")
            self.pending.append(Stamp(pts - self.origin, duration))
            self.high_water = max(self.high_water, len(self.pending))
            space = {1: Colorspace.ITU709, 5: Colorspace.ITU601, 6: Colorspace.ITU601,
                     9: Colorspace.BT2020}.get(prev.colorspace)
            kwargs = {} if space is None else {"src_colorspace": space}
            rgb = prev.to_ndarray(format="rgb24", **kwargs)
            if self.rotation:
                rgb = np.ascontiguousarray(np.rot90(rgb, self.rotation // 90))
            yield rgb
            prev, last_duration = curr, duration
        self.done = True


class Audio:
    """Read audio from an independent demux cursor, never a movie-sized FIFO.

    This also works for non-interleaved MOV/MP4. The video cursor can stall
    for inference while only one audio packet awaits the next video clock.
    """
    def __init__(self, stack, source, mux, mode, is_mp4):
        self.origin = source.origin
        self.out = mux
        self.modes = []
        self.count = 0
        self.starts = {}
        self.timing = {}
        self.cursor = None
        self.tracks = {}
        self.primed = False
        if mode == "none" or not source.container.streams.audio:
            return
        self.cursor = source.container if source.bounded else stack.enter_context(
            av.open(str(source.path), "r", options={"protocol_whitelist": "file"}))
        for stream in self.cursor.streams.audio:
            codec = stream.codec_context.name
            copyable = not is_mp4 or codec in {"aac", "mp3", "ac3", "eac3", "alac"}
            if mode == "copy" and not copyable:
                raise ValueError(f"Cannot copy {codec} to MP4. Select auto or aac.")
            copy = mode == "copy" or (mode == "auto" and copyable)
            if copy:
                target = mux.add_stream_from_template(stream)
                resampler = None
            else:
                stream.thread_count = 1
                rate = stream.rate if stream.rate in (32000, 44100, 48000) else 48000
                target = mux.add_stream("aac", rate=rate)
                layout = stream.layout.name
                target.layout = layout
                target.bit_rate = max(96000, 80000 * stream.channels)
                target.codec_context.thread_count = 1
                resampler = av.AudioResampler(format="fltp", layout=layout, rate=rate)
            for key in ("language", "title"):
                if key in stream.metadata:
                    target.metadata[key] = stream.metadata[key]
            self.tracks[stream.index] = (target, resampler)
            self.modes.append(f"{codec}:" + ("copy" if copy else "aac"))
        self.iterator = self.packets()

    def packets(self):
        for packet in self.cursor.demux(*self.cursor.streams.audio):
            target, resampler = self.tracks[packet.stream.index]
            if resampler is None:
                if not packet.size:
                    continue
                if packet.dts is None or packet.pts is None:
                    raise ValueError("Audio packet without timestamps. Select aac for audio.")
                shift = round(self.origin / packet.time_base)
                packet.dts -= shift
                packet.pts -= shift
                # AAC/MOV may signal the clipped end only as SKIP_SAMPLES.
                # Fragmented MP4 has no finite edit to hide decoder padding.
                # Give its final trun the exact duration on the track clock.
                if packet.has_sidedata("skip_samples") and packet.duration:
                    side = bytes(packet.get_sidedata("skip_samples"))
                    discard = int.from_bytes(side[4:8], "little")
                    if discard and packet.stream.rate:
                        ticks = round(Fraction(discard, packet.stream.rate) / packet.time_base)
                        if 0 < ticks < packet.duration:
                            packet.duration -= ticks
                packet.stream = target
                yield packet
            else:
                for frame in packet.decode():
                    if frame.pts is None:
                        raise ValueError("Cannot synchronize audio frames without PTS")
                    frame.pts -= round(self.origin / frame.time_base)
                    for converted in resampler.resample(frame):
                        yield from target.encode(converted)
        for target, resampler in self.tracks.values():
            if resampler is not None:
                for frame in resampler.resample(None):
                    yield from target.encode(frame)
                yield from target.encode(None)

    def until(self, clock):
        if self.cursor is None:
            return
        if not self.primed:
            self.packet = next(self.iterator, None)
            self.primed = True
        while self.packet is not None:
            if clock is not None and self.packet.dts * self.packet.time_base > clock:
                break
            pkt = self.packet
            track = pkt.stream.index + 1
            first = self.starts.setdefault(track, pkt.dts * pkt.time_base)
            if pkt.pts is not None and pkt.duration is not None:
                span = (pkt.pts + pkt.duration) * pkt.time_base - first
                codec = pkt.stream.codec_context
                coded = (codec.frame_size or 1024) if codec.name == "aac" else 0
                self.timing[track] = (span, coded)
            self.out.mux(pkt)
            self.count += 1
            self.packet = next(self.iterator, None)


class Sink:
    """Write one video frame in, one packet out, preserving VFR sample durations."""
    def __init__(self, stack, destination, source, hw, *, crf=17, preset="veryfast", audio="auto"):
        self.path = Path(destination)
        self.hw = hw
        self.source = source
        self.count = 0
        self.packets = 0
        self.bytes_before_eof = 0
        is_mp4 = self.path.suffix.lower() == ".mp4"
        if not is_mp4 and self.path.suffix.lower() != ".mkv":
            raise ValueError("Output suffix must be .mp4 or .mkv")
        opts = {"flush_packets": "1", "max_interleave_delta": "1000000"}
        if is_mp4:
            opts.update(movflags="+frag_keyframe+delay_moov+default_base_moof+skip_trailer",
                        use_editlist="1", avoid_negative_ts="disabled",
                        movie_timescale="720000", frag_duration="2000000",
                        frag_size=str(16 * 1024 * 1024))
        else:
            opts.update(cluster_time_limit="1000")
        self.mux = stack.enter_context(av.open(str(self.path), "w", format="mp4" if is_mp4 else "matroska",
                                                options=opts))
        out = self.mux.add_stream("libx264", rate=source.rate)
        out.height, out.width = hw
        out.pix_fmt = "yuv420p" if not any(v % 2 for v in hw) else "yuv444p"
        # Cover integer multiples of the original timescale and fractional
        # frame rates exactly. Avoid growing the time base for absurd metadata.
        den = source.video.time_base.denominator
        ticks = math.lcm(den, source.rate.numerator)
        if ticks > 10_000_000:
            ticks = den
        if ticks < 10000:
            ticks *= math.ceil(10000 / ticks)
        self.tb = Fraction(1, ticks)
        out.time_base = self.tb
        cc = out.codec_context
        cc.time_base = self.tb
        cc.sample_aspect_ratio = source.sar
        cc.max_b_frames = 0
        cc.thread_count = 2
        cc.gop_size = max(1, min(48, round(source.rate)))
        cc.colorspace = cc.color_primaries = cc.color_trc = 1
        cc.color_range = 1
        out.options = {"crf": str(crf), "preset": preset, "tune": "zerolatency",
                       "x264-params": "bframes=0:rc-lookahead=0:sync-lookahead=0:force-cfr=0"}
        self.video = out
        self.audio = Audio(stack, source, self.mux, audio, is_mp4)
        self.mux.start_encoding()
        self.timings = deque()
        self.last_pts = None

    def _mux(self, packet):
        stamp = self.timings.popleft()
        packet.duration = round((stamp.time + stamp.duration) / packet.time_base) - packet.pts
        if packet.duration <= 0 or packet.pts != round(stamp.time / packet.time_base):
            raise RuntimeError("Video encoder changed sample order or duration")
        self.audio.until(packet.dts * packet.time_base)
        self.mux.mux(packet)
        self.packets += 1

    def write(self, rgb):
        stamp = self.source.pending.popleft()
        if tuple(rgb.shape) != (*self.hw, 3) or rgb.dtype != np.uint8:
            raise ValueError("Unexpected output shape or pixel format")
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame = frame.reformat(format=self.video.pix_fmt, dst_colorspace=Colorspace.ITU709)
        frame.time_base = self.tb
        frame.pts = round(stamp.time / self.tb)
        frame.duration = round((stamp.time + stamp.duration) / self.tb) - frame.pts
        if self.last_pts is not None and frame.pts <= self.last_pts:
            raise ValueError("Selected time base cannot represent distinct input timestamps")
        self.last_pts = frame.pts
        if len(self.timings) >= 8:
            raise RuntimeError("Excessive encoder delay")
        self.timings.append(stamp)
        for packet in self.video.encode(frame):
            self._mux(packet)
        self.count += 1
        if not self.source.done and self.count % 8 == 0:
            self.bytes_before_eof = max(self.bytes_before_eof, self.path.stat().st_size)

    def finish(self):
        for packet in self.video.encode(None):
            self._mux(packet)
        self.audio.until(None)
        if not self.source.done or self.source.pending or self.timings or self.count != self.packets:
            raise RuntimeError("Unmatched timestamps at end of file")
        return {"reader": self.source.reader_name,
                "video_packets": self.packets, "audio_packets": self.audio.count,
                "audio": self.audio.modes, "timestamp_queue_peak": self.source.high_water,
                "mux_bytes_before_eof": self.bytes_before_eof, "nominal_rate": str(self.source.rate),
                "time_base": str(self.video.time_base)}


@contextmanager
def output_file(path, source, hw, *, overwrite=False, **opts):
    """Publish atomically after draining encoders and successfully closing mux."""
    fragmented = opts.pop("fragmented", False)
    path = Path(path).absolute()
    if path.resolve() == source.path.resolve():
        raise ValueError("Output must differ from the input")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists. Queue a new job to generate a different filename.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".part" + path.suffix, dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        with ExitStack() as stack:
            sink = Sink(stack, tmp, source, hw, **opts)
            yield sink
            sink.result = sink.finish()
        if not fragmented and path.suffix.lower() == ".mp4":
            from .mp4 import finalize
            sink.result.update(finalize(tmp, sink.audio.timing))
        if overwrite:
            os.replace(tmp, path)
        elif os.name == "nt":
            tmp.rename(path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
