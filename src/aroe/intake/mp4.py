from collections.abc import Iterator
from dataclasses import dataclass
from typing import BinaryIO

MP4_BRANDS = {b"isom", b"mp41", b"mp42", b"avc1", b"M4V ", b"dash", b"MSNV"}
MP4_BRANDS.update(f"iso{version}".encode() for version in range(2, 10))


def _boxes(stream: BinaryIO, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    while start < end:
        if end - start < 8:
            raise ValueError("Incomplete MP4 box header.")
        stream.seek(start)
        header = stream.read(8)
        size = int.from_bytes(header[:4], "big")
        name = header[4:8]
        header_size = 8
        if size == 1:
            if end - start < 16:
                raise ValueError("Incomplete extended MP4 box header.")
            size = int.from_bytes(stream.read(8), "big")
            header_size = 16
        elif size == 0:
            size = end - start
        if not header_size <= size <= end - start:
            raise ValueError("MP4 box exceeds its container.")
        yield name, start + header_size, start + size
        start += size


def _track_handlers(stream: BinaryIO, start: int, end: int) -> Iterator[bytes]:
    for name, track_start, track_end in _boxes(stream, start, end):
        if name != b"trak":
            continue
        for name, media_start, media_end in _boxes(stream, track_start, track_end):
            if name != b"mdia":
                continue
            for name, handler_start, handler_end in _boxes(stream, media_start, media_end):
                if name == b"hdlr" and handler_end - handler_start >= 12:
                    stream.seek(handler_start + 8)
                    yield stream.read(4)


def inspect_mp4(stream: BinaryIO, size: int) -> bool:
    """Require an MP4-compatible container with video and return audio-track presence."""
    compatible = False
    has_media = False
    handlers = set()
    for name, start, end in _boxes(stream, 0, size):
        if name == b"ftyp":
            if end - start < 8 or (end - start) % 4:
                raise ValueError("Invalid MP4 file type box.")
            stream.seek(start)
            major = stream.read(4)
            stream.read(4)  # Minor version.
            compatible = major in MP4_BRANDS or any(
                stream.read(4) in MP4_BRANDS for _ in range((end - start - 8) // 4)
            )
        elif name == b"moov":
            handlers.update(_track_handlers(stream, start, end))
        elif name == b"mdat":
            has_media |= end > start
    if not compatible or not has_media or b"vide" not in handlers:
        raise ValueError("Expected an MP4 with a video track and media data.")
    return b"soun" in handlers


def _duration(stream: BinaryIO, start: int, end: int) -> float | None:
    stream.seek(start)
    version = stream.read(1)
    layout = {b"\x00": (12, 4), b"\x01": (20, 8)}.get(version)
    if layout is None:
        return None
    offset, width = layout
    if start + offset + 4 + width > end:
        return None
    stream.seek(start + offset)
    timescale = int.from_bytes(stream.read(4), "big")
    duration = int.from_bytes(stream.read(width), "big")
    if timescale and 0 < duration < (1 << (width * 8)) - 1:
        return duration / timescale
    return None


@dataclass(frozen=True)
class VideoMetadata:
    seconds: float | None = None
    duration_source: str | None = None
    width: int | None = None
    height: int | None = None


def _dimensions(stream: BinaryIO, start: int, end: int) -> tuple[int | None, int | None]:
    stream.seek(start)
    offset = {b"\x00": 76, b"\x01": 88}.get(stream.read(1))
    if offset is None or start + offset + 8 > end:
        return None, None
    stream.seek(start + offset)
    width = int.from_bytes(stream.read(4), "big") >> 16
    height = int.from_bytes(stream.read(4), "big") >> 16
    return width or None, height or None


def probe_video(stream: BinaryIO, size: int) -> VideoMetadata:
    """Read MP4 timing headers without scanning or decoding media samples."""
    movie_duration = None
    track_duration = None
    dimensions = (None, None)
    for name, start, end in _boxes(stream, 0, size):
        if name != b"moov":
            continue
        for kind, left, right in _boxes(stream, start, end):
            if kind == b"mvhd":
                movie_duration = _duration(stream, left, right)
            if kind != b"trak":
                continue
            track_dimensions = (None, None)
            track_handler = None
            duration = None
            for box, media_start, media_end in _boxes(stream, left, right):
                if box == b"tkhd":
                    track_dimensions = _dimensions(stream, media_start, media_end)
                if box != b"mdia":
                    continue
                for field, field_start, field_end in _boxes(stream, media_start, media_end):
                    if field == b"hdlr" and field_end - field_start >= 12:
                        stream.seek(field_start + 8)
                        track_handler = stream.read(4)
                    elif field == b"mdhd":
                        duration = _duration(stream, field_start, field_end)
            if track_handler == b"vide" and track_duration is None:
                track_duration = duration
                dimensions = track_dimensions
    if track_duration is not None:
        return VideoMetadata(track_duration, "video_track", *dimensions)
    return VideoMetadata(movie_duration, "container" if movie_duration is not None else None, *dimensions)
