import csv
import io
import re
import struct
import wave
from typing import BinaryIO
from uuid import UUID, uuid4

from PIL import Image

from .models import Attachment, AudioItem, CSVItem, ImageItem, PDFItem, TextItem, VideoItem
from .mp4 import inspect_mp4

PDF_HEADER = re.compile(rb"%PDF-[12]\.[0-9](?:\r|\n)")


class InvalidInput(ValueError):
    """The request contains missing or empty input."""


class UnsupportedFormat(ValueError):
    """The upload has an unsupported or malformed format."""


class InputLimitExceeded(ValueError):
    """The request exceeds an intake limit."""


def describe_question(question: str) -> TextItem:
    if not question.strip():
        raise InvalidInput("Question must contain text.")
    return TextItem(item_id=uuid4(), character_count=len(question), size_bytes=len(question.encode("utf-8")))


def describe_attachment(stream: BinaryIO, item_id: UUID, filename: str, size: int) -> Attachment:
    if size == 0:
        raise InvalidInput("Uploaded files must contain data.")
    fields = {"item_id": item_id, "filename": filename, "size_bytes": size}
    header = stream.read(16)
    stream.seek(0)
    if PDF_HEADER.fullmatch(header[:9]):
        return PDFItem(**fields)
    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        try:
            with wave.open(stream, "rb") as audio:
                frames = audio.getnframes()
                if frames:
                    audio.setpos(frames - 1)
                    if len(audio.readframes(1)) != audio.getnchannels() * audio.getsampwidth():
                        raise wave.Error("Truncated WAV data.")
                return AudioItem(
                    **fields, sample_rate=audio.getframerate(), channels=audio.getnchannels(),
                    duration_seconds=frames / audio.getframerate(),
                )
        except (wave.Error, EOFError, OSError, struct.error, ValueError, ZeroDivisionError) as exc:
            raise UnsupportedFormat("Invalid WAV audio.") from exc
    if header.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
        try:
            with Image.open(stream, formats=("PNG", "JPEG")) as image:
                width, height = image.size
                media_type = "image/png" if image.format == "PNG" else "image/jpeg"
                image.verify()
        except (OSError, SyntaxError, ValueError, struct.error, Image.DecompressionBombError) as exc:
            raise UnsupportedFormat("Invalid PNG or JPEG image.") from exc
        return ImageItem(**fields, format=media_type, width=width, height=height)
    if header[4:8] == b"ftyp":
        try:
            return VideoItem(**fields, has_audio=inspect_mp4(stream, size))
        except ValueError as exc:
            raise UnsupportedFormat("Invalid or unsupported MP4 video.") from exc
    if filename.lower().endswith(".csv"):
        records, columns = _csv_shape(stream)
        return CSVItem(**fields, record_count=records, column_count=columns)
    raise UnsupportedFormat("Supported attachments are PDF, WAV, PNG, JPEG, MP4 video, and CSV.")


def _csv_shape(stream: BinaryIO) -> tuple[int, int]:
    records = columns = 0
    wrapper = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    try:
        for row in csv.reader(wrapper, strict=True):
            if not row:
                continue
            if not columns:
                columns = len(row)
            if len(row) != columns or any("\x00" in field for field in row):
                raise UnsupportedFormat("CSV records must have consistent columns and contain no NULs.")
            records += 1
    except (UnicodeError, csv.Error) as exc:
        raise UnsupportedFormat("Invalid UTF-8 CSV.") from exc
    finally:
        wrapper.detach()
    if not records:
        raise UnsupportedFormat("CSV must contain at least one record.")
    return records, columns
