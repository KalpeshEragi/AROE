import re
from typing import BinaryIO
from uuid import uuid4

from .models import TextItem

PDF_HEADER = re.compile(rb"%PDF-[12]\.[0-9](?:\r|\n)")


class InvalidInput(ValueError):
    """The request contains missing or empty input."""


class UnsupportedFormat(ValueError):
    """The upload lacks a supported format signature."""


class InputLimitExceeded(ValueError):
    """The request exceeds an intake limit."""


def describe_question(question: str) -> TextItem:
    if not question.strip():
        raise InvalidInput("Question must contain text.")
    return TextItem(item_id=uuid4(), character_count=len(question), size_bytes=len(question.encode("utf-8")))


def require_pdf(stream: BinaryIO) -> None:
    stream.seek(0)
    header = stream.read(9)
    stream.seek(0)
    if not header:
        raise InvalidInput("Uploaded files must contain data.")
    if not PDF_HEADER.fullmatch(header):
        raise UnsupportedFormat("Uploaded files must have a PDF header.")
