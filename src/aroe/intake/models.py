from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt


class TextItem(BaseModel, frozen=True):
    item_id: UUID
    category: Literal["text"] = "text"
    format: Literal["text/plain"] = "text/plain"
    character_count: NonNegativeInt
    size_bytes: NonNegativeInt


class AttachmentItem(BaseModel, frozen=True):
    item_id: UUID
    filename: str
    size_bytes: NonNegativeInt


class PDFItem(AttachmentItem):
    category: Literal["document"] = "document"
    format: Literal["application/pdf"] = "application/pdf"


class AudioItem(AttachmentItem):
    category: Literal["audio"] = "audio"
    format: Literal["audio/wav"] = "audio/wav"
    sample_rate: PositiveInt
    channels: PositiveInt
    duration_seconds: float


class ImageItem(AttachmentItem):
    category: Literal["image"] = "image"
    format: Literal["image/png", "image/jpeg"]
    width: PositiveInt
    height: PositiveInt


class VideoItem(AttachmentItem):
    category: Literal["video"] = "video"
    format: Literal["video/mp4"] = "video/mp4"
    has_audio: bool


class CSVItem(AttachmentItem):
    category: Literal["structured_data"] = "structured_data"
    format: Literal["text/csv"] = "text/csv"
    record_count: PositiveInt
    column_count: PositiveInt


Attachment = PDFItem | AudioItem | ImageItem | VideoItem | CSVItem
InputItem = Annotated[TextItem | Attachment, Field(discriminator="category")]


class AcceptedRun(BaseModel, frozen=True):
    run_id: UUID
    items: tuple[InputItem, ...]


class RunManifest(BaseModel, frozen=True):
    run: AcceptedRun
    question: str
