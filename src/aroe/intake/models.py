from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, NonNegativeInt


class TextItem(BaseModel, frozen=True):
    item_id: UUID
    category: Literal["text"] = "text"
    format: Literal["text/plain"] = "text/plain"
    character_count: NonNegativeInt
    size_bytes: NonNegativeInt


class PDFItem(BaseModel, frozen=True):
    item_id: UUID
    category: Literal["document"] = "document"
    format: Literal["application/pdf"] = "application/pdf"
    filename: str
    size_bytes: NonNegativeInt


InputItem = Annotated[TextItem | PDFItem, Field(discriminator="category")]


class AcceptedRun(BaseModel, frozen=True):
    run_id: UUID
    items: tuple[InputItem, ...]


class RunManifest(BaseModel, frozen=True):
    run: AcceptedRun
    question: str
