from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO
from uuid import UUID, uuid4

from aroe.config.settings import IntakeSettings

from .models import AcceptedRun, Attachment, AttachmentItem, InputItem, RunManifest
from .validation import InputLimitExceeded, describe_attachment, describe_question

COPY_CHUNK_BYTES = 1024 * 1024
ATTACHMENT_SUFFIXES = {
    "application/pdf": ".pdf",
    "audio/wav": ".wav",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "video/mp4": ".mp4",
    "text/csv": ".csv",
}


class RunStore:
    def __init__(self, settings: IntakeSettings):
        self.root = settings.run_directory.resolve()
        self.max_files = settings.max_files
        self.max_file_bytes = settings.max_file_bytes

    def accept(self, question: str, uploads: Sequence[tuple[str, BinaryIO]]) -> AcceptedRun:
        question_item = describe_question(question)
        if len(uploads) > self.max_files:
            raise InputLimitExceeded(f"Submit at most {self.max_files} files.")

        run_id = uuid4()
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".staging-", dir=self.root) as temporary:
            staged = Path(temporary)
            items: list[InputItem] = [question_item]
            for filename, stream in uploads:
                items.append(self._save_attachment(staged, filename, stream))
            run = AcceptedRun(run_id=run_id, items=tuple(items))
            manifest = RunManifest(run=run, question=question)
            (staged / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
            staged.rename(self.root / str(run_id))
        return run

    def _save_attachment(self, directory: Path, filename: str, stream: BinaryIO) -> Attachment:
        item_id = uuid4()
        size = 0
        pending = directory / f"{item_id}.upload"
        stream.seek(0)
        with pending.open("x+b") as target:
            while chunk := stream.read(COPY_CHUNK_BYTES):
                size += len(chunk)
                if size > self.max_file_bytes:
                    raise InputLimitExceeded(f"Each file must be at most {self.max_file_bytes} bytes.")
                target.write(chunk)
            target.seek(0)
            item = describe_attachment(target, item_id, filename, size)
        pending.rename(directory / f"{item_id}{ATTACHMENT_SUFFIXES[item.format]}")
        return item

    def load_manifest(self, run_id: UUID) -> RunManifest:
        path = self.root / str(run_id) / "manifest.json"
        return RunManifest.model_validate_json(path.read_bytes())

    def open_pdf(self, run_id: UUID, item_id: UUID) -> BinaryIO:
        return (self.root / str(run_id) / f"{item_id}.pdf").open("rb")

    def open_attachment(self, run_id: UUID, item_id: UUID) -> BinaryIO:
        return self.attachment_path(run_id, item_id).open("rb")

    def attachment_path(self, run_id: UUID, item_id: UUID) -> Path:
        for item in self.load_manifest(run_id).run.items:
            if isinstance(item, AttachmentItem) and item.item_id == item_id:
                suffix = ATTACHMENT_SUFFIXES[item.format]
                return self.root / str(run_id) / f"{item_id}{suffix}"
        raise FileNotFoundError(f"No attachment {item_id} in run {run_id}.")
