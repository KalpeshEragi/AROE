import io
import json
import unittest
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from PIL import Image

from aroe.api.main import app
from aroe.config.settings import IntakeSettings, load_settings

VIDEO = Path(__file__).with_name("fixtures") / "silent-video.mp4"


def make_wav() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x00" * 80)
    return output.getvalue()


def make_image(format: str) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (8, 6), "blue").save(output, format=format)
    return output.getvalue()


def make_pdf(page_width: int, text: str = "") -> bytes:
    resources = b"/Resources << >>"
    extra_objects = ()
    if text:
        resources = b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R"
        stream = f"BT /F1 12 Tf 20 750 Td ({text}) Tj ET".encode("ascii")
        extra_objects = (
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
        )
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_width} 792] ".encode() + resources + b" >>",
    ) + extra_objects
    document = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(document))
        document.extend(f"{number} 0 obj\n".encode() + content + b"\nendobj\n")
    xref_offset = len(document)
    size = len(objects) + 1
    document.extend(f"xref\n0 {size}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        document.extend(f"{offset:010d} 00000 n \n".encode())
    document.extend(f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode())
    return bytes(document)


@asynccontextmanager
async def unused_monitor(_settings):
    yield None


class IntakeTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        self.root = Path(temporary) / "runs"
        settings = load_settings().model_copy(update={
            "intake": IntakeSettings(run_directory=self.root, max_files=5, max_file_bytes=2048),
        })
        self.enterContext(patch("aroe.api.main.load_settings", return_value=settings))
        self.enterContext(patch("aroe.api.main.start_resource_monitor", unused_monitor))
        self.client = self.enterContext(TestClient(app))
        self.policy = make_pdf(612)
        self.amendment = make_pdf(600)

    def test_two_pdfs_are_separate_reopenable_items(self):
        question = "Does the amendment extend the deadline? 期限"
        response = self.client.post("/runs", data={"question": question}, files=[
            ("files", ("policy.pdf", self.policy, "application/pdf")),
            ("files", ("amendment.pdf", self.amendment, "application/octet-stream")),
        ])
        self.assertEqual(response.status_code, 201, response.text)
        result = response.json()
        question_item, policy_item, amendment_item = result["items"]
        self.assertEqual(question_item["size_bytes"], len(question.encode("utf-8")))
        self.assertEqual(question_item["character_count"], len(question))
        self.assertEqual([policy_item["filename"], amendment_item["filename"]], ["policy.pdf", "amendment.pdf"])
        self.assertEqual([policy_item["size_bytes"], amendment_item["size_bytes"]],
                         [len(self.policy), len(self.amendment)])
        self.assertEqual([policy_item["format"], amendment_item["format"]], ["application/pdf"] * 2)
        self.assertEqual(len({item["item_id"] for item in result["items"]}), 3)
        store = app.state.run_store
        run_id = UUID(result["run_id"])
        self.assertEqual(store.load_manifest(run_id).question, question)
        for item, original in [(policy_item, self.policy), (amendment_item, self.amendment)]:
            with store.open_pdf(run_id, UUID(item["item_id"])) as stream:
                self.assertEqual(stream.read(), original)

    def test_question_only(self):
        response = self.client.post("/runs", files={"question": (None, "When is the deadline?")})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual([item["category"] for item in response.json()["items"]], ["text"])

    def test_mixed_attachments_are_classified_and_reopened(self):
        fixtures = [
            ("recording.wav", make_wav(), {"category": "audio", "format": "audio/wav",
                                          "sample_rate": 8000, "channels": 1, "duration_seconds": 0.01}),
            ("poster.png", make_image("PNG"), {"category": "image", "format": "image/png",
                                              "width": 8, "height": 6}),
            ("clip.mp4", VIDEO.read_bytes(), {"category": "video", "format": "video/mp4", "has_audio": False}),
            ("scores.csv", b'city,score\r\n"Mumbai, India",4\r\n',
             {"category": "structured_data", "format": "text/csv", "record_count": 2, "column_count": 2}),
            ("policy.pdf", self.policy, {"category": "document", "format": "application/pdf"}),
        ]
        response = self.client.post("/runs", data={"question": "Compare these inputs."}, files=[
            ("files", (filename, content, "application/octet-stream"))
            for filename, content, _ in fixtures
        ])
        self.assertEqual(response.status_code, 201, response.text)
        result = response.json()
        store = app.state.run_store
        run_id = UUID(result["run_id"])
        self.assertEqual(store.load_manifest(run_id).run.model_dump(mode="json"), result)
        for item, (filename, content, metadata) in zip(result["items"][1:], fixtures, strict=True):
            self.assertEqual(item["filename"], filename)
            self.assertEqual(item["size_bytes"], len(content))
            for key, value in metadata.items():
                self.assertEqual(item[key], value)
            with store.open_attachment(run_id, UUID(item["item_id"])) as original:
                self.assertEqual(original.read(), content)
        with self.assertRaises(FileNotFoundError):
            store.open_attachment(run_id, UUID(result["items"][0]["item_id"]))

    def test_jpeg_uses_detected_format(self):
        response = self.client.post("/runs", data={"question": "Inspect the picture."}, files={
            "files": ("misnamed.png", make_image("JPEG"), "image/png"),
        })
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["items"][1]["format"], "image/jpeg")

    def test_existing_pdf_manifest_and_storage_are_compatible(self):
        run_id, question_id, pdf_id = uuid4(), uuid4(), uuid4()
        directory = self.root / str(run_id)
        directory.mkdir(parents=True)
        (directory / f"{pdf_id}.pdf").write_bytes(self.policy)
        (directory / "manifest.json").write_text(json.dumps({
            "run": {"run_id": str(run_id), "items": [
                {"item_id": str(question_id), "category": "text", "format": "text/plain",
                 "character_count": 4, "size_bytes": 4},
                {"item_id": str(pdf_id), "category": "document", "format": "application/pdf",
                 "filename": "policy.pdf", "size_bytes": len(self.policy)},
            ]},
            "question": "Read",
        }), encoding="utf-8")
        store = app.state.run_store
        self.assertEqual(store.load_manifest(run_id).question, "Read")
        for open_file in (store.open_pdf, store.open_attachment):
            with open_file(run_id, pdf_id) as original:
                self.assertEqual(original.read(), self.policy)

    def test_rejects_malformed_media_and_csv(self):
        fixtures = [
            ("broken.wav", make_wav()[:-10]),
            ("broken.png", make_image("PNG")[:35]),
            ("broken.mp4", VIDEO.read_bytes()[:-5]),
            ("no-video-track.mp4", VIDEO.read_bytes().replace(b"vide", b"soun", 1)),
            ("broken.csv", b'a,b\n"unterminated,x\n'),
            ("uneven.csv", b"a,b\nx\n"),
            ("binary.csv", b"a,b\nx,\x00\n"),
        ]
        for filename, content in fixtures:
            with self.subTest(filename=filename):
                response = self.client.post("/runs", data={"question": "Analyze this."}, files={
                    "files": (filename, content, "application/octet-stream"),
                })
                self.assertEqual(response.status_code, 415, response.text)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_invalid_second_upload_rolls_back_first(self):
        response = self.client.post("/runs", data={"question": "Compare these."}, files=[
            ("files", ("policy.pdf", self.policy, "application/pdf")),
            ("files", ("invalid.pdf", b"not a PDF", "application/pdf")),
        ])
        self.assertEqual(response.status_code, 415, response.text)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_upload_limits(self):
        oversized = self.client.post("/runs", data={"question": "Summarize."}, files={
            "files": ("large.pdf", self.policy + b" " * 2048, "application/pdf"),
        })
        self.assertEqual(oversized.status_code, 413, oversized.text)
        too_many = self.client.post("/runs", data={"question": "Compare."}, files=[
            ("files", ("policy.pdf", self.policy, "application/pdf")),
        ] * 6)
        self.assertEqual(too_many.status_code, 413, too_many.text)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_empty_inputs(self):
        blank = self.client.post("/runs", files={"question": (None, "  ")})
        self.assertEqual(blank.status_code, 422, blank.text)
        empty = self.client.post("/runs", data={"question": "Summarize."}, files={
            "files": ("empty.pdf", b"", "application/pdf"),
        })
        self.assertEqual(empty.status_code, 422, empty.text)
        self.assertEqual(list(self.root.iterdir()), [])
