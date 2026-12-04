import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID

from fastapi.testclient import TestClient

from aroe.api.main import app
from aroe.config.settings import IntakeSettings, load_settings


def make_pdf(page_width: int) -> bytes:
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_width} 792] /Resources << >> >>".encode(),
    )
    document = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(document))
        document.extend(f"{number} 0 obj\n".encode() + content + b"\nendobj\n")
    xref_offset = len(document)
    document.extend(b"xref\n0 4\n0000000000 65535 f \n")
    for offset in offsets:
        document.extend(f"{offset:010d} 00000 n \n".encode())
    document.extend(f"trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode())
    return bytes(document)


@asynccontextmanager
async def unused_monitor(_settings):
    yield None


class IntakeTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        self.root = Path(temporary) / "runs"
        settings = load_settings().model_copy(update={
            "intake": IntakeSettings(run_directory=self.root, max_files=2, max_file_bytes=512),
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

    def test_invalid_second_upload_rolls_back_first(self):
        response = self.client.post("/runs", data={"question": "Compare these."}, files=[
            ("files", ("policy.pdf", self.policy, "application/pdf")),
            ("files", ("invalid.pdf", b"not a PDF", "application/pdf")),
        ])
        self.assertEqual(response.status_code, 415, response.text)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_upload_limits(self):
        oversized = self.client.post("/runs", data={"question": "Summarize."}, files={
            "files": ("large.pdf", self.policy + b" " * 512, "application/pdf"),
        })
        self.assertEqual(oversized.status_code, 413, oversized.text)
        too_many = self.client.post("/runs", data={"question": "Compare."}, files=[
            ("files", ("policy.pdf", self.policy, "application/pdf")),
        ] * 3)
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
