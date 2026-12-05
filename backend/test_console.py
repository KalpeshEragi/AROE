"""Run against the integration app and the installed AROE engine package."""
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from aroe.config.settings import IntakeSettings
from aroe.intake.storage import RunStore
from backend.app import app
from pathlib import Path


class ConsoleContractTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        store = RunStore(IntakeSettings(run_directory=root))
        self.enterContext(patch.object(app.state, "run_store", store, create=True))
        self.enterContext(patch.dict(os.environ, {"AROE_ENGINE_TOKEN":"integration-test"}))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.headers = {"Authorization":"Bearer integration-test"}
        fixtures = Path(__file__).resolve().parents[1] / "frontend/public/examples"
        reply = self.client.post("/runs", data={"question":"Does the amendment change the deadline?"},
            files=[("files",(name,(fixtures/name).read_bytes())) for name in ("policy.pdf","amendment.wav")])
        self.assertEqual(reply.status_code,201,reply.text)
        self.run = reply.json()
        self.path = "/runs/" + self.run["run_id"]

    def test_events_result_and_resume(self):
        endpoint = "/internal" + self.path
        event = {"seq":7,"type":"node.route_selected","node_id":"speech","data":{"device":"cpu"}}
        self.assertEqual(self.client.post(endpoint+"/events",json=event).status_code,403)
        for _ in range(2):
            self.assertEqual(self.client.post(endpoint+"/events",headers=self.headers,json=event).status_code,200)
        conflict = {**event,"data":{"device":"gpu"}}
        self.assertEqual(self.client.post(endpoint+"/events",headers=self.headers,json=conflict).status_code,409)
        self.assertEqual(self.client.get(self.path).json()["status"],"running")
        trace = dict(graph=[],resource_decisions=[],confidence_checks=[],retries=[],escalations=[],baseline_results=None)
        result = dict(run_id=self.run["run_id"],status="partial",answer={"text":"More evidence needed.","evidence_ids":[]},
                      evidence=[],trace=trace)
        for _ in range(2):
            self.assertEqual(self.client.put(endpoint+"/result",headers=self.headers,json=result).status_code,200)
        self.assertEqual(self.client.get(self.path).json()["status"],"partial")
        self.assertEqual(self.client.get(self.path+"/trace").json()["trace"],trace)
        stream = self.client.get(self.path+"/events",headers={"Last-Event-ID":"7"}).text
        self.assertIn("run.finished",stream)
        self.assertNotIn("node.route_selected",stream)
        self.assertEqual(self.client.post(endpoint+"/events",headers=self.headers,json={**event,"seq":9}).status_code,409)

    def test_intake_and_originals(self):
        self.assertEqual(self.client.get(self.path).json()["status"],"accepted")
        for item in self.run["items"][1:]:
            reply = self.client.get(self.path+"/items/"+item["item_id"])
            self.assertEqual(reply.status_code,200)
            self.assertEqual(len(reply.content),item["size_bytes"])
            self.assertEqual(reply.headers["content-type"],item["format"])

