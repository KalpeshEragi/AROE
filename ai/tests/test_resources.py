import os
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from aroe.api.main import app
from aroe.config.settings import load_settings


class ResourceTests(unittest.TestCase):
    def test_startup_refresh_and_recovery(self):
        phase = "available"
        paths = []

        def ollama_response(request):
            paths.append(request.url.path)
            if phase == "offline":
                return httpx.Response(503)
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [
                    {"name": "large:latest", "size": 100_000_000_000},
                    {"name": "small:latest", "size": 2_000_000_000},
                ]})
            models = [{"name": "small:latest", "size_vram": 1_000_000_000}]
            return httpx.Response(200, json={"models": models * 2 if phase == "available" else []})

        original_client = httpx.AsyncClient

        def mock_client(**kwargs):
            return original_client(transport=httpx.MockTransport(ollama_response), **kwargs)

        class GPUUnavailable(Exception):
            pass

        def gpu_memory(_handle):
            if phase == "offline":
                raise GPUUnavailable()
            return SimpleNamespace(free=2_000_000_000, total=4_000_000_000)

        nvml = SimpleNamespace(
            NVMLError=GPUUnavailable,
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByIndex=lambda index: index,
            nvmlDeviceGetMemoryInfo=gpu_memory,
        )
        config_path = Path(__file__).resolve().parents[1] / "aroe.toml"
        with patch.dict(os.environ, {"AROE_CONFIG": str(config_path)}):
            settings = load_settings()
        deployment = settings.deployment.model_copy(update={"refresh_seconds": 0.1})
        settings = settings.model_copy(update={"deployment": deployment})

        with (
            patch("aroe.api.main.load_settings", return_value=settings),
            patch("aroe.resources.monitor.httpx.AsyncClient", side_effect=mock_client),
            patch.dict(sys.modules, {"pynvml": nvml}),
            TestClient(app) as client,
        ):
            first = client.get("/resources").raise_for_status().json()
            self.assertEqual(first["app"]["max_concurrent_runs_per_user"], 1)
            initial = first["resources"]
            self.assertGreater(initial["available_ram_bytes"]["value"], 0)
            self.assertEqual(initial["workers"]["gpus"][0]["slots"], {
                "configured": 1, "occupied": 0, "free": 1,
            })
            self.assertEqual(initial["gpus"][0]["vram"]["value"]["free_bytes"], 2_000_000_000)
            self.assertEqual(initial["installed_models"]["value"][0]["disk_bytes"], 100_000_000_000)
            self.assertEqual(initial["loaded_models"]["value"], [
                {"name": "small:latest", "vram_bytes": 1_000_000_000},
            ])

            phase = "offline"
            stale = self.wait_for_status(client, "stale")
            self.assertEqual(stale["loaded_models"]["value"], initial["loaded_models"]["value"])
            self.assertEqual(stale["loaded_models"]["observed_at"], initial["loaded_models"]["observed_at"])
            self.assertEqual(stale["gpus"][0]["vram"]["status"], "stale")

            phase = "recovered"
            recovered = self.wait_for_status(client, "fresh")
            self.assertEqual(recovered["loaded_models"]["value"], [])
            self.assertEqual(recovered["gpus"][0]["vram"]["status"], "fresh")
            self.assertGreater(recovered["refreshed_at"], initial["refreshed_at"])

        request_count = len(paths)
        time.sleep(0.2)
        self.assertEqual(len(paths), request_count)

    def wait_for_status(self, client, status):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            resources = client.get("/resources").raise_for_status().json()["resources"]
            if resources["loaded_models"]["status"] == status:
                return resources
            time.sleep(0.02)
        self.fail(f"Resource monitor did not publish status {status}")
