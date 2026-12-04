# Module 1 tests

Run `python -m unittest discover -s tests -v` from the repository root.

| File | Purpose |
| --- | --- |
| `test_resources.py` | Exercises the FastAPI lifespan and shared resource endpoint with simulated Ollama and GPU telemetry and real system RAM. |
| `README.md` | Describes the test and how to run it. |

| Function | What it does |
| --- | --- |
| `ResourceTests.test_startup_refresh_and_recovery()` | Checks the startup snapshot, separate worker and memory counts, model residency, stale data, recovery, and monitor shutdown. |
| `ollama_response()` | Simulates installed models, duplicate loaded entries, an outage, and an empty loaded list after recovery. |
| `mock_client()` | Supplies the simulated Ollama transport to the service. |
| `gpu_memory()` | Simulates a GPU with free VRAM and an intermittent telemetry failure. |
| `ResourceTests.wait_for_status()` | Reads cached snapshots until the monitor publishes the expected status or the test times out. |
