# Service tests

From `ai/`, run `PYTHONPATH=src python -m unittest discover -s tests -v` without installing the package, or install with `python -m pip install -e .` first.

| File | Purpose |
| --- | --- |
| `test_resources.py` | Exercises the FastAPI lifespan and shared resource endpoint with simulated Ollama and GPU telemetry and real system RAM. |
| `test_intake.py` | Tests multipart run intake, local storage, and rejected requests. |
| `README.md` | Describes the test and how to run it. |

| Function | What it does |
| --- | --- |
| `ResourceTests.test_startup_refresh_and_recovery()` | Checks the startup snapshot, separate worker and memory counts, model residency, stale data, recovery, and monitor shutdown. |
| `ollama_response()` | Simulates installed models, duplicate loaded entries, an outage, and an empty loaded list after recovery. |
| `mock_client()` | Supplies the simulated Ollama transport to the service. |
| `gpu_memory()` | Simulates a GPU with free VRAM and an intermittent telemetry failure. |
| `ResourceTests.wait_for_status()` | Reads cached snapshots until the monitor publishes the expected status or the test times out. |
| `make_pdf()` | Builds a minimal one-page PDF for the multipart tests. |
| `unused_monitor()` | Provides a lifespan stub so the intake tests can run independently of resource telemetry. |
| `IntakeTests.setUp()` | Starts the test app with a temporary run directory and small upload limits. |
| `IntakeTests.test_two_pdfs_are_separate_reopenable_items()` | Submits a question and two PDFs and reopens each original through its own item ID. |
| `IntakeTests.test_question_only()` | Checks that a question with no uploads produces one text item. |
| `IntakeTests.test_invalid_second_upload_rolls_back_first()` | Checks that rejection of the second file leaves no run or staged data behind. |
| `IntakeTests.test_upload_limits()` | Checks the configured byte and file count limits. |
| `IntakeTests.test_empty_inputs()` | Checks that blank questions and empty files are rejected. |
