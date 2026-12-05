# Technology stack and setup requirements

| Area | Selected technology | Responsibility |
| --- | --- | --- |
| API | Python 3.11, FastAPI, Pydantic, Uvicorn, python-multipart | Application configuration, mixed-input requests, run results and traces |
| Orchestration | Python typed task graph and asyncio | Track prerequisites and graph revisions. Dispatch ready work through a single scheduler that owns reservations across concurrent requests. |
| Inference | Ollama over HTTP with httpx | Run configured models, record actual placement, load times and token usage. |
| Retrieval | pypdf and SQLite FTS5 | Extract text PDFs with page references and retrieve evidence for document questions. |
| Telemetry | psutil and NVIDIA NVML via nvidia-ml-py | Track CPU, RAM and GPU capacity alongside scheduler reservations. |
| Persistence and streaming | SQLite, structured events, Server-Sent Events | Store application settings, run state and graph revisions. Stream or replay the decisions. |
| Dashboard | React, TypeScript, Vite, React Flow | Display concurrent runs, graph changes, resource assignments and reasons. |
| Testing and measurement | pytest, httpx, time.perf_counter() | Test the API and resource contention. Measure per-run latency and compare against a fixed pipeline. |

## Seven-module delivery scope

| Modules | Technology and integration status |
| --- | --- |
| 1–2 | Existing FastAPI, TOML settings, psutil, NVML and Ollama telemetry. Extend intake and capability reporting for audio. |
| 3 | Existing Python rules and optional Ollama classifier. Compare fine-tuned MiniLM, local Qwen and Gemini. Integrate Gemini behind the classifier interface after reconciling the other contributor’s branch. |
| 4 | Planned pypdf page extraction and model-aware token counting. Record the estimator used when exact tokenization is unavailable. Use timestamped text from a speech-to-text adapter for audio. |
| 5–6 | Python feasibility checks and typed graph nodes. Read deployment policy and telemetry, and compare candidate timings. Use SQLite FTS5 for page retrieval. |
| 7 | asyncio scheduler and Ollama HTTP inference. Select and benchmark a timestamp-capable speech-to-text backend on the demo machine. Persist trace events in SQLite and stream graph updates to React Flow. |

## Setup checks

1. Start the local API with one backend process. Verify a multipart request reaches the handler. Keep application-level model, tool and resource settings separate from per-run inputs and limits.
2. Create an FTS5 table, index a page-tagged passage and retrieve it. Check a real text PDF and a malformed upload.
3. Read RAM and GPU telemetry on the target RTX 2050 (4 GB VRAM). Record available capacity before and during inference.
4. Execute real GPU and CPU inference calls. Record model, quantization, placement, peak memory, load time and latency. Select exact model variants, fallback deadlines and concurrency limits from these measurements.
5. Add dashboard integration after trace events are available. Before external live inference, implement authentication, run ownership and quotas.

Setup checks are pending. Record verified versions and hardware measurements here as they become available.

[Architecture](HIGH_LEVEL_ARCHITECTURE.md) · [Execution plan](EXECUTION_PLAN.md)
