# AROE

AROE is an API-first service for routing AI workloads across models and tools. The current API accepts text and mixed attachments and tracks the resources shared by local workers. The [execution plan](docs/EXECUTION_PLAN.md) describes how profiling, planning, and scheduling fit together.

## Run the API locally

Run these commands from the `ai/` directory with Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python -m uvicorn aroe.api.main:app --workers 1
```

Open [the resource snapshot](http://127.0.0.1:8000/resources) after startup. Use one backend process so all requests share the same monitor and worker pool. Keep the diagnostic endpoint on a trusted local interface. It exposes machine capacity and model names.

Edit [aroe.toml](aroe.toml) or set `AROE_CONFIG` to the path of another TOML file before startup. The sample targets local Ollama and NVML GPU index 0. Set `gpus = []` under `[deployment]` and remove the `[[deployment.gpus]]` block for a CPU-only deployment. A positive `cpu_slots` value enables the CPU worker pool.

Choose app model names that match your Ollama installation and put tool identifiers in `allowed_tools`. App memory ceilings are in bytes. The app run limits apply across all users and per user, respectively. Startup reads the policy and polls Ollama without allocating model memory.

## Submit a run

```powershell
curl.exe -X POST http://127.0.0.1:8000/runs -F "question=Does the amendment extend the deadline?" -F "files=@policy.pdf" -F "files=@amendment.pdf"
```

The response has one run ID and a separate input item for the question and each attachment. You can mix PDF, PCM WAV, PNG, JPEG, MP4 video, and UTF-8 CSV attachments, or omit `files` for a text-only submission. The `[intake]` configuration defaults to eight files per request and 20 MiB per file. Accepted originals stay on disk under `.aroe/runs` by default. See the [intake guide](src/aroe/intake/README.md) for the validation and metadata available for each format.

Set `[profiling].classifier_model` in `aroe.toml` to configure the intent model used by the internal question profiler. Deployments can reuse an execution model or select a dedicated classifier. See the [profiling guide](src/aroe/profiling/README.md#use-an-intent-model).

## Repository layout

| Path | Purpose |
| --- | --- |
| [src/aroe/api](src/aroe/api/README.md) | FastAPI startup and HTTP endpoints. |
| [src/aroe/config](src/aroe/config/README.md) | Deployment and app settings. |
| [src/aroe/intake](src/aroe/intake/README.md) | Input validation, metadata, and run storage. |
| [src/aroe/profiling](src/aroe/profiling/README.md) | Rules-based question profiling and manual examples. |
| [src/aroe/resources](src/aroe/resources/README.md) | Shared snapshots, worker capacity, and monitoring. |
| [src/aroe/integrations](src/aroe/integrations/README.md) | Ollama and machine telemetry adapters. |
| [tests](tests/README.md) | Startup, refresh, and recovery checks. |
| [docs](docs/EXECUTION_PLAN.md) | Architecture, stack, and implementation plan. |

After installation, run `python -m unittest discover -s tests -v` from `ai/` with the same Python environment. Without installation, set `PYTHONPATH=src` for the test command.
