# AROE

AROE is an API-first service for orchestrating AI workloads. Module 1 loads one app's policy and tracks the deployment's shared resources.

## Run Module 1 locally

Run these commands from the repository root with Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python -m uvicorn aroe.api.main:app --workers 1
```

Open [the resource snapshot](http://127.0.0.1:8000/resources) after startup. Use one backend process so all requests share the same monitor and worker pool. Keep the diagnostic endpoint on a trusted local interface. It exposes machine capacity and model names.

Edit [aroe.toml](aroe.toml) or set `AROE_CONFIG` to the path of another TOML file before startup. The sample targets local Ollama and NVML GPU index 0. Set `gpus = []` under `[deployment]` and remove the `[[deployment.gpus]]` block for a CPU-only deployment. A positive `cpu_slots` value enables the CPU worker pool.

Choose app model names that match your Ollama installation and put tool identifiers in `allowed_tools`. App memory ceilings are in bytes. The app run limits apply across all users and per user, respectively. Startup reads the policy and polls Ollama without allocating model memory.

## Repository layout

| Path | Purpose |
| --- | --- |
| [src/aroe/api](src/aroe/api/README.md) | FastAPI startup and HTTP endpoints. |
| [src/aroe/config](src/aroe/config/README.md) | Deployment and app settings. |
| [src/aroe/resources](src/aroe/resources/README.md) | Shared snapshots, worker capacity, and monitoring. |
| [src/aroe/integrations](src/aroe/integrations/README.md) | Ollama and machine telemetry adapters. |
| [tests](tests/README.md) | Startup, refresh, and recovery checks. |
| [docs](docs/EXECUTION_PLAN.md) | Architecture, stack, and implementation plan. |

After installation, run `python -m unittest discover -s tests -v` with the same Python environment.
