# AROE service

This package loads the deployment and app configuration, starts a shared resource monitor, and gives the planner and local API access to its latest snapshot.

## Files and functions

| File | Purpose |
| --- | --- |
| `__init__.py` | Marks this directory as the AROE Python package. |
| `settings.py` | Reads and validates the startup configuration. |
| `resources.py` | Samples the machine and Ollama, tracks worker capacity, and publishes snapshots. |
| `main.py` | Creates the FastAPI service and exposes the resource endpoint. |
| `README.md` | Explains startup, the source files, and the API. |

### Startup and refresh

| Function | What it does |
| --- | --- |
| `lifespan()` | Loads settings, starts the monitor before FastAPI accepts requests, and closes it at shutdown. |
| `load_settings()` | Opens the TOML file and validates the deployment and app sections separately. |
| `DeploymentSettings.validate_devices()` | Checks that GPU indices are unique and at least one worker slot is configured. |
| `AppSettings.validate_limits()` | Checks that the per-user run limit fits within the app run limit. |
| `start_resource_monitor()` | Opens the Ollama client, collects the first snapshot, and starts one periodic refresh task. Shutdown waits for any refresh already underway. |
| `ResourceMonitor.__init__()` | Builds the shared worker counts with zero occupied slots at startup. |
| `ResourceMonitor.refresh_resource_snapshot()` | Samples the machine and Ollama in parallel, then publishes the complete snapshot as one update. |
| `read_machine_capacity()` | Reads available RAM through psutil and VRAM for each eligible GPU through NVML. |
| `read_gpu_memory()` | Reads free and total bytes for one GPU by NVML index. |
| `sample()` | Timestamps a successful synchronous reading and preserves its last known value on failure. |
| `read_model_state()` | Requests Ollama's installed and loaded model lists independently. |
| `read_ollama()` | Fetches and validates one Ollama response within the configured timeout. |
| `parse_installed()` | Reads the disk size for each installed model name. |
| `parse_loaded()` | Reads the VRAM reported for each loaded model name. |
| `failed_reading()` | Marks a previous value stale or reports that no value is available. |
| `ResourceMonitor.refresh_until_stopped()` | Waits the configured interval between refreshes and exits when shutdown is signaled. |
| `WorkerSlots.free` | Calculates configured slots minus occupied slots. Module 7 will own slot reservations and release. |
| `ResourceMonitor.get_planning_state()` | Gives internal callers the app policy and cached snapshot without polling devices or Ollama. |
| `get_resources()` | Returns the same planning state to the local API caller. |

## API

| Method | Path | Purpose | Inputs | Output |
| --- | --- | --- | --- | --- |
| GET | `/resources` | Inspect the app policy and latest shared resource snapshot. | None | HTTP 200 with `app` and `resources`. |
| GET | `/docs`, `/redoc`, `/openapi.json`, `/docs/oauth2-redirect` | Serve FastAPI's generated API documentation and its Swagger redirect page. | No AROE inputs | Documentation HTML, the OpenAPI JSON schema, or the Swagger redirect helper HTML. |

The snapshot has a UTC refresh timestamp. Each telemetry field carries its own observation timestamp and a status of `fresh`, `stale`, or `unavailable`. A stale value carries the original observation time. An unavailable value is null. A successful empty loaded-model list means Ollama reports that no models are loaded.

`installed_models` reports disk bytes. `loaded_models` reports runtime residency and VRAM bytes by model name. Ollama reports model VRAM usage across the runtime without a per-GPU breakdown. System RAM usage by model is unknown. GPU free VRAM and AROE's free worker slots are separate fields.
