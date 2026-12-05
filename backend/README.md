# Developer API

Run this single-worker service on loopback for the local demo. It extends the AI engine's FastAPI application, reuses its multipart intake, run IDs, manifest and originals, and serves the built frontend on the same origin. Install the engine from the repository root with `python -m pip install -e ./ai`. Build the frontend first.

```powershell
$env:AROE_CONFIG = (Resolve-Path ai/aroe.toml).Path
$env:AROE_ENGINE_TOKEN = [guid]::NewGuid().ToString("N")
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open / for the console or /docs for interactive API documentation. Run the integration tests with `python -m unittest discover -s backend -v`. This is a single-user demo. Public hosting needs run ownership and access control.

| Method | Path | Behavior |
| --- | --- | --- |
| POST | /runs | Engine intake. Multipart question and repeated files fields. Returns 201, run_id and items. |
| GET | /resources | Engine's current resource snapshot. |
| GET | /runs/{id} | Durable snapshot with question, items, status, answer, evidence and trace. |
| GET | /runs/{id}/events | SSE message events. Resume with Last-Event-ID or ?after=N. |
| GET | /runs/{id}/trace | Terminal trace or null while awaiting a result. |
| GET | /runs/{id}/items/{item_id} | Validated original attachment with detected media type. |
| POST | /internal/runs/{id}/events | Publish engine events using Authorization: Bearer <AROE_ENGINE_TOKEN>. |
| PUT | /internal/runs/{id}/result | Publish the terminal v1 result. Same bearer credential. |

### AI agent integration

The existing engine handles POST /runs directly. Start or enqueue execution after the engine commits the accepted manifest. Inputs are available by run/item ID. The console waits for the engine to publish. Assign strictly increasing seq values per run. Repeating the same event or terminal result is idempotent. Conflicting writes receive 409. Events and results persist in SQLite in the configured run storage directory.

Example graph event for the PDF and audio branches:

```json
{"seq":1,"type":"graph.updated","node_id":null,"data":{"revision":1,"nodes":[{"id":"pdf","label":"Retrieve policy","kind":"Document"},{"id":"audio","label":"Transcribe amendment","kind":"Speech"},{"id":"answer","label":"Compose answer","kind":"Inference"}],"edges":[{"source":"pdf","target":"answer"},{"source":"audio","target":"answer"}]}}
```

Use module.output with data.module (1–7) and data.output for module results. Publish node.route_selected with device and reason. For the timeline send node.started and node.completed or node.failed with data.elapsed_ms measured from run start. Use node.queued and node.retrying for waiting or repeated work. A graph revision replaces the previous graph and retains stable node IDs. Every event is inspectable in the Events tab.

Finish with a PUT using the agreed v1 envelope:

```json
{"run_id":"<accepted UUID>","status":"completed","answer":{"text":"<supported answer>","evidence_ids":["e1"]},"evidence":[{"id":"e1","item_id":"<accepted PDF item UUID>","source":{"type":"pdf","page":1},"excerpt":"<source text>"}],"trace":{"graph":{"nodes":[],"edges":[]},"resource_decisions":[],"confidence_checks":[],"retries":[],"escalations":[],"baseline_results":null}}
```

Audio evidence uses source.type = audio plus start_ms and end_ms. The terminal write stores the result and emits run.finished atomically. Supported terminal states are completed, partial and failed. Only send baseline_results when the engine measured the fixed pipeline.

