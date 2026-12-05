# Resources

| File | Purpose |
| --- | --- |
| `__init__.py` | Marks the resource package. |
| `models.py` | Defines readings, worker slots, model residency, and the planner snapshot. |
| `monitor.py` | Owns the service-wide snapshot and refresh task. |
| `README.md` | Describes the resource lifecycle and snapshot fields. |

| Function | What it does |
| --- | --- |
| `start_resource_monitor()` | Opens the Ollama client, collects the first snapshot, starts the periodic task, and waits for an active refresh at shutdown. |
| `ResourceMonitor.__init__()` | Sets up shared worker capacity with zero occupied slots. |
| `ResourceMonitor.refresh_resource_snapshot()` | Samples the machine and Ollama in parallel and publishes one complete snapshot. |
| `ResourceMonitor.refresh_until_stopped()` | Waits between refreshes and exits when shutdown is signaled. |
| `ResourceMonitor.get_planning_state()` | Returns the app policy and cached snapshot without polling hardware or Ollama. |
| `WorkerSlots.free` | Calculates configured slots minus occupied slots. |
| `failed_reading()` | Marks a previous reading stale or reports that no value is available. |

Each sampled field has a status and observation timestamp. Stale readings carry their original observation time. Unavailable readings carry a null value. A fresh empty loaded-model list means Ollama reports no resident models.

Installed models carry disk sizes. Loaded models carry runtime-reported VRAM usage, with no per-device breakdown or per-model system RAM reading. Worker slot counts are separate from free GPU memory. Module 7 owns worker reservations and release.
