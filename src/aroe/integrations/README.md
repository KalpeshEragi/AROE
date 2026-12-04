# Integrations

| File | Purpose |
| --- | --- |
| `__init__.py` | Marks the integration package. |
| `machine.py` | Connects to psutil and NVIDIA NVML for machine telemetry. |
| `ollama.py` | Reads and validates Ollama model lists over HTTP. |
| `ollama_classifier.py` | Sends one question to the configured Ollama model and validates its intent response. |
| `README.md` | Explains the service's external adapters. |

| Function | What it does |
| --- | --- |
| `read_machine_capacity()` | Reads available system RAM and per-device VRAM for eligible GPUs. |
| `_sample()` | Timestamps a successful machine reading or preserves the last known value on failure. |
| `read_gpu_memory()` | Reads free and total bytes for one GPU by NVML index. |
| `read_model_state()` | Requests the installed and loaded model lists independently. |
| `read_ollama()` | Reads one Ollama response within the configured timeout and reports failures for that reading. |
| `parse_installed()` | Extracts model names and installed disk sizes. |
| `parse_loaded()` | Extracts model names and runtime-reported VRAM usage. |
| `OllamaIntentClassifier.__init__()` | Stores the shared HTTP client, model name, and timeout. |
| `OllamaIntentClassifier.classify()` | Requests a label and short reason using a JSON schema. A failed or invalid response lets the profiler use its rules. |
