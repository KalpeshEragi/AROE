# Configuration

| File | Purpose and functions |
| --- | --- |
| `__init__.py` | Marks the configuration package. |
| `settings.py` | Defines deployment capacity and app policy independently. `load_settings()` reads TOML at startup. `DeploymentSettings.validate_devices()` checks eligible worker slots and unique GPU indices. `AppSettings.validate_limits()` checks per-user and app-wide run limits. |
| `README.md` | Describes the configuration package. |

`IntakeSettings` defines the local run directory and the maximum file count and byte size per file. Older configuration files can omit the intake section and use the defaults.

`ProfilingSettings` accepts an optional classifier model name and timeout. An omitted model keeps intent classification rule-based. The classifier can use an execution model by name or a dedicated Ollama model. The app's execution allowlist remains in `[app]`.
