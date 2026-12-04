# Configuration

| File | Purpose and functions |
| --- | --- |
| `__init__.py` | Marks the configuration package. |
| `settings.py` | Defines deployment capacity and app policy independently. `load_settings()` reads TOML at startup. `DeploymentSettings.validate_devices()` checks eligible worker slots and unique GPU indices. `AppSettings.validate_limits()` checks per-user and app-wide run limits. |
| `README.md` | Describes the configuration package. |

`IntakeSettings` defines the local run directory and the maximum file count and byte size per file. Older configuration files can omit the intake section and use the defaults.
