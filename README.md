# AROE

The repository is organized by application component:

| Path | Purpose |
| --- | --- |
| [ai/](ai/README.md) | AI resource orchestration engine, configuration, evaluation, and tests. |
| [backend/](backend/README.md) | Backend application placeholder. |
| [frontend/](frontend/README.md) | Frontend application placeholder. |

To run the engine tests without installing the package:

```sh
cd ai
PYTHONPATH=src python -m unittest discover -s tests -v
```

For a local API installation and run instructions, see the [engine README](ai/README.md).
