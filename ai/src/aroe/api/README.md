# API

| File | Purpose and functions |
| --- | --- |
| `__init__.py` | Marks the API package. |
| `main.py` | Creates the app. `lifespan()` loads settings, initializes the run store and configured question profiler, and manages the resource monitor and classifier HTTP client. |
| `routes.py` | Defines Module 1 routes. `get_resources()` returns the configured app policy and cached snapshot. |
| `runs.py` | Defines the Module 2 route. `create_run()` sends the question and files to the intake store and maps rejected inputs to HTTP errors. |
| `README.md` | Documents the API package and routes. |

| Method | Path | Purpose | Inputs | Output |
| --- | --- | --- | --- | --- |
| GET | `/resources` | Inspect app policy and the latest shared resource snapshot. | None | HTTP 200 with `app` and `resources`. |
| POST | `/runs` | Accept a question and preserve each uploaded PDF, WAV, PNG, JPEG, MP4 video, or CSV as a separate input. | Multipart `question` and optional repeated `files` fields. | HTTP 201 with `run_id` and `items`. HTTP 413 for file limits, 415 for an unsupported or malformed format, and 422 for missing or empty inputs. |
| GET | `/docs`, `/redoc`, `/openapi.json`, `/docs/oauth2-redirect` | Access FastAPI's generated documentation and Swagger redirect page. | No AROE inputs | Documentation HTML, OpenAPI JSON, or the redirect page. |
