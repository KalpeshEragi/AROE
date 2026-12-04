# API

| File | Purpose and functions |
| --- | --- |
| `__init__.py` | Marks the API package. |
| `main.py` | Creates the app. `lifespan()` loads settings, starts the monitor before serving requests, and closes it at shutdown. |
| `routes.py` | Defines Module 1 routes. `get_resources()` returns the configured app policy and cached snapshot. |
| `README.md` | Documents the API package and routes. |

| Method | Path | Purpose | Inputs | Output |
| --- | --- | --- | --- | --- |
| GET | `/resources` | Inspect app policy and the latest shared resource snapshot. | None | HTTP 200 with `app` and `resources`. |
| GET | `/docs`, `/redoc`, `/openapi.json`, `/docs/oauth2-redirect` | Access FastAPI's generated documentation and Swagger redirect page. | No AROE inputs | Documentation HTML, OpenAPI JSON, or the redirect page. |
