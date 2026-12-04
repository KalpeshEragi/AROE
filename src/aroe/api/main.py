from contextlib import asynccontextmanager

from fastapi import FastAPI

from aroe.config.settings import load_settings
from aroe.intake.storage import RunStore
from aroe.resources.monitor import start_resource_monitor

from .routes import router
from .runs import router as runs_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    app.state.run_store = RunStore(settings.intake)
    async with start_resource_monitor(settings) as monitor:
        app.state.resource_monitor = monitor
        yield


app = FastAPI(title="AROE", lifespan=lifespan)
app.include_router(router)
app.include_router(runs_router)
