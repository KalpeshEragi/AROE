from contextlib import asynccontextmanager

from fastapi import FastAPI

from aroe.resources.monitor import start_resource_monitor
from aroe.config.settings import load_settings

from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with start_resource_monitor(load_settings()) as monitor:
        app.state.resource_monitor = monitor
        yield


app = FastAPI(title="AROE", lifespan=lifespan)
app.include_router(router)
