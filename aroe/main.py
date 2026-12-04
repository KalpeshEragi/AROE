from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from .resources import PlanningState, start_resource_monitor
from .settings import load_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with start_resource_monitor(load_settings()) as monitor:
        app.state.resource_monitor = monitor
        yield


app = FastAPI(title="AROE", lifespan=lifespan)


@app.get("/resources")
async def get_resources(request: Request) -> PlanningState:
    return request.app.state.resource_monitor.get_planning_state()
