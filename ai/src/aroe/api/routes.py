from fastapi import APIRouter, Request

from aroe.resources.models import PlanningState

router = APIRouter()


@router.get("/resources")
async def get_resources(request: Request) -> PlanningState:
    return request.app.state.resource_monitor.get_planning_state()
