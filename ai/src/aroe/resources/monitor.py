import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import httpx

from aroe.config.settings import Settings
from aroe.integrations.machine import read_machine_capacity
from aroe.integrations.ollama import read_model_state

from .models import GPUWorkerSlots, PlanningState, ResourceSnapshot, WorkerCapacity, WorkerSlots


class ResourceMonitor:
    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self.snapshot: ResourceSnapshot | None = None
        deployment = settings.deployment
        self.workers = WorkerCapacity(
            cpu=WorkerSlots(configured=deployment.cpu_slots),
            gpus=tuple(
                GPUWorkerSlots(gpu.nvml_index, WorkerSlots(configured=gpu.slots))
                for gpu in deployment.gpus
            ),
        )

    async def refresh_resource_snapshot(self) -> None:
        deployment = self.settings.deployment
        previous = self.snapshot
        (ram, gpus), (installed, loaded) = await asyncio.gather(
            asyncio.to_thread(
                read_machine_capacity,
                deployment,
                previous.available_ram_bytes if previous else None,
                previous.gpus if previous else (),
            ),
            read_model_state(
                self.client,
                deployment.ollama_timeout_seconds,
                previous.installed_models if previous else None,
                previous.loaded_models if previous else None,
            ),
        )
        self.snapshot = ResourceSnapshot(datetime.now(UTC), ram, gpus, installed, loaded, self.workers)

    async def refresh_until_stopped(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.settings.deployment.refresh_seconds)
            except TimeoutError:
                await self.refresh_resource_snapshot()

    def get_planning_state(self) -> PlanningState:
        if self.snapshot is None:
            raise RuntimeError("The initial resource snapshot is not ready")
        return PlanningState(self.settings.app, self.snapshot)


@asynccontextmanager
async def start_resource_monitor(settings: Settings):
    deployment = settings.deployment
    async with httpx.AsyncClient(
        base_url=str(deployment.ollama_url), timeout=deployment.ollama_timeout_seconds, trust_env=False
    ) as client:
        monitor = ResourceMonitor(settings, client)
        await monitor.refresh_resource_snapshot()
        stop = asyncio.Event()
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(monitor.refresh_until_stopped(stop))
            try:
                yield monitor
            finally:
                stop.set()
