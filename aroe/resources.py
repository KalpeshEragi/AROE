import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Callable, Generic, Literal, TypeVar

import httpx
import psutil
from pydantic import BaseModel, NonNegativeInt, computed_field

from .settings import AppSettings, DeploymentSettings, Settings

T = TypeVar("T")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Reading(Generic[T]):
    status: Literal["fresh", "stale", "unavailable"]
    value: T | None
    observed_at: datetime | None
    error: str | None = None


@dataclass(frozen=True)
class GPUMemory:
    free_bytes: int
    total_bytes: int


@dataclass(frozen=True)
class GPUReading:
    nvml_index: int
    vram: Reading[GPUMemory]


class OllamaModel(BaseModel, frozen=True):
    name: str


class OllamaInstalledModel(OllamaModel):
    size: NonNegativeInt


class OllamaLoadedModel(OllamaModel):
    size_vram: NonNegativeInt


class InstalledResponse(BaseModel):
    models: list[OllamaInstalledModel]


class LoadedResponse(BaseModel):
    models: list[OllamaLoadedModel]


@dataclass(frozen=True)
class InstalledModel:
    name: str
    disk_bytes: int


@dataclass(frozen=True)
class LoadedModel:
    name: str
    vram_bytes: int


class WorkerSlots(BaseModel, frozen=True):
    configured: NonNegativeInt
    occupied: NonNegativeInt = 0

    @computed_field
    @property
    def free(self) -> int:
        return self.configured - self.occupied


@dataclass(frozen=True)
class GPUWorkerSlots:
    nvml_index: int
    slots: WorkerSlots


@dataclass(frozen=True)
class WorkerCapacity:
    cpu: WorkerSlots
    gpus: tuple[GPUWorkerSlots, ...]


@dataclass(frozen=True)
class ResourceSnapshot:
    refreshed_at: datetime
    available_ram_bytes: Reading[int]
    gpus: tuple[GPUReading, ...]
    installed_models: Reading[tuple[InstalledModel, ...]]
    loaded_models: Reading[tuple[LoadedModel, ...]]
    workers: WorkerCapacity


@dataclass(frozen=True)
class PlanningState:
    app: AppSettings
    resources: ResourceSnapshot


def failed_reading(previous: Reading[T] | None, error: str) -> Reading[T]:
    if previous is not None and previous.observed_at is not None:
        return Reading("stale", previous.value, previous.observed_at, error)
    return Reading("unavailable", None, None, error)


def sample(read: Callable[[], T], previous: Reading[T] | None,
           errors: tuple[type[Exception], ...]) -> Reading[T]:
    try:
        return Reading("fresh", read(), datetime.now(UTC))
    except errors as exc:
        return failed_reading(previous, type(exc).__name__)


def read_machine_capacity(settings: DeploymentSettings, previous: ResourceSnapshot | None):
    ram = sample(
        lambda: psutil.virtual_memory().available,
        previous.available_ram_bytes if previous else None,
        (OSError, psutil.Error),
    )
    prior_gpus = {gpu.nvml_index: gpu.vram for gpu in previous.gpus} if previous else {}
    if not settings.gpus:
        return ram, ()

    try:
        import pynvml
    except ImportError:
        return ram, tuple(
            GPUReading(gpu.nvml_index, failed_reading(prior_gpus.get(gpu.nvml_index), "NVML binding unavailable"))
            for gpu in settings.gpus
        )

    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as exc:
        return ram, tuple(
            GPUReading(gpu.nvml_index, failed_reading(prior_gpus.get(gpu.nvml_index), type(exc).__name__))
            for gpu in settings.gpus
        )

    try:
        return ram, tuple(
            GPUReading(gpu.nvml_index, sample(
                lambda: read_gpu_memory(pynvml, gpu.nvml_index),
                prior_gpus.get(gpu.nvml_index),
                (pynvml.NVMLError,),
            ))
            for gpu in settings.gpus
        )
    finally:
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError as exc:
            logger.warning("NVML shutdown failed: %s", exc)


def read_gpu_memory(nvml, index: int) -> GPUMemory:
    handle = nvml.nvmlDeviceGetHandleByIndex(index)
    memory = nvml.nvmlDeviceGetMemoryInfo(handle)
    return GPUMemory(free_bytes=memory.free, total_bytes=memory.total)


async def read_ollama(client: httpx.AsyncClient, path: str, parse: Callable[[object], T],
                      previous: Reading[T] | None, timeout: float) -> Reading[T]:
    try:
        async with asyncio.timeout(timeout):
            response = await client.get(path)
            response.raise_for_status()
            return Reading("fresh", parse(response.json()), datetime.now(UTC))
    except (httpx.HTTPError, ValueError, TimeoutError) as exc:
        return failed_reading(previous, type(exc).__name__)


def parse_installed(payload: object) -> tuple[InstalledModel, ...]:
    models = InstalledResponse.model_validate(payload).models
    return tuple({model.name: InstalledModel(model.name, model.size) for model in models}.values())


def parse_loaded(payload: object) -> tuple[LoadedModel, ...]:
    models = LoadedResponse.model_validate(payload).models
    return tuple({model.name: LoadedModel(model.name, model.size_vram) for model in models}.values())


async def read_model_state(client: httpx.AsyncClient, previous: ResourceSnapshot | None,
                           timeout: float):
    return await asyncio.gather(
        read_ollama(client, "api/tags", parse_installed, previous.installed_models if previous else None, timeout),
        read_ollama(client, "api/ps", parse_loaded, previous.loaded_models if previous else None, timeout),
    )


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
        (ram, gpus), (installed, loaded) = await asyncio.gather(
            asyncio.to_thread(read_machine_capacity, deployment, self.snapshot),
            read_model_state(self.client, self.snapshot, deployment.ollama_timeout_seconds),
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
