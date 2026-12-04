from dataclasses import dataclass
from datetime import datetime
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, NonNegativeInt, computed_field

from aroe.config.settings import AppSettings

T = TypeVar("T")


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
