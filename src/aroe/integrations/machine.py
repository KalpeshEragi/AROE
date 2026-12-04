import logging
from datetime import UTC, datetime
from typing import Callable, TypeVar

import psutil

from aroe.config.settings import DeploymentSettings
from aroe.resources.models import GPUMemory, GPUReading, Reading, failed_reading

T = TypeVar("T")
logger = logging.getLogger(__name__)


def _sample(read: Callable[[], T], previous: Reading[T] | None,
           errors: tuple[type[Exception], ...]) -> Reading[T]:
    try:
        return Reading("fresh", read(), datetime.now(UTC))
    except errors as exc:
        return failed_reading(previous, type(exc).__name__)


def read_machine_capacity(
    settings: DeploymentSettings,
    previous_ram: Reading[int] | None,
    previous_gpus: tuple[GPUReading, ...],
) -> tuple[Reading[int], tuple[GPUReading, ...]]:
    ram = _sample(
        lambda: psutil.virtual_memory().available,
        previous_ram,
        (OSError, psutil.Error),
    )
    prior_gpus = {gpu.nvml_index: gpu.vram for gpu in previous_gpus}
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
            GPUReading(gpu.nvml_index, _sample(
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
