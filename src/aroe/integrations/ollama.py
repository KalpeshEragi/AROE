import asyncio
from datetime import UTC, datetime
from typing import Callable, TypeVar

import httpx
from pydantic import BaseModel, NonNegativeInt

from aroe.resources.models import InstalledModel, LoadedModel, Reading, failed_reading

T = TypeVar("T")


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


async def read_model_state(
    client: httpx.AsyncClient,
    timeout: float,
    previous_installed: Reading[tuple[InstalledModel, ...]] | None,
    previous_loaded: Reading[tuple[LoadedModel, ...]] | None,
) -> tuple[Reading[tuple[InstalledModel, ...]], Reading[tuple[LoadedModel, ...]]]:
    installed, loaded = await asyncio.gather(
        read_ollama(client, "api/tags", parse_installed, previous_installed, timeout),
        read_ollama(client, "api/ps", parse_loaded, previous_loaded, timeout),
    )
    return installed, loaded
