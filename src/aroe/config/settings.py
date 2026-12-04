import os
import tomllib
from pathlib import Path
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    model_validator,
)

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Seconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class SettingsSection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GPUSettings(SettingsSection):
    nvml_index: NonNegativeInt
    slots: PositiveInt


class DeploymentSettings(SettingsSection):
    ollama_url: HttpUrl
    ollama_timeout_seconds: Seconds
    refresh_seconds: Seconds
    cpu_slots: NonNegativeInt
    gpus: tuple[GPUSettings, ...] = ()

    @model_validator(mode="after")
    def validate_devices(self):
        indices = {gpu.nvml_index for gpu in self.gpus}
        if len(indices) != len(self.gpus):
            raise ValueError("GPU NVML indices must be unique")
        if not self.cpu_slots and not self.gpus:
            raise ValueError("Configure at least one eligible CPU or GPU worker slot")
        return self


class AppSettings(SettingsSection):
    allowed_models: tuple[Name, ...]
    allowed_tools: tuple[Name, ...]
    max_ram_bytes: NonNegativeInt
    max_vram_bytes: NonNegativeInt
    max_concurrent_runs: PositiveInt
    max_concurrent_runs_per_user: PositiveInt

    @model_validator(mode="after")
    def validate_limits(self):
        if self.max_concurrent_runs_per_user > self.max_concurrent_runs:
            raise ValueError("The per-user run limit cannot exceed the app run limit")
        return self


class IntakeSettings(SettingsSection):
    run_directory: Path = Path(".aroe/runs")
    max_files: PositiveInt = 8
    max_file_bytes: PositiveInt = 20 * 1024 * 1024


class ProfilingSettings(SettingsSection):
    classifier_model: Name | None = None
    classifier_timeout_seconds: Seconds = 10.0


class Settings(SettingsSection):
    deployment: DeploymentSettings
    app: AppSettings
    intake: IntakeSettings = Field(default_factory=IntakeSettings)
    profiling: ProfilingSettings = Field(default_factory=ProfilingSettings)


def load_settings() -> Settings:
    path = Path(os.environ.get("AROE_CONFIG", "aroe.toml"))
    with path.open("rb") as config:
        return Settings.model_validate(tomllib.load(config))
