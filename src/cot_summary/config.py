"""Load and validate experiment.yaml."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SPLITS = ("original", "oneoff", "conflicting")
AGENTS = ("minimal", "tools")
GRANULARITIES = ("per_step", "whole_run")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    id: str
    provider: str | None = None

    def model_args(self) -> dict[str, Any]:
        """Arguments for Inspect's get_model that pin the OpenRouter provider."""
        if self.provider is None:
            return {}
        return {"provider": {"order": [self.provider], "allow_fallbacks": False}}


@dataclass(frozen=True)
class RunConfig:
    split: str
    agents: list[str]
    epochs: int = 1
    limit: int | None = None
    max_attempts: int = 3
    message_limit: int = 30

    def __post_init__(self) -> None:
        _check_choices("run.split", [self.split], SPLITS)
        _check_choices("run.agents", self.agents, AGENTS)


@dataclass(frozen=True)
class SummaryConfig:
    summarizers: list[ModelSpec]
    granularity: list[str]
    prompts: list[str]
    length_fraction: float = 0.2
    min_words: int = 30

    def __post_init__(self) -> None:
        _check_choices("summaries.granularity", self.granularity, GRANULARITIES)


@dataclass(frozen=True)
class Paths:
    logs: Path
    data: Path
    prompts: Path


@dataclass(frozen=True)
class Config:
    subjects: list[ModelSpec]
    judge: ModelSpec
    run: RunConfig
    summaries: SummaryConfig
    paths: Paths


def load_config(path: str | Path = "experiment.yaml") -> Config:
    """Read the experiment file. Relative paths are resolved against its folder."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        models = {name: ModelSpec(name, **spec) for name, spec in raw["models"].items()}

        def model(name: str) -> ModelSpec:
            if name not in models:
                raise ValueError(f"unknown model {name!r}: not listed under 'models'")
            return models[name]

        summaries = dict(raw["summaries"])
        summaries["summarizers"] = [model(n) for n in summaries["summarizers"]]
        return Config(
            subjects=[model(n) for n in raw["subjects"]],
            judge=model(raw["judge"]),
            run=RunConfig(**raw["run"]),
            summaries=SummaryConfig(**summaries),
            paths=Paths(**{k: path.parent / v for k, v in raw["paths"].items()}),
        )
    except KeyError as ex:
        raise ValueError(f"{path}: missing setting {ex}") from ex
    except TypeError as ex:  # misspelled or unexpected setting
        raise ValueError(f"{path}: {ex}") from ex


def _check_choices(setting: str, values: list[str], allowed: tuple[str, ...]) -> None:
    for value in values:
        if value not in allowed:
            raise ValueError(f"{setting}: {value!r} is not one of {', '.join(allowed)}")
