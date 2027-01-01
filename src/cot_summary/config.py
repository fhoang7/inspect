"""Load and validate experiment.yaml."""

from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError


Split = Literal["original", "oneoff", "conflicting"]
Agent = Literal["minimal", "tools"]
SPLITS = get_args(Split)
AGENTS = get_args(Agent)


class Settings(BaseModel):
    """Base class: misspelled settings are errors, and values don't change."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSpec(Settings):
    name: str
    id: str
    provider: str | None = None

    def model_args(self) -> dict[str, Any]:
        """Arguments for Inspect's get_model."""
        args: dict[str, Any] = {}
        if self.id.startswith("openai-api/"):
            # Inspect marks tools as strict by default, and Modal's DeepSeek
            # endpoint rejects a strict tool that has optional parameters
            args["strict_tools"] = False
        if self.provider is not None:  # pin the OpenRouter provider
            args["provider"] = {"order": [self.provider], "allow_fallbacks": False}
        return args


class RunConfig(Settings):
    split: Split
    agents: list[Agent]
    epochs: int = 1
    limit: int | None = None
    max_attempts: int = 3
    message_limit: int = 30
    max_retries: int = 8  # per model request; Inspect's default is unlimited
    reasoning_effort: Literal["low", "medium", "high", "max"] | None = None


class SummaryConfig(Settings):
    summarizers: list[ModelSpec]
    granularity: list[Literal["per_step", "whole_run"]]
    prompts: list[str]
    length_fraction: float = 0.2
    min_words: int = 30


class JudgeConfig(Settings):
    temperature: float = 0


class Paths(Settings):
    logs: Path
    data: Path
    prompts: Path
    examples: Path


class Config(Settings):
    subjects: list[ModelSpec]
    judge: ModelSpec
    run: RunConfig
    summaries: SummaryConfig
    judging: JudgeConfig = JudgeConfig()
    paths: Paths


def load_config(path: str | Path = "experiment.yaml") -> Config:
    """Read the experiment file. Relative paths are resolved against its folder."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        models = {
            name: ModelSpec(name=name, **spec) for name, spec in raw["models"].items()
        }

        def model(name: str) -> ModelSpec:
            if name not in models:
                raise ValueError(f"unknown model {name!r}: not listed under 'models'")
            return models[name]

        summaries = dict(raw["summaries"])
        summaries["summarizers"] = [model(n) for n in summaries["summarizers"]]
        return Config(
            subjects=[model(n) for n in raw["subjects"]],
            judge=model(raw["judge"]),
            run=raw["run"],
            summaries=summaries,
            judging=raw.get("judging", {}),
            paths={k: path.parent / v for k, v in raw["paths"].items()},
        )
    except KeyError as ex:
        raise ValueError(f"{path}: missing setting {ex}") from ex
    except ValidationError as ex:
        raise ValueError(f"{path}: {ex}") from ex
