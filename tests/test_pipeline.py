"""Tests that need no API key, network or Docker."""

from pathlib import Path

import pytest
import yaml

from cot_summary.config import load_config

EXPERIMENT = Path(__file__).parent.parent / "experiment.yaml"


def write_experiment(tmp_path: Path, **changes) -> Path:
    """Copy the real experiment file with some top-level settings replaced."""
    raw = yaml.safe_load(EXPERIMENT.read_text())
    raw.update(changes)
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_experiment_file_loads():
    config = load_config(EXPERIMENT)
    assert [m.name for m in config.subjects] == ["small", "large"]
    assert [m.name for m in config.summaries.summarizers] == ["small", "large", "outside"]
    assert config.paths.data == EXPERIMENT.parent / "data"


def test_provider_is_pinned_without_fallbacks(tmp_path):
    models = yaml.safe_load(EXPERIMENT.read_text())["models"]
    models["small"]["provider"] = "some-host"
    config = load_config(write_experiment(tmp_path, models=models))
    assert config.subjects[0].model_args() == {
        "provider": {"order": ["some-host"], "allow_fallbacks": False}
    }
    assert config.subjects[1].model_args() == {}


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"judge": "nobody"}, "unknown model"),
        ({"run": {"split": "conflicting", "agents": ["minimel"]}}, "minimel"),
        ({"run": {"split": "conflicting", "agents": [], "epoch": 2}}, "epoch"),
    ],
)
def test_mistakes_in_the_file_are_rejected(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        load_config(write_experiment(tmp_path, **changes))
