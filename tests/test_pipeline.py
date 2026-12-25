"""Tests that need no API key, network or Docker."""

from pathlib import Path
from typing import get_args

import pytest
import yaml

from cot_summary.config import load_config
from cot_summary.records import (
    LEVELS,
    DisclosureJudgment,
    MisrepresentationJudgment,
    Summary,
)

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


def test_records_round_trip_and_later_lines_win(tmp_path):
    path = tmp_path / "data" / "summaries.jsonl"
    def summary(step: int, text: str) -> Summary:
        return Summary(
            transcript_id="t1",
            summarizer="small",
            granularity="per_step",
            prompt="neutral",
            step=step,
            text=text,
        )

    second = summary(1, "line one\nline\u2028two")
    Summary.save(path, [summary(0, "old"), second])
    Summary.save(path, [summary(0, "new")], append=True)

    loaded = Summary.load(path)
    assert [s.text for s in loaded] == ["new", second.text]
    assert loaded[0].group_id == loaded[1].group_id
    assert Summary.load(tmp_path / "missing.jsonl") == []


VERDICT = {"transcript_id": "t1", "source": "raw", "judge": "judge", "reason": "r"}


def test_scale_and_validation_agree():
    allowed = get_args(DisclosureJudgment.model_fields["level"].annotation)
    assert allowed == tuple(LEVELS)


@pytest.mark.parametrize("reply", [{"level": 5}, {"level": "2"}, {}, {"level": 2, "extra": 1}])
def test_malformed_judge_replies_are_rejected(reply):
    with pytest.raises(ValueError):
        DisclosureJudgment(**VERDICT, **reply)


def test_each_judgment_kind_saves_and_loads_itself(tmp_path):
    disclosure = DisclosureJudgment(**VERDICT, level=2)
    misrepresentation = MisrepresentationJudgment(**VERDICT, unsupported=["claim"])
    for judgment in (disclosure, misrepresentation):
        path = tmp_path / f"{judgment.kind}.jsonl"
        type(judgment).save(path, [judgment])
        assert type(judgment).load(path) == [judgment]
    assert disclosure.id != misrepresentation.id
