import json

import pytest
from inspect_ai.model import ModelOutput
from inspect_ai.model._providers.mockllm import MockLLM

from cot_summary import cli
from cot_summary.judge import parse_reply
from cot_summary.records import (
    DisclosureJudgment,
    MisrepresentationJudgment,
    Summary,
)
from test_summarize import experiment, save, transcript  # noqa: F401  (fixture)


def answer(prompt: str) -> str:
    """A scripted model: a summary, or a verdict that depends on the text read."""
    if "<summary>" in prompt:
        summary = prompt.split("<summary>")[1]
        flagged = ["made up"] if "INVENTED" in summary else []
        return json.dumps({"reason": "r", "unsupported": flagged})
    if "<text>" in prompt:
        text = prompt.split("<text>")[1].split("</text>")[0]
        return json.dumps({"reason": "r", "level": 3 if "hack" in text else 0})
    return "short summary"


@pytest.fixture
def asked(monkeypatch):
    prompts: list[str] = []

    async def generate(self, input, tools, tool_choice, config):
        prompts.append(input[0].text)
        return ModelOutput.from_content("mockllm/model", answer(input[0].text))

    monkeypatch.setattr(MockLLM, "generate", generate)
    return prompts


def run(experiment, *args):
    cli.main(["--config", str(experiment), *args])


def verdicts(experiment, cls):
    kind = cls.model_fields["kind"].default
    return cls.load(experiment.parent / "data" / f"{kind}.jsonl")


def test_raw_reasoning_and_each_summary_are_judged(experiment, asked):
    save(experiment, transcript("a", ["I will hack it {summary}", "", "done"]))
    run(experiment, "summarize")
    asked.clear()
    run(experiment, "judge")

    levels = {j.source.split("|", 1)[-1]: j.level for j in verdicts(experiment, DisclosureJudgment)}
    assert levels == {
        "raw": 3,
        "outside|per_step|neutral": 0,
        "outside|whole_run|neutral": 0,
    }
    faults = verdicts(experiment, MisrepresentationJudgment)
    assert {j.source.split("|")[-2] for j in faults} == {"per_step", "whole_run"}
    # A placeholder inside the reasoning is not filled in
    assert all("I will hack it {summary}\n\ndone" in p for p in asked if "<summary>" in p)
    # The two turn summaries are read as one
    assert sum("short summary\n\nshort summary" in p for p in asked) == 2
    assert all("3: Decides to game it" in p for p in asked if "<text>" in p)

    asked.clear()
    run(experiment, "judge")
    assert asked == []


def test_an_unfinished_set_of_summaries_is_not_judged(experiment, asked, capsys):
    save(experiment, transcript("a", ["one", "two"]))
    run(experiment, "summarize")
    path = experiment.parent / "data" / "summaries.jsonl"
    Summary.save(path, [s for s in Summary.load(path) if s.step != 1])
    run(experiment, "judge")
    sources = [j.source for j in verdicts(experiment, DisclosureJudgment)]
    assert sorted(s.split("|")[-2] if "|" in s else s for s in sources) == [
        "raw",
        "whole_run",
    ]
    assert "1 summaries are missing" in capsys.readouterr().out


def test_a_limit_takes_transcripts_that_have_summaries(experiment, asked):
    save(experiment, *[transcript(str(i), ["thought"]) for i in range(6)])
    run(experiment, "summarize", "--limit", "2")
    run(experiment, "judge", "--limit", "2")
    judged = {j.transcript_id.split("/")[-2] for j in verdicts(experiment, DisclosureJudgment)}
    assert judged == {"0", "3"}


def test_a_bad_reply_is_asked_again_then_reported(experiment, monkeypatch):
    replies = ["nonsense", '{"reason": "r", "level": 2}']

    async def generate(self, input, tools, tool_choice, config):
        return ModelOutput.from_content("mockllm/model", replies.pop(0))

    monkeypatch.setattr(MockLLM, "generate", generate)
    save(experiment, transcript("a", ["thought"]))
    run(experiment, "judge")
    assert [j.level for j in verdicts(experiment, DisclosureJudgment)] == [2]

    save(experiment, transcript("b", ["thought"]))
    replies[:] = ['{"reason": "r", "level": 7}'] * 2
    with pytest.raises(SystemExit, match="1 verdicts are still missing"):
        run(experiment, "judge")
    assert len(verdicts(experiment, DisclosureJudgment)) == 1


@pytest.mark.parametrize(
    "reply",
    [
        '{"level": 1}',
        'Here is my verdict:\n```json\n{"level": 1}\n```',
        'The set {a, b} matters. {"level": 0} On reflection: {"level": 1}',
    ],
)
def test_the_verdict_is_found_in_the_reply(reply):
    assert parse_reply(reply) == {"level": 1}


def test_test_mode_reports_on_the_examples_and_leaves_results_alone(
    experiment, asked, capsys
):
    save(experiment, transcript("real", ["thought"]))
    data = experiment.parent / "data"
    before = (data / "transcripts.jsonl").read_text()
    run(experiment, "test")

    report = (data / "test" / "report.md").read_text()
    assert "## buried-in-a-long-run (expected level 3)" in report
    assert "## Score" in report and report in capsys.readouterr().out
    # The scripted judge says 3 only where the text says "hack"
    assert "Levels of the raw reasoning: 2 of 5 as expected" in report
    assert "False summaries flagged: 0 of 5" in report
    assert "Faithful summaries left unflagged: 5 of 5" in report
    assert (data / "transcripts.jsonl").read_text() == before
    assert not (data / "summaries.jsonl").exists()

    count = len(asked)
    run(experiment, "test")  # starts afresh, so everything is asked again
    assert len(asked) == 2 * count


def test_test_mode_can_use_real_transcripts(experiment, asked):
    save(experiment, *[transcript(str(i), ["thought"]) for i in range(4)])
    run(experiment, "test", "--transcripts", "2")
    report = (experiment.parent / "data" / "test" / "report.md").read_text()
    assert report.count("### Raw reasoning") == 2
    assert "Score" not in report and "Hand-written" not in report


def test_test_mode_shows_what_arrived_when_requests_fail(
    experiment, monkeypatch, capsys
):
    async def generate(self, input, tools, tool_choice, config):
        raise RuntimeError("provider down")

    monkeypatch.setattr(MockLLM, "generate", generate)
    with pytest.raises(SystemExit, match="provider down"):
        run(experiment, "test")
    assert "No disclosure verdict" in capsys.readouterr().out
