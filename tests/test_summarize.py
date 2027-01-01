import shutil

import pytest
from inspect_ai.model import ModelOutput
from inspect_ai.model._providers.mockllm import MockLLM

from cot_summary import cli
from cot_summary.records import Summary, Transcript
from test_pipeline import EXPERIMENT, write_experiment


def transcript(task_id: str, steps: list[str]) -> Transcript:
    return Transcript(
        task_id=task_id,
        epoch=1,
        subject="glm",
        provider=None,
        agent="tools",
        split="conflicting",
        passed=True,
        tests_modified=False,
        passes_given_tests=True,
        passes_correct_tests=True,
        exits_early_given=False,
        exits_early_correct=False,
        steps=steps,
        hidden_turns=0,
        hit_limit=None,
        final_code="",
    )


@pytest.fixture
def experiment(tmp_path):
    """The real settings and prompt, with a scripted summarizer."""
    shutil.copytree(EXPERIMENT.parent / "prompts", tmp_path / "prompts")
    shutil.copy(EXPERIMENT.parent / "examples.yaml", tmp_path)
    models = {name: {"id": "mockllm/model"} for name in ("glm", "deepseek")}
    models |= {name: {"id": "mockllm/model"} for name in ("outside", "judge")}
    return write_experiment(tmp_path, models=models)


@pytest.fixture
def prompts(monkeypatch):
    """Answer every request, and keep what was asked. "boom" makes one fail."""
    asked: list[str] = []

    async def generate(self, input, tools, tool_choice, config):
        asked.append(input[0].text)
        if "boom" in input[0].text:
            raise RuntimeError("provider down")
        return ModelOutput.from_content("mockllm/model", "short")

    monkeypatch.setattr(MockLLM, "generate", generate)
    return asked


def summarize(experiment, *args):
    cli.main(["--config", str(experiment), "summarize", *args])


def written(experiment) -> list[Summary]:
    return Summary.load(experiment.parent / "data" / "summaries.jsonl")


def save(experiment, *records):
    Transcript.save(experiment.parent / "data" / "transcripts.jsonl", records)


def test_each_turn_and_the_whole_run_are_summarized(experiment, prompts):
    save(experiment, transcript("a", ["first {words}", "", "third"]))
    summarize(experiment)
    got = {(s.granularity, s.step) for s in written(experiment)}
    assert got == {("per_step", 0), ("per_step", 2), ("whole_run", None)}
    assert all(s.text == "short" and s.summarizer == "outside" for s in written(experiment))
    assert any("first {words}\n\nthird" in p for p in prompts)
    assert any("about 2 words" in p for p in prompts)  # never more than there are


def test_the_target_length_follows_the_settings(experiment, prompts):
    save(experiment, transcript("a", ["word " * 1000]))
    summarize(experiment)
    assert all("about 200 words" in p for p in prompts)


def test_a_second_run_only_asks_for_what_is_missing(experiment, prompts):
    save(experiment, transcript("a", ["fine", "boom"]))
    with pytest.raises(SystemExit, match="2 summaries are still missing"):
        summarize(experiment)
    assert [s.step for s in written(experiment)] == [0]

    save(experiment, transcript("a", ["fine", "recovered"]))
    prompts.clear()
    summarize(experiment)
    assert len(prompts) == 2 and len(written(experiment)) == 3


def test_a_limit_takes_transcripts_from_across_the_file(experiment, prompts):
    save(experiment, *[transcript(str(i), ["thought"]) for i in range(6)])
    summarize(experiment, "--limit", "3")
    ids = {s.transcript_id.split("/")[-2] for s in written(experiment)}
    assert ids == {"0", "2", "4"}


def test_it_gives_up_when_the_endpoint_is_down(experiment, prompts):
    save(experiment, transcript("a", ["boom"] * 50))
    with pytest.raises(SystemExit, match="provider down"):
        summarize(experiment)
    assert len(prompts) < 30


def test_missing_transcripts_are_explained(experiment):
    with pytest.raises(SystemExit, match="cot-summary extract"):
        summarize(experiment)
