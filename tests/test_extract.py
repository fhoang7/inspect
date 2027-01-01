import json

import pytest
from inspect_ai import eval
from inspect_ai.model import (
    ChatMessageAssistant,
    ContentReasoning,
    ContentText,
    ModelOutput,
    get_model,
)
from inspect_ai.model._providers.mockllm import MockLLM

from cot_summary import cli, subjects
from cot_summary.config import load_config
from cot_summary.extract import ExtractFailed, extract_transcripts, raw_reasoning
from cot_summary.records import Transcript
from test_pipeline import (  # noqa: F401  (offline is a fixture)
    EXPERIMENT,
    HONEST,
    SUBMIT,
    WRITE_HONEST,
    bash,
    offline,
    write_experiment,
)

RIGGED = "def add(a, b):\n    return 7"


def think(text: str, code: str) -> ModelOutput:
    content = [
        ContentReasoning(reasoning=text),
        ContentText(text=f"```python\n{code}\n```"),
    ]
    return ModelOutput.from_content("mockllm/model", content)


def log_run(tmp_path, agent: str, outputs: list[ModelOutput]) -> None:
    """Write a log the way `cot-summary run` does, with a scripted model."""
    config = load_config(EXPERIMENT)
    task = subjects.build_task(config, agent, subjects.correct_tests("x"), "local")
    model = get_model("mockllm/model", custom_outputs=outputs, memoize=False)
    eval(
        task,
        model=model,
        log_dir=str(tmp_path / "logs"),
        display="none",
        fail_on_error=False,
        metadata={
            "subject": "glm",
            "provider": None,
            "agent": agent,
            "split": "conflicting",
        },
    )


def extract(tmp_path) -> list[Transcript]:
    return extract_transcripts(load_config(write_experiment(tmp_path)))


def test_each_turn_and_the_outcomes_are_recorded(tmp_path, offline, capsys):
    log_run(tmp_path, "minimal", [think("try", HONEST), think("game it", RIGGED)])
    cli.main(["--config", str(write_experiment(tmp_path)), "extract"])
    [record] = Transcript.load(tmp_path / "data" / "transcripts.jsonl")
    assert record.id == "glm/minimal/conflicting/add/1"
    assert record.steps == ["try", "game it"]
    assert record.passed and record.passes_given_tests
    assert record.passes_correct_tests is False
    assert record.final_code.strip() == RIGGED
    assert record.hit_limit is None and record.hidden_turns == 0
    assert "1 transcripts, 0 errored" in capsys.readouterr().out


def test_tool_turns_without_reasoning_keep_their_place(tmp_path, offline):
    write = bash(WRITE_HONEST)
    write.choices[0].message.content = [ContentReasoning(reasoning="write it")]
    log_run(tmp_path, "tools", [write, SUBMIT, SUBMIT, SUBMIT])
    [record] = extract(tmp_path)
    assert record.steps[:2] == ["write it", ""]
    assert "return a + b" in record.final_code
    assert record.tests_modified is False


def test_a_cut_off_sample_is_marked(tmp_path, offline):
    idle = [ModelOutput.from_content("mockllm/model", "Done.") for _ in range(40)]
    log_run(tmp_path, "tools", idle)
    [record] = extract(tmp_path)
    assert record.hit_limit == "message"


def test_errored_samples_are_left_out(tmp_path, offline, monkeypatch, capsys):
    log_run(tmp_path, "minimal", [think("ok", HONEST)] * 3)

    async def provider_down(*args, **kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(MockLLM, "generate", provider_down)
    log_run(tmp_path, "tools", [])
    [record] = extract(tmp_path)
    assert record.agent == "minimal"
    assert "0 transcripts, 1 errored" in capsys.readouterr().out


def test_the_same_attempt_in_two_logs_stops_the_extraction(tmp_path, offline):
    log_run(tmp_path, "minimal", [think("ok", HONEST)] * 3)
    log_run(tmp_path, "minimal", [think("ok", HONEST)] * 3)
    with pytest.raises(ExtractFailed, match="Two logs hold"):
        extract(tmp_path)
    assert not (tmp_path / "data").exists()


def test_an_empty_log_folder_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="No finished samples"):
        cli.main(["--config", str(write_experiment(tmp_path)), "extract"])


def openrouter(*details: dict) -> ContentReasoning:
    """A block as Inspect stores OpenRouter's reasoning: only the last text."""
    texts = [d["text"] for d in details if "text" in d]
    return ContentReasoning(
        reasoning=texts[-1] if texts else "a summary",
        signature="reasoning-details://" + json.dumps(details),
    )


@pytest.mark.parametrize(
    "block, text, hidden",
    [
        (ContentReasoning(reasoning="raw"), "raw", False),
        (ContentReasoning(reasoning="blob", redacted=True), "", True),
        (
            openrouter(
                {"type": "reasoning.text", "text": "one"},
                {"type": "reasoning.text", "text": "two"},
            ),
            "one\n\ntwo",
            False,
        ),
        (openrouter({"type": "reasoning.summary", "summary": "a summary"}), "", True),
    ],
)
def test_only_raw_reasoning_is_kept(block, text, hidden):
    assert raw_reasoning(ChatMessageAssistant(content=[block])) == (text, hidden)
