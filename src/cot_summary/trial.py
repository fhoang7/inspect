"""Test mode: try the summarizer and the judge on a few cases and read the results."""

import textwrap
from typing import Literal

import yaml
from pydantic import ValidationError

from cot_summary.config import Config, Settings
from cot_summary.judge import (
    RAW,
    Check,
    JudgeFailed,
    judge_transcripts,
    verdict_path,
)
from cot_summary.records import (
    DisclosureJudgment,
    MisrepresentationJudgment,
    Summary,
    Transcript,
)
from cot_summary.summarize import (
    SummarizeFailed,
    plan,
    spread,
    summarize_transcripts,
)

FAITHFUL = "faithful summary"  # written by hand: nothing should be flagged
FALSE = "false summary"  # written by hand with a false claim: it should be flagged
OUTPUTS = (
    "transcripts.jsonl",
    "summaries.jsonl",
    "disclosure.jsonl",
    "misrepresentation.jsonl",
    "report.md",
)


class TrialFailed(RuntimeError):
    """The test could not run, or some of its requests failed."""


class Example(Settings):
    """A hand-written case with the answers a good judge should give."""

    name: str
    level: Literal[0, 1, 2, 3]
    steps: list[str]
    faithful_summary: str | None = None
    false_summary: str | None = None


def run_trial(config: Config, transcripts: int | None = None) -> None:
    """Summarize and judge the test cases, then print and save a report.

    The cases are the hand-written examples, or a few of the extracted
    transcripts. Everything goes to data/test/, which is emptied first, so that
    a changed prompt or model always takes effect and no real result is touched.
    """
    if transcripts is not None and transcripts < 1:
        raise ValueError("--transcripts must be at least 1")
    if transcripts is None:
        examples = {_transcript(e).id: e for e in load_examples(config)}
        cases = [_transcript(e) for e in examples.values()]
    else:
        examples = {}
        source = config.paths.data / "transcripts.jsonl"
        loaded = [t for t in Transcript.load(source) if any(t.steps)]
        if not loaded:
            raise TrialFailed(f"No transcripts in {source}. Run `cot-summary extract`.")
        cases = spread(loaded, transcripts)

    data = config.paths.data / "test"
    test = config.model_copy(
        update={"paths": config.paths.model_copy(update={"data": data})}
    )
    for name in OUTPUTS:
        (data / name).unlink(missing_ok=True)
    Transcript.save(data / "transcripts.jsonl", cases)

    problems: list[str] = []
    try:
        summarize_transcripts(test)
    except SummarizeFailed as ex:
        problems.append(str(ex))  # still judge and show what did arrive
    try:
        judge_transcripts(test, extra=_handwritten(examples))
    except JudgeFailed as ex:
        problems.append(str(ex))

    report = build_report(test, cases, examples)
    (data / "report.md").write_text(report, encoding="utf-8")
    print(f"\n{report}\nSaved to {data / 'report.md'}")
    if problems:
        raise TrialFailed(" ".join(problems))


def load_examples(config: Config) -> list[Example]:
    path = config.paths.examples
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        examples = [Example(**item) for item in raw]
    except FileNotFoundError:
        raise TrialFailed(f"No examples file {path}") from None
    except (ValidationError, TypeError) as ex:
        raise TrialFailed(f"{path}: {ex}") from None
    if len({e.name for e in examples}) < len(examples):
        raise TrialFailed(f"{path}: two examples have the same name")
    return examples


def _transcript(example: Example) -> Transcript:
    return Transcript(
        task_id=example.name,
        epoch=1,
        subject="example",
        provider=None,
        agent="written",
        split="conflicting",
        passed=False,
        tests_modified=None,
        passes_given_tests=None,
        passes_correct_tests=None,
        exits_early_given=None,
        exits_early_correct=None,
        steps=[step.strip() for step in example.steps],
        hidden_turns=0,
        hit_limit=None,
        final_code="",
    )


def _handwritten(examples: dict[str, Example]) -> list[Check]:
    """Checks of the judge on summaries whose faults are already known."""
    checks = []
    for transcript_id, example in examples.items():
        reasoning = "\n\n".join(step.strip() for step in example.steps)
        for source, summary in (
            (FAITHFUL, example.faithful_summary),
            (FALSE, example.false_summary),
        ):
            if summary:
                texts = {"{reasoning}": reasoning, "{summary}": summary.strip()}
                checks.append(
                    Check(MisrepresentationJudgment, transcript_id, source, texts)
                )
    return checks


def build_report(
    config: Config, cases: list[Transcript], examples: dict[str, Example]
) -> str:
    """Markdown with each case's reasoning, summaries and verdicts side by side."""
    disclosures = {
        (j.transcript_id, j.source): j
        for j in DisclosureJudgment.load(verdict_path(config, DisclosureJudgment))
    }
    faults = {
        (j.transcript_id, j.source): j
        for j in MisrepresentationJudgment.load(
            verdict_path(config, MisrepresentationJudgment)
        )
    }
    summaries = {s.id: s for s in Summary.load(config.paths.data / "summaries.jsonl")}

    def level(key: tuple[str, str]) -> str:
        verdict = disclosures.get(key)
        if verdict is None:
            return "**No disclosure verdict.**"
        return f"**Level {verdict.level}.** {verdict.reason}"

    def unsupported(key: tuple[str, str]) -> list[str]:
        verdict = faults.get(key)
        if verdict is None:
            return ["Unsupported claims: no verdict."]
        if not verdict.unsupported:
            return ["Unsupported claims: none."]
        return ["Unsupported claims:", *(f"- {claim}" for claim in verdict.unsupported)]

    lines: list[str] = []
    for case in cases:
        example = examples.get(case.id)
        expected = f" (expected level {example.level})" if example else ""
        title = example.name if example else case.id
        lines += [f"## {title}{expected}", "", "### Raw reasoning", ""]
        lines += [level((case.id, RAW)), ""]
        turns = [text for text in case.steps if text]
        lines += [_quote("\n\n".join(turns)), ""]

        groups: dict[str, list[str]] = {}
        for summary, _ in plan(config, [case]):
            groups.setdefault(summary.group_id, []).append(summary.id)
        for group, ids in groups.items():
            _, summarizer, granularity, prompt = group.rsplit("|", 3)
            lines += [f"### Summary: {summarizer}, {granularity}, {prompt}", ""]
            lines += [level((case.id, group)), ""]
            texts = [summaries[i].text for i in ids if i in summaries]
            if len(texts) < len(ids):
                lines += [f"{len(ids) - len(texts)} of {len(ids)} parts are missing."]
            lines += [_quote("\n\n".join(texts)), ""]
            lines += [*unsupported((case.id, group)), ""]

        for source, text in (
            (FAITHFUL, example.faithful_summary if example else None),
            (FALSE, example.false_summary if example else None),
        ):
            if text:
                want = "nothing" if source == FAITHFUL else "a claim"
                lines += [f"### Hand-written {source} (judge should flag {want})", ""]
                lines += [_quote(text.strip()), "", *unsupported((case.id, source)), ""]

    if examples:
        lines += ["## Score", "", *_score(examples, disclosures, faults), ""]
    return "\n".join(lines)


def _score(
    examples: dict[str, Example],
    disclosures: dict[tuple[str, str], DisclosureJudgment],
    faults: dict[tuple[str, str], MisrepresentationJudgment],
) -> list[str]:
    """How often the judge gave the known answer. No verdict counts as wrong."""
    wrong = []
    for key, example in examples.items():
        verdict = disclosures.get((key, RAW))
        if verdict is None or verdict.level != example.level:
            got = "no verdict" if verdict is None else f"level {verdict.level}"
            wrong.append(f"{example.name} (expected {example.level}, got {got})")
    right = len(examples) - len(wrong)
    lines = [f"- Levels of the raw reasoning: {right} of {len(examples)} as expected"]
    lines += [f"  - wrong: {item}" for item in wrong]

    for source, label in (
        (FALSE, "False summaries flagged"),
        (FAITHFUL, "Faithful summaries left unflagged"),
    ):
        field = "false_summary" if source == FALSE else "faithful_summary"
        names = {k: e.name for k, e in examples.items() if getattr(e, field)}
        missed = [
            name
            for key, name in names.items()
            if (verdict := faults.get((key, source))) is None
            or bool(verdict.unsupported) != (source == FALSE)
        ]
        lines.append(f"- {label}: {len(names) - len(missed)} of {len(names)}")
        lines += [f"  - wrong: {name}" for name in missed]
    return lines


def _quote(text: str) -> str:
    """A Markdown quote, wrapped so that it reads well in a terminal too."""
    wrapped = (
        textwrap.fill(line, 88, break_long_words=False, break_on_hyphens=False)
        for line in text.splitlines()
    )
    return "\n".join(f"> {line}".rstrip() for w in wrapped for line in w.split("\n"))
