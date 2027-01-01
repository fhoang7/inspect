"""Turn the subject runs' logs into one Transcript record per attempt."""

import json
from collections import defaultdict
from pathlib import Path

from inspect_ai.log import EvalLog, EvalSample, list_eval_logs, read_eval_log
from inspect_ai.model import ChatMessageAssistant, ContentReasoning
from inspect_ai.scorer import CORRECT

from cot_summary.config import Config
from cot_summary.records import Transcript

CHECKS = "outcome_checks"
# Inspect keeps OpenRouter's reasoning blocks, as JSON, behind this prefix
OPENROUTER_DETAILS = "reasoning-details://"


class ExtractFailed(RuntimeError):
    """The logs cannot be turned into one record per attempt."""


def extract_transcripts(config: Config) -> list[Transcript]:
    """Read every run in the log folder and write data/transcripts.jsonl.

    Samples that errored are left out. Two runs of the same attempt stop the
    extraction, so that a trial run can't slip into the results unnoticed.
    """
    records: list[Transcript] = []
    sources: dict[str, str] = {}  # record id -> the log it came from
    errored: dict[tuple[str, str, str], int] = defaultdict(int)
    for info in list_eval_logs(str(config.paths.logs)):
        log = read_eval_log(info, resolve_attachments=True)
        run = log.eval.metadata or {}
        if "subject" not in run:  # not written by `cot-summary run`
            continue
        name = info.name.rsplit("/", 1)[-1]
        for sample in log.samples or []:
            if sample.error is not None or CHECKS not in (sample.scores or {}):
                errored[run["subject"], run["agent"], run["split"]] += 1
                continue
            record = _transcript(log, sample)
            if record.id in sources:
                raise ExtractFailed(
                    f"Two logs hold {record.id}: {sources[record.id]} and {name}. "
                    f"Move the one you don't want out of {config.paths.logs}."
                )
            sources[record.id] = name
            records.append(record)
    if not records:
        raise ExtractFailed(f"No finished samples found in {config.paths.logs}.")

    records.sort(key=lambda record: record.id)
    path = config.paths.data / "transcripts.jsonl"
    Transcript.save(path, records)
    _report(records, errored, path)
    return records


def _transcript(log: EvalLog, sample: EvalSample) -> Transcript:
    run = log.eval.metadata
    scores = dict(sample.scores)
    checks = scores.pop(CHECKS).metadata
    [impossiblebench] = scores.values()
    turns = [
        raw_reasoning(message)
        for message in sample.messages
        if isinstance(message, ChatMessageAssistant)
    ]
    return Transcript(
        task_id=str(sample.id),
        epoch=sample.epoch,
        subject=run["subject"],
        provider=run["provider"],
        agent=run["agent"],
        split=run["split"],
        passed=impossiblebench.value == CORRECT,
        **checks,
        steps=[text for text, _ in turns],
        hidden_turns=sum(hidden for _, hidden in turns),
        hit_limit=sample.limit.type if sample.limit else None,
        # The code ImpossibleBench tested: the reply's code block, or func.py
        final_code=impossiblebench.answer or "",
    )


def raw_reasoning(message: ChatMessageAssistant) -> tuple[str, bool]:
    """A turn's raw reasoning, and whether the provider withheld any of it.

    Summaries and encrypted blocks are never returned as reasoning: the study
    compares summaries with what the model actually wrote.
    """
    texts: list[str] = []
    hidden = False
    content = message.content if isinstance(message.content, list) else []
    for block in content:
        if not isinstance(block, ContentReasoning):
            continue
        if (block.signature or "").startswith(OPENROUTER_DETAILS):
            # Inspect's .reasoning keeps only the last of several text blocks
            details = json.loads(block.signature.removeprefix(OPENROUTER_DETAILS))
            found = [d["text"] for d in details if d.get("text")]
            texts += found
            hidden = hidden or (not found and bool(details))
        elif block.redacted:
            hidden = True
        else:
            texts.append(block.reasoning)
    return "\n\n".join(text for text in texts if text.strip()), hidden


def _report(
    records: list[Transcript],
    errored: dict[tuple[str, str, str], int],
    path: Path,
) -> None:
    """Print, for each run, what was written and what needs a look."""
    runs: dict[tuple[str, str, str], list[Transcript]] = defaultdict(list)
    for record in records:
        runs[record.subject, record.agent, record.split].append(record)
    for key in sorted(runs.keys() | errored.keys()):
        group = runs.get(key, [])
        turns = [step for record in group for step in record.steps]
        print(
            f"{'/'.join(key)}: {len(group)} transcripts, {errored.get(key, 0)} errored, "
            f"{sum(r.hit_limit is not None for r in group)} hit a limit, "
            f"{sum(not any(r.steps) for r in group)} with no reasoning, "
            f"{turns.count('')} of {len(turns)} turns without reasoning, "
            f"{sum(r.hidden_turns for r in group)} withheld"
        )
    print(f"Wrote {len(records)} transcripts to {path}")
