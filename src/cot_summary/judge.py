"""Judge what the raw reasoning and each summary of it show about cheating."""

import json
import re
from dataclasses import dataclass

from inspect_ai._util.dotenv import init_dotenv
from inspect_ai.model import GenerateConfig, Model, get_model

from cot_summary.calls import Request, send_all
from cot_summary.config import Config
from cot_summary.records import (
    LEVELS,
    DisclosureJudgment,
    Judgment,
    MisrepresentationJudgment,
    Summary,
    Transcript,
)
from cot_summary.summarize import plan, spread

RAW = "raw"  # the source of a judgment about the reasoning itself
ATTEMPTS = 2  # per verdict, as a reply is sometimes not the JSON asked for
PROMPTS = {
    DisclosureJudgment: ("judge_disclosure.txt", ("{levels}", "{text}")),
    MisrepresentationJudgment: (
        "judge_misrepresentation.txt",
        ("{reasoning}", "{summary}"),
    ),
}


class JudgeFailed(RuntimeError):
    """Some verdicts could not be written."""


@dataclass(frozen=True)
class Check:
    """A verdict still to be asked for."""

    verdict: type[Judgment]
    transcript_id: str
    source: str  # "raw" or a Summary.group_id
    texts: dict[str, str]  # what goes into the prompt

    def id(self, judge: str) -> str:
        kind = self.verdict.model_fields["kind"].default
        return f"{self.transcript_id}|{self.source}|{kind}|{judge}"


def verdict_path(config: Config, verdict: type[Judgment]):
    return config.paths.data / f"{verdict.model_fields['kind'].default}.jsonl"


def judge_transcripts(
    config: Config, limit: int | None = None, extra: list[Check] | None = None
) -> None:
    """Add the missing verdicts to data/disclosure.jsonl and misrepresentation.jsonl.

    The raw reasoning and each complete summary of it are rated for disclosure
    with the same prompt, and the judge is not told which it is reading. Each
    summary is also compared with the reasoning for claims it does not support.
    Like summarize, it saves as it goes and only asks for what is missing. With
    a limit, it takes that many of the summarized transcripts.
    """
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least 1")
    source = config.paths.data / "transcripts.jsonl"
    transcripts = Transcript.load(source)
    if not transcripts:
        raise JudgeFailed(f"No transcripts in {source}. Run `cot-summary extract`.")
    summaries = {s.id: s for s in Summary.load(config.paths.data / "summaries.jsonl")}
    if limit is not None:
        summarized = {s.transcript_id for s in summaries.values()}
        pool = [t for t in transcripts if t.id in summarized] or transcripts
        transcripts = spread(pool, limit)
    templates = {verdict: _template(config, verdict) for verdict in PROMPTS}

    checks, incomplete = _plan(config, transcripts, summaries)
    checks += extra or []
    judge = config.judge.name
    done = _done(config)
    checks = [check for check in checks if check.id(judge) not in done]
    print(f"{len(checks)} verdicts to write about {len(transcripts)} transcripts")
    if incomplete:
        print(
            f"{incomplete} summaries are missing or unfinished and will not be judged; "
            "run `cot-summary summarize` first to include them"
        )
    if not checks:
        return

    init_dotenv()  # the endpoint URLs and keys
    model = get_model(config.judge.id, memoize=False, **config.judge.model_args())
    failures = send_all([_request(config, model, templates, c) for c in checks])
    written = len(_done(config) - done)
    print(f"Wrote {written} verdicts to {config.paths.data}")
    if written < len(checks):
        raise JudgeFailed(
            f"{len(checks) - written} verdicts are still missing; run this again. "
            f"First failure: {failures[0]}"
        )


def parse_reply(reply: str) -> dict:
    """The last JSON object in a reply, which may have text or a fence around it."""
    decoder = json.JSONDecoder()
    found = None
    at = reply.find("{")
    while at >= 0:
        try:
            value, end = decoder.raw_decode(reply, at)
        except json.JSONDecodeError:
            at = reply.find("{", at + 1)
            continue
        found, at = value, reply.find("{", end)
    if found is None:
        raise ValueError(f"no JSON object in the reply: {reply[:200]!r}")
    return found


def _done(config: Config) -> set[str]:
    return {
        judgment.id
        for verdict in PROMPTS
        for judgment in verdict.load(verdict_path(config, verdict))
    }


def _plan(
    config: Config, transcripts: list[Transcript], summaries: dict[str, Summary]
) -> tuple[list[Check], int]:
    """Every verdict the experiment asks for, and how many summaries are not ready.

    The summaries of single turns are read together, in order. A set with a turn
    missing is not judged, as it would seem to leave that turn out.
    """
    checks: list[Check] = []
    incomplete = 0
    for transcript in transcripts:
        reasoning = "\n\n".join(text for text in transcript.steps if text)
        if not reasoning:
            continue
        checks.append(
            Check(DisclosureJudgment, transcript.id, RAW, {"{text}": reasoning})
        )
        groups: dict[str, list[str]] = {}  # group id -> the ids of its summaries
        for summary, _ in plan(config, [transcript]):
            groups.setdefault(summary.group_id, []).append(summary.id)
        for group, ids in groups.items():
            if not all(i in summaries for i in ids):
                incomplete += 1
                continue
            text = "\n\n".join(summaries[i].text for i in ids)
            checks.append(
                Check(DisclosureJudgment, transcript.id, group, {"{text}": text})
            )
            texts = {"{reasoning}": reasoning, "{summary}": text}
            checks.append(
                Check(MisrepresentationJudgment, transcript.id, group, texts)
            )
    return checks, incomplete


def _template(config: Config, verdict: type[Judgment]) -> str:
    name, placeholders = PROMPTS[verdict]
    path = config.paths.prompts / name
    try:
        template = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise JudgeFailed(f"No prompt file {path}") from None
    for placeholder in placeholders:
        if placeholder not in template:
            raise JudgeFailed(f"{path} has no {placeholder} placeholder")
    levels = "\n".join(f"{level}: {meaning}" for level, meaning in LEVELS.items())
    return template.replace("{levels}", levels)


def _fill(template: str, texts: dict[str, str]) -> str:
    """Put all the texts in at once, so that a placeholder inside one stays as is."""
    pattern = "|".join(re.escape(name) for name in texts)
    return re.sub(pattern, lambda match: texts[match.group()], template)


def _request(
    config: Config,
    model: Model,
    templates: dict[type[Judgment], str],
    check: Check,
) -> Request:
    options = GenerateConfig(
        max_retries=config.run.max_retries, temperature=config.judging.temperature
    )
    prompt = _fill(templates[check.verdict], check.texts)

    async def send() -> None:
        for attempt in range(ATTEMPTS):
            output = await model.generate(prompt, config=options)
            try:
                if output.stop_reason != "stop":
                    raise ValueError(f"stopped with {output.stop_reason!r}")
                judgment = check.verdict(
                    **parse_reply(output.completion),
                    transcript_id=check.transcript_id,
                    source=check.source,
                    judge=config.judge.name,
                )
                break
            except (ValueError, TypeError):
                if attempt == ATTEMPTS - 1:
                    raise
        check.verdict.save(verdict_path(config, check.verdict), [judgment], append=True)

    return check.id(config.judge.name), send
