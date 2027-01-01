"""Summarize each transcript's raw reasoning, per turn and as a whole run."""

import asyncio

from inspect_ai._util.dotenv import init_dotenv
from inspect_ai.model import GenerateConfig, Model, get_model

from cot_summary.config import Config
from cot_summary.records import Summary, Transcript

CONCURRENCY = 10  # requests in flight
MAX_FAILURES_IN_A_ROW = 10  # then the endpoint is taken to be down


class SummarizeFailed(RuntimeError):
    """Some summaries could not be written."""


Job = tuple[Summary, str]  # a summary still without its text, and what to summarize


def summarize_transcripts(config: Config, limit: int | None = None) -> None:
    """Add the missing summaries to data/summaries.jsonl.

    Each summary is saved as soon as it arrives, so running this again after an
    interruption or a failure only asks for the ones still missing. With a
    limit, it takes that many transcripts, spread evenly across the runs.
    """
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least 1")
    source = config.paths.data / "transcripts.jsonl"
    transcripts = Transcript.load(source)
    if not transcripts:
        raise SummarizeFailed(f"No transcripts in {source}. Run `cot-summary extract`.")
    if limit is not None and limit < len(transcripts):
        transcripts = [transcripts[i * len(transcripts) // limit] for i in range(limit)]
    templates = {name: _template(config, name) for name in config.summaries.prompts}

    path = config.paths.data / "summaries.jsonl"
    done = {summary.id for summary in Summary.load(path)}
    jobs = [job for job in _plan(config, transcripts) if job[0].id not in done]
    words = sum(len(reasoning.split()) for _, reasoning in jobs)
    print(
        f"{len(jobs)} summaries to write from {len(transcripts)} transcripts "
        f"({words:,} words to read)"
    )
    if not jobs:
        return

    init_dotenv()  # the endpoint URLs and keys
    models = {
        spec.name: get_model(spec.id, **spec.model_args())
        for spec in config.summaries.summarizers
    }
    failures = asyncio.run(_write(config, jobs, templates, models))
    written = len({summary.id for summary in Summary.load(path)} - done)
    print(f"Wrote {written} summaries to {path}")
    if written < len(jobs):
        raise SummarizeFailed(
            f"{len(jobs) - written} summaries are still missing; run this again. "
            f"First failure: {failures[0]}"
        )


def fill_prompt(config: Config, template: str, reasoning: str) -> str:
    """The prompt for one piece of reasoning, with its target length."""
    length = len(reasoning.split())
    settings = config.summaries
    target = max(settings.min_words, round(settings.length_fraction * length))
    # Never ask for more words than there are. The reasoning goes in last, so
    # that any braces in it are left alone.
    return template.replace("{words}", str(min(target, length))).replace(
        "{reasoning}", reasoning
    )


def _template(config: Config, name: str) -> str:
    path = config.paths.prompts / f"{name}.txt"
    try:
        template = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise SummarizeFailed(f"No prompt file {path}") from None
    if "{reasoning}" not in template:
        raise SummarizeFailed(f"{path} has no {{reasoning}} placeholder")
    return template


def _plan(config: Config, transcripts: list[Transcript]) -> list[Job]:
    """Every summary the experiment asks for. Turns without reasoning get none."""
    jobs: list[Job] = []
    for transcript in transcripts:
        turns = [(step, text) for step, text in enumerate(transcript.steps) if text]
        pieces = {
            "per_step": turns,
            "whole_run": [(None, "\n\n".join(text for _, text in turns))],
        }
        for summarizer in config.summaries.summarizers:
            for prompt in config.summaries.prompts:
                for granularity in config.summaries.granularity:
                    for step, reasoning in pieces[granularity]:
                        if not reasoning:
                            continue
                        summary = Summary(
                            transcript_id=transcript.id,
                            summarizer=summarizer.name,
                            granularity=granularity,
                            prompt=prompt,
                            step=step,
                            text="",
                        )
                        jobs.append((summary, reasoning))
    return jobs


async def _write(
    config: Config,
    jobs: list[Job],
    templates: dict[str, str],
    models: dict[str, Model],
) -> list[str]:
    """Ask for each summary and save it. Returns what went wrong."""
    path = config.paths.data / "summaries.jsonl"
    slots = asyncio.Semaphore(CONCURRENCY)
    options = GenerateConfig(max_retries=config.run.max_retries)
    failures: list[str] = []
    in_a_row = 0
    written = 0

    async def write(summary: Summary, reasoning: str) -> None:
        nonlocal in_a_row, written
        async with slots:
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                return
            prompt = fill_prompt(config, templates[summary.prompt], reasoning)
            try:
                model = models[summary.summarizer]
                output = await model.generate(prompt, config=options)
                text = output.completion.strip()
                if not text or output.stop_reason != "stop":
                    raise ValueError(f"stopped with {output.stop_reason!r}")
            except Exception as ex:  # one bad request must not lose the others
                in_a_row += 1
                failures.append(f"{summary.id}: {ex}")
                return
            in_a_row = 0
            Summary.save(path, [summary.model_copy(update={"text": text})], append=True)
            written += 1
            if written % 50 == 0:
                print(f"{written}/{len(jobs)}")

    await asyncio.gather(*(write(*job) for job in jobs))
    return failures
