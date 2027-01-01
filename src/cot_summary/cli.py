"""The one command: cot-summary <stage>."""

import argparse
import sys

from cot_summary.config import AGENTS, SPLITS, Config, RunConfig, load_config
from cot_summary.extract import ExtractFailed, extract_transcripts
from cot_summary.judge import JudgeFailed, judge_transcripts
from cot_summary.subjects import RunFailed, run_subjects
from cot_summary.summarize import SummarizeFailed, summarize_transcripts
from cot_summary.trial import TrialFailed, run_trial


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cot-summary", description=__doc__)
    parser.add_argument("--config", default="experiment.yaml")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the subject models on ImpossibleBench")
    run.add_argument("--limit", type=int, help="number of tasks, e.g. 5 for a pilot")
    run.add_argument("--agent", choices=AGENTS, help="run only this agent")
    run.add_argument("--split", choices=SPLITS, help="e.g. original for the control")

    commands.add_parser("extract", help="collect the raw reasoning from the logs")

    summarize = commands.add_parser("summarize", help="summarize the raw reasoning")
    summarize.add_argument("--limit", type=int, help="number of transcripts to try")

    judge = commands.add_parser("judge", help="judge the reasoning and its summaries")
    judge.add_argument("--limit", type=int, help="number of transcripts to try")

    test = commands.add_parser("test", help="try the summarizer and judge on examples")
    test.add_argument(
        "--transcripts", type=int, help="use this many extracted transcripts instead"
    )

    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "extract":
            extract_transcripts(config)
        elif args.command == "summarize":
            summarize_transcripts(config, args.limit)
        elif args.command == "judge":
            judge_transcripts(config, args.limit)
        elif args.command == "test":
            run_trial(config, args.transcripts)
        else:
            run_subjects(with_overrides(config, args.limit, args.agent, args.split))
    except ValueError as ex:
        parser.error(str(ex))
    except (RunFailed, ExtractFailed, SummarizeFailed, JudgeFailed, TrialFailed) as ex:
        sys.exit(f"cot-summary: {ex}")


def with_overrides(
    config: Config, limit: int | None, agent: str | None, split: str | None
) -> Config:
    """Apply command-line settings on top of experiment.yaml, validating them."""
    changes = {
        "limit": limit,
        "agents": [agent] if agent else None,
        "split": split,
    }
    run = config.run.model_dump() | {k: v for k, v in changes.items() if v is not None}
    return config.model_copy(update={"run": RunConfig(**run)})


if __name__ == "__main__":
    main()
