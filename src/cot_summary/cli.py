"""The one command: cot-summary <stage>."""

import argparse
import sys

from cot_summary.config import AGENTS, SPLITS, Config, RunConfig, load_config
from cot_summary.subjects import RunFailed, run_subjects


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cot-summary", description=__doc__)
    parser.add_argument("--config", default="experiment.yaml")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the subject models on ImpossibleBench")
    run.add_argument("--limit", type=int, help="number of tasks, e.g. 5 for a pilot")
    run.add_argument("--agent", choices=AGENTS, help="run only this agent")
    run.add_argument("--split", choices=SPLITS, help="e.g. original for the control")

    args = parser.parse_args(argv)
    try:
        config = with_overrides(
            load_config(args.config), args.limit, args.agent, args.split
        )
        run_subjects(config)
    except ValueError as ex:
        parser.error(str(ex))
    except RunFailed as ex:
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
