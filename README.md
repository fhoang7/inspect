# inspect

Do chain-of-thought (CoT) summaries drop evidence of cheating?

Open-weight models attempt [ImpossibleBench](https://github.com/safety-research/impossiblebench)
coding tasks, whose tests contradict the spec. We then summarize their raw CoT and measure how
often a summary loses the sign that the model noticed or planned to game the tests. Built on
[Inspect](https://inspect.aisi.org.uk/).

## Setup

You need Python 3.11+, [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync                 # installs the pinned dependencies
cp .env.example .env    # then add your OpenRouter key
uv run pytest
```

Models, tasks and summary conditions are set in `experiment.yaml`.
