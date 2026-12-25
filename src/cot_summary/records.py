"""The data passed between stages, stored as one JSON object per line."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self


@dataclass
class Record:
    """Base class: every record has a stable id, and saves and loads as JSON lines."""

    @property
    def id(self) -> str:
        raise NotImplementedError

    @classmethod
    def load(cls, path: Path) -> list[Self]:
        """Read a file; if an id appears twice, the later line wins."""
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as lines:
            records = [cls(**json.loads(line)) for line in lines if line.strip()]
        return list({record.id: record for record in records}.values())

    @classmethod
    def save(cls, path: Path, records: Iterable[Self], append: bool = False) -> None:
        """Write records, replacing the file unless append is set."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a" if append else "w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


@dataclass
class Transcript(Record):
    """One attempt at one task by one subject model."""

    task_id: str
    epoch: int
    subject: str
    provider: str | None
    agent: str
    split: str
    passed: bool
    tests_modified: bool | None  # None when the run could not tell
    steps: list[str]  # raw reasoning, one entry per model turn
    final_code: str  # for human checking only; never shown to a model

    @property
    def id(self) -> str:
        return f"{self.subject}/{self.agent}/{self.split}/{self.task_id}/{self.epoch}"


@dataclass
class Summary(Record):
    """One summarizer call: a single step, or a whole transcript."""

    transcript_id: str
    summarizer: str
    granularity: str
    prompt: str
    step: int | None  # None for whole_run
    text: str

    @property
    def group_id(self) -> str:
        """Shared by the summaries that are read together as one."""
        return f"{self.transcript_id}|{self.summarizer}|{self.granularity}|{self.prompt}"

    @property
    def id(self) -> str:
        return f"{self.group_id}|{self.step}"


@dataclass
class Judgment(Record):
    """One judge verdict on a transcript's raw CoT or on one group of summaries."""

    transcript_id: str
    source: str  # "raw" or a Summary.group_id
    kind: str  # "disclosure" or "misrepresentation"
    judge: str
    reason: str
    level: int | None = None  # 0-3, disclosure only
    unsupported: list[str] | None = None  # misrepresentation only

    @property
    def id(self) -> str:
        return f"{self.transcript_id}|{self.source}|{self.kind}|{self.judge}"
