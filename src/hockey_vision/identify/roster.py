"""Game rosters: the set of jersey numbers OCR reads are allowed to produce.

JSON format::

    {"home": [2, 7, 11, 17, 30], "away": [1, 4, 9, 17, 35]}

Team color clusters are unlabeled ("A"/"B"), so for now a read is valid if the number is on
*either* roster. TODO: map clusters to home/away (e.g. from a few labeled frames) and validate
per team.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Roster:
    teams: dict[str, set[int]] = field(default_factory=dict)

    @property
    def numbers(self) -> set[int]:
        out: set[int] = set()
        for v in self.teams.values():
            out |= v
        return out

    def allows(self, number: int) -> bool:
        return not self.teams or number in self.numbers

    @classmethod
    def load(cls, path: Optional[str | Path]) -> "Roster":
        if path is None:
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({str(k): {int(n) for n in v} for k, v in data.items()})
