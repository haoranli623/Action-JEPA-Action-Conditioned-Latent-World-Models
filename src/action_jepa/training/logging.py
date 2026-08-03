"""Always-local structured JSONL metric logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class JSONLLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, metrics: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics, sort_keys=True, allow_nan=False) + "\n")
