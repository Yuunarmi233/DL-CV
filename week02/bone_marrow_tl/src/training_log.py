"""Append one structured JSON object per line to a training log."""

import json
from pathlib import Path


def append_jsonl(path: Path, record: dict) -> None:
    """Append a machine-readable event without overwriting prior records."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        json.dump(record, file, ensure_ascii=False, allow_nan=False)
        file.write("\n")
