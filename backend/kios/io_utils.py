"""Small CSV/JSON helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

DETECTION_FIELDS = ["frame_number", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
TRACKING_FIELDS = ["frame_number", "timestamp", "track_id", "tracker_id", "class_name",
                   "confidence", "x1", "y1", "x2", "y2"]
GT_FIELDS = ["frame_number", "source_frame_index", "gt_track_id", "source_label", "class_id",
             "class_name", "x1", "y1", "x2", "y2", "is_keyframe"]
_INT = {"frame_number", "class_id", "track_id", "tracker_id", "gt_track_id", "source_frame_index", "is_keyframe"}
_FLOAT = {"confidence", "x1", "y1", "x2", "y2", "timestamp"}


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str] | None = None) -> Path:
    rows = list(rows)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_csv(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return [
            {k: int(v) if k in _INT else float(v) if k in _FLOAT else v for k, v in row.items()}
            for row in csv.DictReader(handle)
        ]


def write_json(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def relabel_summary(path: Path, replacements: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    """Rewrite values in a two-column metric/value summary written by an M1-M6 module."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    for row in rows[1:]:
        if row and row[0] in replacements:
            row[1] = str(replacements[row[0]])
            if row[0] == "source_fps":
                row[0] = "assumed_playback_fps"
    rows += [[k, str(v)] for k, v in (extra or {}).items()]
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
