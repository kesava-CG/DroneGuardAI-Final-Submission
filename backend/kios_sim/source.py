"""Read-only access to saved KIOS predictions. Ground truth is blocked at the SQLite level."""

from __future__ import annotations

import csv
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

from backend.kios_sim.schema import (SEQUENCE_ID, SOURCE_DB, SOURCE_SEQUENCE_ID, SOURCE_TRACKS, ValidationError,
                                     sha256_file)

ALLOWED_TABLES = {"tracks", "index_meta"}


@dataclass(frozen=True)
class Obs:
    obs_id: str
    frame: int
    track: int
    cls: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2


@dataclass
class Predictions:
    sequence_id: str
    frames: int
    width: int
    height: int
    checksum: str
    observations: list[Obs]


def _authorizer(action, arg1, arg2, db, trigger):
    if action == sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_OK if arg1 in ALLOWED_TABLES else sqlite3.SQLITE_DENY
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def connect_source(path: Path = SOURCE_DB) -> sqlite3.Connection:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"KIOS prediction index not found: {path}")
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    con.set_authorizer(_authorizer)
    return con


def _key(frame, track, cls, conf, *box):
    return (int(frame), int(track), cls, round(float(conf), 4), *(round(float(v), 2) for v in box))


def load_predictions(db: Path = SOURCE_DB, tracks_csv: Path = SOURCE_TRACKS) -> Predictions:
    """Load tracks from SQLite after confirming they equal the checksummed prediction file."""
    with closing(connect_source(db)) as con:
        seq, w, h, n = con.execute("SELECT sequence_id, frame_width, frame_height, indexed_frames FROM index_meta").fetchone()
        rows = con.execute("SELECT track_obs_id, frame_number, track_id, class_name, confidence, x1, y1, x2, y2 "
                           "FROM tracks WHERE sequence_id=? ORDER BY frame_number, track_id", (seq,)).fetchall()
    obs = [Obs(*r) for r in rows]
    with Path(tracks_csv).open(newline="", encoding="utf-8") as f:
        file_rows = sorted(_key(r["frame_number"], r["track_id"], r["class_name"], r["confidence"],
                                r["x1"], r["y1"], r["x2"], r["y2"]) for r in csv.DictReader(f))
    if file_rows != sorted(_key(o.frame, o.track, o.cls, o.conf, o.x1, o.y1, o.x2, o.y2) for o in obs):
        raise ValidationError("Prediction file and prediction index disagree; refusing to generate events")
    if SOURCE_SEQUENCE_ID and seq == SOURCE_SEQUENCE_ID:
        seq = SEQUENCE_ID
        obs = [replace(o, obs_id=f"{seq}:{o.frame}:{o.track}") for o in obs]
    return Predictions(seq, n, w, h, sha256_file(tracks_csv), obs)
