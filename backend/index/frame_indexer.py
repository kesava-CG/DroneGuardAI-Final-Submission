"""Build a searchable SQLite frame index from M1-M5 DroneGuard outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.index.query_engine import FrameQueryEngine
from backend.telemetry.telemetry_simulator import DISCLAIMER as TELEMETRY_DISCLAIMER


LOGGER = logging.getLogger("droneguard.index")

SUMMARY_FIELDS = ["metric", "value"]
ALERT_DISCLAIMER_FRAGMENT = "simulated telemetry"
TIMESTAMP_TOLERANCE = 5e-5

DETECTION_REQUIRED = {
    "frame_number",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
}
TRACKING_REQUIRED = {
    "frame_number",
    "timestamp",
    "track_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
}
TELEMETRY_REQUIRED = {
    "sequence_id",
    "frame_number",
    "timestamp",
    "drone_id",
    "latitude",
    "longitude",
    "altitude_m",
    "heading_deg",
    "speed_mps",
    "battery_percent",
    "flight_status",
    "data_source",
    "notes",
}
SYNC_REQUIRED = {
    "frame_number",
    "timestamp",
    "track_id",
    "latitude",
    "longitude",
    "data_source",
    "notes",
}
ALERT_REQUIRED = {
    "alert_id",
    "timestamp",
    "frame_number",
    "track_id",
    "event_type",
    "severity",
    "explanation",
    "rule_id",
    "class_name",
    "zone_id",
    "latitude",
    "longitude",
    "altitude_m",
    "heading_deg",
    "speed_mps",
    "battery_percent",
    "data_source",
    "disclaimer",
    "parent_alert_id",
}

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE index_meta (
    sequence_id TEXT PRIMARY KEY,
    video_path TEXT NOT NULL,
    fps REAL NOT NULL,
    frame_width INTEGER NOT NULL,
    frame_height INTEGER NOT NULL,
    indexed_frames INTEGER NOT NULL,
    max_frames INTEGER NOT NULL,
    built_at TEXT NOT NULL,
    disclaimer TEXT NOT NULL
);

CREATE TABLE frames (
    sequence_id TEXT NOT NULL,
    frame_number INTEGER NOT NULL,
    timestamp REAL NOT NULL,
    video_path TEXT NOT NULL,
    detection_count INTEGER NOT NULL,
    track_count INTEGER NOT NULL,
    alert_count INTEGER NOT NULL,
    has_person INTEGER NOT NULL,
    telemetry_available INTEGER NOT NULL,
    PRIMARY KEY (sequence_id, frame_number),
    FOREIGN KEY (sequence_id) REFERENCES index_meta(sequence_id)
);

CREATE TABLE telemetry (
    sequence_id TEXT NOT NULL,
    frame_number INTEGER NOT NULL,
    timestamp REAL NOT NULL,
    drone_id TEXT,
    latitude REAL,
    longitude REAL,
    altitude_m REAL,
    heading_deg REAL,
    speed_mps REAL,
    battery_percent REAL,
    flight_status TEXT,
    data_source TEXT NOT NULL,
    notes TEXT NOT NULL,
    PRIMARY KEY (sequence_id, frame_number),
    FOREIGN KEY (sequence_id, frame_number)
        REFERENCES frames(sequence_id, frame_number)
);

CREATE TABLE detections (
    detection_id TEXT PRIMARY KEY,
    sequence_id TEXT NOT NULL,
    frame_number INTEGER NOT NULL,
    timestamp REAL NOT NULL,
    class_id INTEGER,
    class_name TEXT NOT NULL,
    confidence REAL,
    x1 REAL,
    y1 REAL,
    x2 REAL,
    y2 REAL,
    FOREIGN KEY (sequence_id, frame_number)
        REFERENCES frames(sequence_id, frame_number)
);

CREATE TABLE tracks (
    track_obs_id TEXT PRIMARY KEY,
    sequence_id TEXT NOT NULL,
    frame_number INTEGER NOT NULL,
    timestamp REAL NOT NULL,
    track_id INTEGER NOT NULL,
    tracker_id INTEGER,
    class_name TEXT NOT NULL,
    confidence REAL,
    x1 REAL,
    y1 REAL,
    x2 REAL,
    y2 REAL,
    UNIQUE (sequence_id, frame_number, track_id),
    FOREIGN KEY (sequence_id, frame_number)
        REFERENCES frames(sequence_id, frame_number)
);

CREATE TABLE alerts (
    alert_id TEXT PRIMARY KEY,
    sequence_id TEXT NOT NULL,
    frame_number INTEGER NOT NULL,
    timestamp REAL NOT NULL,
    track_id INTEGER,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    explanation TEXT,
    rule_id TEXT,
    class_name TEXT,
    zone_id TEXT,
    latitude REAL,
    longitude REAL,
    altitude_m REAL,
    heading_deg REAL,
    speed_mps REAL,
    battery_percent REAL,
    data_source TEXT,
    disclaimer TEXT NOT NULL,
    parent_alert_id TEXT,
    FOREIGN KEY (sequence_id, frame_number)
        REFERENCES frames(sequence_id, frame_number),
    FOREIGN KEY (parent_alert_id) REFERENCES alerts(alert_id)
);

CREATE INDEX idx_frames_timestamp ON frames(sequence_id, timestamp);
CREATE INDEX idx_detections_class ON detections(sequence_id, class_name);
CREATE INDEX idx_detections_frame ON detections(sequence_id, frame_number);
CREATE INDEX idx_tracks_track_id ON tracks(sequence_id, track_id);
CREATE INDEX idx_tracks_timestamp ON tracks(sequence_id, timestamp);
CREATE INDEX idx_alerts_frame ON alerts(sequence_id, frame_number);
CREATE INDEX idx_alerts_timestamp ON alerts(sequence_id, timestamp);
CREATE INDEX idx_alerts_event ON alerts(sequence_id, event_type);
"""


def frame_timestamp(frame_number: int, fps: float) -> float:
    """Return the M3/M4 timestamp for a 1-based frame number."""
    return round((int(frame_number) - 1) / float(fps), 4)


def _empty_to_none(value: Any) -> Any:
    """Convert pandas NA or blank strings to None."""
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if pd.isna(value):
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


def _require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    """Raise if a source table is missing required columns."""
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


class FrameIndexer:
    """Build, validate, and publish a SQLite frame index."""

    def __init__(self, output_dir: str | Path | None = None) -> None:
        """Initialize the indexer.

        Args:
            output_dir: Directory for the published SQLite file and summary CSV.
        """
        project_root = Path(__file__).resolve().parents[2]
        self.output_dir = Path(output_dir) if output_dir else project_root / "outputs" / "index"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        video_path: str | Path,
        detections_csv: str | Path,
        tracking_csv: str | Path,
        telemetry_csv: str | Path,
        synced_csv: str | Path,
        alerts_csv: str | Path,
        sequence_id: str = "uav0000086_00000_v",
        max_frames: int = 100,
    ) -> dict[str, Any]:
        """Index one sequence and publish the database only after validation."""
        started = time.perf_counter()
        summary: dict[str, Any] = {
            "status": "failed",
            "sequence_id": sequence_id,
            "max_frames": max_frames,
            "indexed_frames": 0,
            "frame_rows": 0,
            "detection_rows": 0,
            "track_rows": 0,
            "telemetry_rows": 0,
            "alert_rows": 0,
            "validation_errors": 0,
            "build_seconds": 0.0,
            "database_bytes": 0,
            "database_path": "",
            "summary_csv": "",
            "disclaimer": TELEMETRY_DISCLAIMER,
            "error": "",
        }
        db_path = self.output_dir / f"{sequence_id}_frame_index.sqlite"
        summary_path = self.output_dir / f"{sequence_id}_index_summary.csv"
        temp_path: Path | None = None

        try:
            video_meta = self._inspect_video(Path(video_path), max_frames)
            detections = self._load_csv(detections_csv, DETECTION_REQUIRED, "detections")
            tracking = self._load_csv(tracking_csv, TRACKING_REQUIRED, "tracking")
            telemetry = self._load_csv(telemetry_csv, TELEMETRY_REQUIRED, "telemetry")
            synced = self._load_csv(synced_csv, SYNC_REQUIRED, "synced")
            alerts = self._load_csv(alerts_csv, ALERT_REQUIRED, "alerts")

            detections = detections[detections["frame_number"] <= max_frames].copy()
            tracking = tracking[tracking["frame_number"] <= max_frames].copy()
            telemetry = telemetry[telemetry["frame_number"] <= max_frames].copy()
            synced = synced[synced["frame_number"] <= max_frames].copy()
            alerts = alerts[alerts["frame_number"] <= max_frames].copy()

            self._validate_sources(
                detections,
                tracking,
                telemetry,
                synced,
                alerts,
                sequence_id,
                max_frames,
                video_meta["fps"],
            )

            temp_handle = tempfile.NamedTemporaryFile(
                prefix=f"{sequence_id}_frame_index_",
                suffix=".sqlite.tmp",
                dir=self.output_dir,
                delete=False,
            )
            temp_path = Path(temp_handle.name)
            temp_handle.close()
            temp_path.unlink(missing_ok=True)

            self._write_database(
                temp_path,
                sequence_id=sequence_id,
                video_path=str(Path(video_path)),
                video_meta=video_meta,
                max_frames=max_frames,
                detections=detections,
                tracking=tracking,
                telemetry=telemetry,
                alerts=alerts,
            )
            validation = self._validate_database(
                temp_path,
                sequence_id=sequence_id,
                max_frames=max_frames,
                fps=video_meta["fps"],
                expected_detections=len(detections),
                expected_tracks=len(tracking),
                expected_telemetry=len(telemetry),
                expected_alerts=len(alerts),
            )
            if validation["errors"]:
                raise RuntimeError("; ".join(validation["errors"]))

            self._publish_database(temp_path, db_path)
            temp_path = None

            elapsed = time.perf_counter() - started
            summary.update(
                {
                    "status": "success",
                    "indexed_frames": max_frames,
                    "frame_rows": validation["frame_rows"],
                    "detection_rows": validation["detection_rows"],
                    "track_rows": validation["track_rows"],
                    "telemetry_rows": validation["telemetry_rows"],
                    "alert_rows": validation["alert_rows"],
                    "validation_errors": 0,
                    "build_seconds": round(elapsed, 4),
                    "database_bytes": db_path.stat().st_size,
                    "database_path": str(db_path),
                    "summary_csv": str(summary_path),
                    "fps": video_meta["fps"],
                    "frame_width": video_meta["width"],
                    "frame_height": video_meta["height"],
                    "video_frames": video_meta["frame_count"],
                    "first_timestamp": frame_timestamp(1, video_meta["fps"]),
                    "last_timestamp": frame_timestamp(max_frames, video_meta["fps"]),
                }
            )
            LOGGER.info(
                "Published frame index %s (%s bytes) in %.4fs",
                db_path,
                summary["database_bytes"],
                elapsed,
            )
        except Exception as exc:
            LOGGER.exception("Frame index build failed")
            summary["error"] = str(exc)
            summary["status"] = "failed"
            summary["build_seconds"] = round(time.perf_counter() - started, 4)
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)
            # Never publish or leave a failed database marked successful.
            if db_path.exists() and summary["status"] != "success":
                # Keep a previously published successful index if this rebuild failed.
                pass
        finally:
            self._write_summary(summary_path, summary)
        return summary

    def _inspect_video(self, video_path: Path, max_frames: int) -> dict[str, Any]:
        """Read reconstructed-video metadata without modifying M1 outputs."""
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")
        capture = cv2.VideoCapture(str(video_path))
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Unable to open video: {video_path}")
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            capture.release()
        if fps <= 0 or width <= 0 or height <= 0 or frame_count <= 0:
            raise RuntimeError("Video metadata is incomplete")
        if max_frames <= 0 or max_frames > frame_count:
            raise ValueError(
                f"max_frames={max_frames} is outside video frame count {frame_count}"
            )
        return {
            "fps": fps,
            "width": width,
            "height": height,
            "frame_count": frame_count,
        }

    def _load_csv(
        self,
        path: str | Path,
        required: set[str],
        label: str,
    ) -> pd.DataFrame:
        """Load a milestone CSV and confirm the required schema."""
        csv_path = Path(path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"{label} CSV not found: {csv_path}")
        frame = pd.read_csv(csv_path)
        _require_columns(frame, required, label)
        if "frame_number" in frame.columns:
            frame["frame_number"] = frame["frame_number"].astype(int)
        return frame

    def _validate_sources(
        self,
        detections: pd.DataFrame,
        tracking: pd.DataFrame,
        telemetry: pd.DataFrame,
        synced: pd.DataFrame,
        alerts: pd.DataFrame,
        sequence_id: str,
        max_frames: int,
        fps: float,
    ) -> None:
        """Validate source coverage, timestamps, and synchronized telemetry."""
        expected_frames = set(range(1, max_frames + 1))
        telemetry_frames = set(telemetry["frame_number"].tolist())
        if telemetry_frames != expected_frames:
            missing = sorted(expected_frames - telemetry_frames)
            extra = sorted(telemetry_frames - expected_frames)
            raise ValueError(
                f"Telemetry frame coverage mismatch; missing={missing} extra={extra}"
            )
        if telemetry["frame_number"].duplicated().any():
            raise ValueError("Telemetry contains duplicate frame numbers")
        if not (telemetry["sequence_id"].astype(str) == sequence_id).all():
            raise ValueError("Telemetry sequence_id does not match the requested sequence")
        if not (telemetry["data_source"].astype(str) == "simulated").all():
            raise ValueError("Telemetry data_source must remain simulated")
        if not telemetry["notes"].astype(str).str.contains("Simulated telemetry").all():
            raise ValueError("Telemetry notes are missing the simulated disclaimer")

        for _, row in telemetry.iterrows():
            expected = frame_timestamp(int(row["frame_number"]), fps)
            if abs(float(row["timestamp"]) - expected) > TIMESTAMP_TOLERANCE:
                raise ValueError(
                    f"Telemetry timestamp mismatch at frame {int(row['frame_number'])}"
                )

        for label, table in (("detections", detections), ("tracking", tracking), ("alerts", alerts)):
            if table.empty:
                continue
            out_of_range = table[
                (table["frame_number"] < 1) | (table["frame_number"] > max_frames)
            ]
            if not out_of_range.empty:
                raise ValueError(f"{label} contains frames outside 1..{max_frames}")

        for _, row in tracking.iterrows():
            expected = frame_timestamp(int(row["frame_number"]), fps)
            if abs(float(row["timestamp"]) - expected) > TIMESTAMP_TOLERANCE:
                raise ValueError(
                    f"Tracking timestamp mismatch at frame {int(row['frame_number'])}"
                )

        if tracking.duplicated(["frame_number", "track_id"]).any():
            raise ValueError("Tracking contains duplicate track IDs on the same frame")

        if len(synced) != len(tracking):
            raise ValueError(
                f"Synced telemetry rows ({len(synced)}) do not match tracking rows ({len(tracking)})"
            )
        synced_keys = set(zip(synced["frame_number"], synced["track_id"].astype(int)))
        track_keys = set(zip(tracking["frame_number"], tracking["track_id"].astype(int)))
        if synced_keys != track_keys:
            raise ValueError("Synced telemetry keys do not match tracking observations")
        if not (synced["data_source"].astype(str) == "simulated").all():
            raise ValueError("Synced telemetry data_source must remain simulated")

        if alerts["alert_id"].duplicated().any():
            raise ValueError("Alert IDs are not unique")
        for _, row in alerts.iterrows():
            expected = frame_timestamp(int(row["frame_number"]), fps)
            if abs(float(row["timestamp"]) - expected) > TIMESTAMP_TOLERANCE:
                raise ValueError(
                    f"Alert timestamp mismatch at frame {int(row['frame_number'])}"
                )
            disclaimer = str(row.get("disclaimer") or "")
            if ALERT_DISCLAIMER_FRAGMENT not in disclaimer.lower() and "simulated" not in disclaimer.lower():
                raise ValueError(f"Alert {row['alert_id']} is missing a simulated disclaimer")

        alert_ids = set(alerts["alert_id"].astype(str))
        for parent in alerts["parent_alert_id"].tolist():
            parent_id = _empty_to_none(parent)
            if parent_id is not None and str(parent_id) not in alert_ids:
                raise ValueError(f"Missing parent alert {parent_id}")

    def _write_database(
        self,
        db_path: Path,
        sequence_id: str,
        video_path: str,
        video_meta: dict[str, Any],
        max_frames: int,
        detections: pd.DataFrame,
        tracking: pd.DataFrame,
        telemetry: pd.DataFrame,
        alerts: pd.DataFrame,
    ) -> None:
        """Create schema and insert indexed records into a temporary database."""
        fps = float(video_meta["fps"])
        detections = detections.sort_values(
            ["frame_number", "class_name", "confidence"],
            ascending=[True, True, False],
            kind="mergesort",
        ).reset_index(drop=True)
        tracking = tracking.sort_values(
            ["frame_number", "track_id"],
            kind="mergesort",
        ).reset_index(drop=True)
        telemetry = telemetry.sort_values(["frame_number"], kind="mergesort")
        alerts = alerts.sort_values(["frame_number", "alert_id"], kind="mergesort")

        detection_counts = detections.groupby("frame_number").size().to_dict()
        track_counts = tracking.groupby("frame_number").size().to_dict()
        alert_counts = alerts.groupby("frame_number").size().to_dict()
        person_frames = set(
            detections.loc[
                detections["class_name"].astype(str).str.lower() == "person",
                "frame_number",
            ].tolist()
        ) | set(
            tracking.loc[
                tracking["class_name"].astype(str).str.lower() == "person",
                "frame_number",
            ].tolist()
        )
        telemetry_frames = set(telemetry["frame_number"].tolist())

        connection = sqlite3.connect(str(db_path))
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(SCHEMA_SQL)
            connection.execute(
                """
                INSERT INTO index_meta (
                    sequence_id, video_path, fps, frame_width, frame_height,
                    indexed_frames, max_frames, built_at, disclaimer
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sequence_id,
                    video_path,
                    fps,
                    int(video_meta["width"]),
                    int(video_meta["height"]),
                    max_frames,
                    max_frames,
                    datetime.now(timezone.utc).isoformat(),
                    TELEMETRY_DISCLAIMER,
                ),
            )

            frame_rows = []
            for frame_number in range(1, max_frames + 1):
                frame_rows.append(
                    (
                        sequence_id,
                        frame_number,
                        frame_timestamp(frame_number, fps),
                        video_path,
                        int(detection_counts.get(frame_number, 0)),
                        int(track_counts.get(frame_number, 0)),
                        int(alert_counts.get(frame_number, 0)),
                        1 if frame_number in person_frames else 0,
                        1 if frame_number in telemetry_frames else 0,
                    )
                )
            connection.executemany(
                """
                INSERT INTO frames (
                    sequence_id, frame_number, timestamp, video_path,
                    detection_count, track_count, alert_count, has_person,
                    telemetry_available
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                frame_rows,
            )

            telemetry_rows = []
            for _, row in telemetry.iterrows():
                frame_number = int(row["frame_number"])
                telemetry_rows.append(
                    (
                        sequence_id,
                        frame_number,
                        frame_timestamp(frame_number, fps),
                        _empty_to_none(row.get("drone_id")),
                        float(row["latitude"]),
                        float(row["longitude"]),
                        float(row["altitude_m"]),
                        float(row["heading_deg"]),
                        float(row["speed_mps"]),
                        float(row["battery_percent"]),
                        _empty_to_none(row.get("flight_status")),
                        str(row["data_source"]),
                        str(row["notes"]),
                    )
                )
            connection.executemany(
                """
                INSERT INTO telemetry (
                    sequence_id, frame_number, timestamp, drone_id, latitude,
                    longitude, altitude_m, heading_deg, speed_mps, battery_percent,
                    flight_status, data_source, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                telemetry_rows,
            )

            detection_rows = []
            frame_counters: dict[int, int] = {}
            for _, row in detections.iterrows():
                frame_number = int(row["frame_number"])
                frame_counters[frame_number] = frame_counters.get(frame_number, 0) + 1
                row_index = frame_counters[frame_number]
                detection_rows.append(
                    (
                        f"{sequence_id}:{frame_number}:{row_index}",
                        sequence_id,
                        frame_number,
                        frame_timestamp(frame_number, fps),
                        int(row["class_id"]),
                        str(row["class_name"]),
                        float(row["confidence"]),
                        float(row["x1"]),
                        float(row["y1"]),
                        float(row["x2"]),
                        float(row["y2"]),
                    )
                )
            connection.executemany(
                """
                INSERT INTO detections (
                    detection_id, sequence_id, frame_number, timestamp, class_id,
                    class_name, confidence, x1, y1, x2, y2
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                detection_rows,
            )

            track_rows = []
            for _, row in tracking.iterrows():
                frame_number = int(row["frame_number"])
                track_id = int(row["track_id"])
                tracker_raw = row.get("tracker_id")
                tracker_id = (
                    int(tracker_raw)
                    if tracker_raw is not None and str(tracker_raw).strip() != ""
                    else track_id
                )
                track_rows.append(
                    (
                        f"{sequence_id}:{frame_number}:{track_id}",
                        sequence_id,
                        frame_number,
                        frame_timestamp(frame_number, fps),
                        track_id,
                        tracker_id,
                        str(row["class_name"]),
                        float(row["confidence"]),
                        float(row["x1"]),
                        float(row["y1"]),
                        float(row["x2"]),
                        float(row["y2"]),
                    )
                )
            connection.executemany(
                """
                INSERT INTO tracks (
                    track_obs_id, sequence_id, frame_number, timestamp, track_id,
                    tracker_id, class_name, confidence, x1, y1, x2, y2
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                track_rows,
            )

            # Insert parent alerts first so the self-referential foreign key can resolve.
            alert_records = alerts.to_dict(orient="records")
            alert_records.sort(
                key=lambda item: (
                    0 if _empty_to_none(item.get("parent_alert_id")) is None else 1,
                    int(item["frame_number"]),
                    str(item["alert_id"]),
                )
            )
            alert_rows = []
            for row in alert_records:
                frame_number = int(row["frame_number"])
                track_value = _empty_to_none(row.get("track_id"))
                alert_rows.append(
                    (
                        str(row["alert_id"]),
                        sequence_id,
                        frame_number,
                        frame_timestamp(frame_number, fps),
                        None if track_value is None else int(float(track_value)),
                        str(row["event_type"]),
                        str(row["severity"]),
                        _empty_to_none(row.get("explanation")),
                        _empty_to_none(row.get("rule_id")),
                        _empty_to_none(row.get("class_name")),
                        _empty_to_none(row.get("zone_id")),
                        float(row["latitude"]),
                        float(row["longitude"]),
                        float(row["altitude_m"]),
                        float(row["heading_deg"]),
                        float(row["speed_mps"]),
                        float(row["battery_percent"]),
                        _empty_to_none(row.get("data_source")),
                        str(row["disclaimer"]),
                        _empty_to_none(row.get("parent_alert_id")),
                    )
                )
            connection.executemany(
                """
                INSERT INTO alerts (
                    alert_id, sequence_id, frame_number, timestamp, track_id,
                    event_type, severity, explanation, rule_id, class_name, zone_id,
                    latitude, longitude, altitude_m, heading_deg, speed_mps,
                    battery_percent, data_source, disclaimer, parent_alert_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                alert_rows,
            )
            connection.commit()
        finally:
            connection.close()

    def _validate_database(
        self,
        db_path: Path,
        sequence_id: str,
        max_frames: int,
        fps: float,
        expected_detections: int,
        expected_tracks: int,
        expected_telemetry: int,
        expected_alerts: int,
    ) -> dict[str, Any]:
        """Validate tables, counts, coverage, timestamps, and foreign keys."""
        errors: list[str] = []
        connection = sqlite3.connect(str(db_path))
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            tables = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            required_tables = {
                "index_meta",
                "frames",
                "detections",
                "tracks",
                "telemetry",
                "alerts",
            }
            missing_tables = sorted(required_tables - tables)
            if missing_tables:
                errors.append(f"missing tables: {missing_tables}")
                return {"errors": errors}

            counts = {
                "frame_rows": connection.execute("SELECT COUNT(*) AS n FROM frames").fetchone()["n"],
                "detection_rows": connection.execute("SELECT COUNT(*) AS n FROM detections").fetchone()["n"],
                "track_rows": connection.execute("SELECT COUNT(*) AS n FROM tracks").fetchone()["n"],
                "telemetry_rows": connection.execute("SELECT COUNT(*) AS n FROM telemetry").fetchone()["n"],
                "alert_rows": connection.execute("SELECT COUNT(*) AS n FROM alerts").fetchone()["n"],
                "meta_rows": connection.execute("SELECT COUNT(*) AS n FROM index_meta").fetchone()["n"],
            }
            if counts["meta_rows"] != 1:
                errors.append(f"index_meta rows={counts['meta_rows']}")
            if counts["frame_rows"] != max_frames:
                errors.append(f"frame rows={counts['frame_rows']} expected={max_frames}")
            if counts["detection_rows"] != expected_detections:
                errors.append(
                    f"detection rows={counts['detection_rows']} expected={expected_detections}"
                )
            if counts["track_rows"] != expected_tracks:
                errors.append(f"track rows={counts['track_rows']} expected={expected_tracks}")
            if counts["telemetry_rows"] != expected_telemetry:
                errors.append(
                    f"telemetry rows={counts['telemetry_rows']} expected={expected_telemetry}"
                )
            if counts["alert_rows"] != expected_alerts:
                errors.append(f"alert rows={counts['alert_rows']} expected={expected_alerts}")

            frame_numbers = [
                int(row["frame_number"])
                for row in connection.execute(
                    "SELECT frame_number FROM frames WHERE sequence_id = ? ORDER BY frame_number",
                    (sequence_id,),
                )
            ]
            if frame_numbers != list(range(1, max_frames + 1)):
                errors.append("frame coverage is not contiguous from 1..max_frames")

            for row in connection.execute(
                "SELECT frame_number, timestamp FROM frames WHERE sequence_id = ?",
                (sequence_id,),
            ):
                expected = frame_timestamp(int(row["frame_number"]), fps)
                if abs(float(row["timestamp"]) - expected) > TIMESTAMP_TOLERANCE:
                    errors.append(f"frame timestamp mismatch at {row['frame_number']}")
                    break

            mismatch_counts = connection.execute(
                """
                SELECT COUNT(*) AS n FROM frames f
                WHERE f.detection_count != (
                    SELECT COUNT(*) FROM detections d
                    WHERE d.sequence_id = f.sequence_id AND d.frame_number = f.frame_number
                )
                OR f.track_count != (
                    SELECT COUNT(*) FROM tracks t
                    WHERE t.sequence_id = f.sequence_id AND t.frame_number = f.frame_number
                )
                OR f.alert_count != (
                    SELECT COUNT(*) FROM alerts a
                    WHERE a.sequence_id = f.sequence_id AND a.frame_number = f.frame_number
                )
                """
            ).fetchone()["n"]
            if mismatch_counts:
                errors.append(f"{mismatch_counts} frames have count mismatches")

            telemetry_missing = connection.execute(
                """
                SELECT COUNT(*) AS n FROM frames f
                LEFT JOIN telemetry t
                  ON t.sequence_id = f.sequence_id AND t.frame_number = f.frame_number
                WHERE t.frame_number IS NULL OR f.telemetry_available != 1
                """
            ).fetchone()["n"]
            if telemetry_missing:
                errors.append(f"{telemetry_missing} frames are missing telemetry")

            orphan_checks = {
                "detections": """
                    SELECT COUNT(*) AS n FROM detections d
                    LEFT JOIN frames f
                      ON f.sequence_id = d.sequence_id AND f.frame_number = d.frame_number
                    WHERE f.frame_number IS NULL
                """,
                "tracks": """
                    SELECT COUNT(*) AS n FROM tracks d
                    LEFT JOIN frames f
                      ON f.sequence_id = d.sequence_id AND f.frame_number = d.frame_number
                    WHERE f.frame_number IS NULL
                """,
                "alerts": """
                    SELECT COUNT(*) AS n FROM alerts d
                    LEFT JOIN frames f
                      ON f.sequence_id = d.sequence_id AND f.frame_number = d.frame_number
                    WHERE f.frame_number IS NULL
                """,
                "telemetry": """
                    SELECT COUNT(*) AS n FROM telemetry d
                    LEFT JOIN frames f
                      ON f.sequence_id = d.sequence_id AND f.frame_number = d.frame_number
                    WHERE f.frame_number IS NULL
                """,
            }
            for label, sql in orphan_checks.items():
                orphans = connection.execute(sql).fetchone()["n"]
                if orphans:
                    errors.append(f"{orphans} {label} rows have no matching frame")

            missing_alert_tracks = connection.execute(
                """
                SELECT COUNT(*) AS n FROM alerts a
                WHERE a.track_id IS NOT NULL
                  AND NOT EXISTS (
                    SELECT 1 FROM tracks t
                    WHERE t.sequence_id = a.sequence_id
                      AND t.frame_number = a.frame_number
                      AND t.track_id = a.track_id
                  )
                """
            ).fetchone()["n"]
            if missing_alert_tracks:
                errors.append(
                    f"{missing_alert_tracks} alerts reference a track missing on that frame"
                )

            missing_parents = connection.execute(
                """
                SELECT COUNT(*) AS n FROM alerts a
                WHERE a.parent_alert_id IS NOT NULL
                  AND NOT EXISTS (
                    SELECT 1 FROM alerts p WHERE p.alert_id = a.parent_alert_id
                  )
                """
            ).fetchone()["n"]
            if missing_parents:
                errors.append(f"{missing_parents} alerts have missing parent IDs")

            simulated = connection.execute(
                """
                SELECT COUNT(*) AS n FROM telemetry
                WHERE data_source != 'simulated'
                   OR notes NOT LIKE '%Simulated telemetry%'
                """
            ).fetchone()["n"]
            if simulated:
                errors.append("telemetry disclaimer or data_source was not preserved")

            alert_disclaimer = connection.execute(
                """
                SELECT COUNT(*) AS n FROM alerts
                WHERE disclaimer NOT LIKE '%simulated%'
                """
            ).fetchone()["n"]
            if alert_disclaimer:
                errors.append("alert simulated disclaimer was not preserved")

            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            if str(integrity).lower() != "ok":
                errors.append(f"integrity_check={integrity}")

            fk_issues = connection.execute("PRAGMA foreign_key_check").fetchall()
            if fk_issues:
                errors.append(f"foreign_key_check failed: {len(fk_issues)} issues")

            unique_detections = connection.execute(
                "SELECT COUNT(DISTINCT detection_id) AS n FROM detections"
            ).fetchone()["n"]
            if unique_detections != counts["detection_rows"]:
                errors.append("detection IDs are not unique")
            unique_tracks = connection.execute(
                "SELECT COUNT(DISTINCT track_obs_id) AS n FROM tracks"
            ).fetchone()["n"]
            if unique_tracks != counts["track_rows"]:
                errors.append("track observation IDs are not unique")

            counts["errors"] = errors
            return counts
        finally:
            connection.close()

    def _publish_database(self, temp_path: Path, final_path: Path) -> None:
        """Replace the published database only after validation has passed."""
        backup_path = final_path.with_suffix(".sqlite.bak")
        if backup_path.exists():
            backup_path.unlink()
        if final_path.exists():
            final_path.replace(backup_path)
        try:
            temp_path.replace(final_path)
        except Exception:
            if backup_path.exists() and not final_path.exists():
                backup_path.replace(final_path)
            raise
        if backup_path.exists():
            backup_path.unlink()

    def _write_summary(self, path: Path, summary: dict[str, Any]) -> None:
        """Write the index summary CSV."""
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            for key, value in summary.items():
                writer.writerow({"metric": key, "value": value})


def _file_sha256(path: Path) -> str:
    """Return the SHA-256 hash of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _milestone_paths(project_root: Path) -> list[Path]:
    """Return M1-M5 source and output files that must remain unchanged."""
    return [
        project_root / "backend" / "video" / "video_reconstructor.py",
        project_root / "backend" / "detection" / "yolo_detector.py",
        project_root / "backend" / "tracking" / "multi_object_tracker.py",
        project_root / "backend" / "telemetry" / "telemetry_simulator.py",
        project_root / "backend" / "telemetry" / "telemetry_synchronizer.py",
        project_root / "backend" / "alerts" / "rules.py",
        project_root / "backend" / "alerts" / "alert_engine.py",
        project_root / "outputs" / "videos" / "uav0000086_00000_v.mp4",
        project_root / "outputs" / "videos" / "reconstruction_manifest.csv",
        project_root / "outputs" / "detections" / "uav0000086_00000_v_detections.csv",
        project_root / "outputs" / "detections" / "uav0000086_00000_v_summary.csv",
        project_root / "outputs" / "detections" / "uav0000086_00000_v_sample100.mp4",
        project_root / "outputs" / "tracking" / "uav0000086_00000_v_tracking.csv",
        project_root / "outputs" / "tracking" / "uav0000086_00000_v_tracking_summary.csv",
        project_root / "outputs" / "tracking" / "uav0000086_00000_v_sample100_tracking.mp4",
        project_root / "outputs" / "telemetry" / "uav0000086_00000_v_telemetry.csv",
        project_root / "outputs" / "telemetry" / "uav0000086_00000_v_telemetry_summary.csv",
        project_root / "outputs" / "telemetry" / "uav0000086_00000_v_synced_frames.csv",
        project_root / "outputs" / "alerts" / "uav0000086_00000_v_alerts.csv",
        project_root / "outputs" / "alerts" / "uav0000086_00000_v_alert_summary.csv",
    ]


def run_self_tests(db_path: Path, project_root: Path) -> dict[str, Any]:
    """Run query, integrity, missing-input, and determinism tests."""
    results: dict[str, Any] = {}
    engine = FrameQueryEngine(db_path)

    person = engine.search_by_class("person")
    car = engine.search_by_class("car")
    bicycle = engine.search_by_class("bicycle")
    bus = engine.search_by_class("bus")
    truck = engine.search_by_class("truck")
    track_one = engine.search_by_track_id(1)
    unknown_track = engine.search_by_track_id(9999)
    frame_73 = engine.get_frame(73)
    missing_frame = engine.get_frame(101)
    time_range = engine.search_by_time_range(3.0, 4.125)
    telemetry = engine.get_telemetry(73)
    alerts_73 = engine.get_alerts(frame_number=73)
    alerts_range = engine.get_alerts(start_ts=3.0, end_ts=4.125)

    results["class_person_detections"] = person["detection_count"] == 1542
    results["class_person_tracks"] = person["track_count"] == 1433
    results["class_car_empty"] = car["detection_count"] == 0 and car["track_count"] == 0
    results["class_bicycle_empty"] = bicycle["detection_count"] == 0
    results["class_bus_empty"] = bus["detection_count"] == 0
    results["class_truck_empty"] = truck["detection_count"] == 0
    results["track_1_observations"] = track_one["observation_count"] == 100
    results["unknown_track_empty"] = unknown_track["observation_count"] == 0
    results["frame_73_found"] = bool(frame_73["found"])
    results["frame_73_alerts"] = len(frame_73["alerts"]) == 6
    results["frame_73_alert_severity"] = all(
        alert["severity"] == "MEDIUM" and alert["event_type"] == "LOITERING"
        for alert in frame_73["alerts"]
    )
    results["frame_73_telemetry"] = (
        frame_73["telemetry"] is not None
        and frame_73["telemetry"]["data_source"] == "simulated"
        and "Simulated telemetry" in str(frame_73["telemetry"]["notes"])
    )
    results["missing_frame_empty"] = missing_frame["found"] is False
    results["time_range_frames"] = time_range["frame_count"] == 28
    results["time_range_first_last"] = (
        time_range["frames"][0]["frame_number"] == 73
        and time_range["frames"][-1]["frame_number"] == 100
    )
    results["time_range_alerts"] = time_range["alert_count"] == 15
    results["get_telemetry_73"] = telemetry["found"] is True
    results["get_alerts_73"] = alerts_73["alert_count"] == 6
    results["get_alerts_range"] = alerts_range["alert_count"] == 15

    connection = sqlite3.connect(str(db_path))
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        fk_issues = connection.execute("PRAGMA foreign_key_check").fetchall()
        results["integrity_ok"] = str(integrity).lower() == "ok"
        results["foreign_keys_ok"] = len(fk_issues) == 0
        info_alert = connection.execute(
            "SELECT track_id, event_type FROM alerts WHERE frame_number = 1"
        ).fetchone()
        results["drone_level_alert"] = (
            info_alert is not None
            and info_alert[0] is None
            and info_alert[1] == "SIMULATED_TELEMETRY_CONTEXT"
        )
    finally:
        connection.close()

    # Failed rebuild must not publish a successful partial database.
    fail_dir = Path(tempfile.mkdtemp(prefix="dg_m6_fail_"))
    fail_indexer = FrameIndexer(output_dir=fail_dir)
    fail_summary = fail_indexer.run(
        video_path=project_root / "outputs" / "videos" / "uav0000086_00000_v.mp4",
        detections_csv=fail_dir / "missing_detections.csv",
        tracking_csv=project_root / "outputs" / "tracking" / "uav0000086_00000_v_tracking.csv",
        telemetry_csv=project_root / "outputs" / "telemetry" / "uav0000086_00000_v_telemetry.csv",
        synced_csv=project_root / "outputs" / "telemetry" / "uav0000086_00000_v_synced_frames.csv",
        alerts_csv=project_root / "outputs" / "alerts" / "uav0000086_00000_v_alerts.csv",
    )
    published = list(fail_dir.glob("*.sqlite"))
    temps = list(fail_dir.glob("*.tmp"))
    results["failed_build_status"] = fail_summary["status"] == "failed"
    results["failed_build_no_db"] = len(published) == 0
    results["failed_build_no_temp"] = len(temps) == 0

    # Rebuild twice and confirm deterministic record IDs.
    rebuild_dir = Path(tempfile.mkdtemp(prefix="dg_m6_rebuild_"))
    rebuild_indexer = FrameIndexer(output_dir=rebuild_dir)
    kwargs = dict(
        video_path=project_root / "outputs" / "videos" / "uav0000086_00000_v.mp4",
        detections_csv=project_root / "outputs" / "detections" / "uav0000086_00000_v_detections.csv",
        tracking_csv=project_root / "outputs" / "tracking" / "uav0000086_00000_v_tracking.csv",
        telemetry_csv=project_root / "outputs" / "telemetry" / "uav0000086_00000_v_telemetry.csv",
        synced_csv=project_root / "outputs" / "telemetry" / "uav0000086_00000_v_synced_frames.csv",
        alerts_csv=project_root / "outputs" / "alerts" / "uav0000086_00000_v_alerts.csv",
    )
    first = rebuild_indexer.run(**kwargs)
    first_ids = _collect_ids(rebuild_dir / "uav0000086_00000_v_frame_index.sqlite")
    second = rebuild_indexer.run(**kwargs)
    second_ids = _collect_ids(rebuild_dir / "uav0000086_00000_v_frame_index.sqlite")
    results["rebuild_success"] = first["status"] == "success" and second["status"] == "success"
    results["deterministic_ids"] = first_ids == second_ids

    results["all_passed"] = all(bool(value) for value in results.values())
    return results


def _collect_ids(db_path: Path) -> dict[str, list[str]]:
    """Collect deterministic IDs from a published index."""
    connection = sqlite3.connect(str(db_path))
    try:
        detections = [
            row[0]
            for row in connection.execute(
                "SELECT detection_id FROM detections ORDER BY detection_id"
            )
        ]
        tracks = [
            row[0]
            for row in connection.execute(
                "SELECT track_obs_id FROM tracks ORDER BY track_obs_id"
            )
        ]
        alerts = [
            row[0]
            for row in connection.execute("SELECT alert_id FROM alerts ORDER BY alert_id")
        ]
        return {"detections": detections, "tracks": tracks, "alerts": alerts}
    finally:
        connection.close()


def _configure_logging() -> None:
    """Configure console logging for the frame indexer."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the M6 index build."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="DroneGuard AI searchable frame indexer",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=project_root / "outputs" / "videos" / "uav0000086_00000_v.mp4",
    )
    parser.add_argument(
        "--detections-csv",
        type=Path,
        default=project_root / "outputs" / "detections" / "uav0000086_00000_v_detections.csv",
    )
    parser.add_argument(
        "--tracking-csv",
        type=Path,
        default=project_root / "outputs" / "tracking" / "uav0000086_00000_v_tracking.csv",
    )
    parser.add_argument(
        "--telemetry-csv",
        type=Path,
        default=project_root / "outputs" / "telemetry" / "uav0000086_00000_v_telemetry.csv",
    )
    parser.add_argument(
        "--synced-csv",
        type=Path,
        default=project_root / "outputs" / "telemetry" / "uav0000086_00000_v_synced_frames.csv",
    )
    parser.add_argument(
        "--alerts-csv",
        type=Path,
        default=project_root / "outputs" / "alerts" / "uav0000086_00000_v_alerts.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "index",
    )
    parser.add_argument("--sequence-id", default="uav0000086_00000_v")
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run query, integrity, and failure-path tests after the build.",
    )
    return parser.parse_args()


def main() -> None:
    """Build the primary 100-frame index and optionally run tests."""
    _configure_logging()
    args = _parse_args()
    project_root = Path(__file__).resolve().parents[2]
    before_hashes = {
        str(path): _file_sha256(path) for path in _milestone_paths(project_root)
    }
    indexer = FrameIndexer(output_dir=args.output_dir)
    summary = indexer.run(
        video_path=args.video,
        detections_csv=args.detections_csv,
        tracking_csv=args.tracking_csv,
        telemetry_csv=args.telemetry_csv,
        synced_csv=args.synced_csv,
        alerts_csv=args.alerts_csv,
        sequence_id=args.sequence_id,
        max_frames=args.max_frames,
    )
    after_hashes = {
        str(path): _file_sha256(path) for path in _milestone_paths(project_root)
    }
    hashes_unchanged = before_hashes == after_hashes
    LOGGER.info("M1-M5 hashes unchanged: %s", hashes_unchanged)
    if args.test:
        if summary.get("status") != "success":
            raise SystemExit(1)
        db_path = Path(summary["database_path"])
        test_results = run_self_tests(db_path, project_root)
        test_results["m1_m5_hashes_unchanged"] = hashes_unchanged
        test_results["all_passed"] = bool(test_results.get("all_passed")) and hashes_unchanged
        LOGGER.info("Self-test results: %s", test_results)
        if not test_results.get("all_passed"):
            raise SystemExit(1)
    if summary.get("status") != "success" or not hashes_unchanged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
