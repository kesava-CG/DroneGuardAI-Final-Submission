"""Structured SQLite query interface for the DroneGuard AI frame index."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger("droneguard.index")

ALLOWED_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


class FrameQueryEngine:
    """Run frame, class, track, time, alert, and telemetry queries."""

    def __init__(self, db_path: str | Path) -> None:
        """Open an existing frame-index database.

        Args:
            db_path: Path to a validated SQLite index.
        """
        self.db_path = Path(db_path)
        if not self.db_path.is_file():
            raise FileNotFoundError(f"Frame index not found: {self.db_path}")

    def _connect(self) -> sqlite3.Connection:
        """Open a read-only SQLite connection with row dictionaries."""
        uri = self.db_path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _sequence_id(self, connection: sqlite3.Connection, sequence_id: str | None) -> str:
        """Resolve the sequence ID from the argument or index metadata."""
        if sequence_id:
            return sequence_id
        row = connection.execute("SELECT sequence_id FROM index_meta LIMIT 1").fetchone()
        if row is None:
            raise RuntimeError("index_meta is empty")
        return str(row["sequence_id"])

    @staticmethod
    def _rows(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
        """Convert SQLite rows to plain dictionaries."""
        return [dict(row) for row in cursor.fetchall()]

    def get_frame(
        self,
        frame_number: int,
        sequence_id: str | None = None,
    ) -> dict[str, Any]:
        """Return one frame with detections, tracks, telemetry, and alerts."""
        with self._connect() as connection:
            seq = self._sequence_id(connection, sequence_id)
            frame = connection.execute(
                """
                SELECT * FROM frames
                WHERE sequence_id = ? AND frame_number = ?
                """,
                (seq, int(frame_number)),
            ).fetchone()
            if frame is None:
                return {
                    "sequence_id": seq,
                    "frame_number": int(frame_number),
                    "found": False,
                    "frame": None,
                    "detections": [],
                    "tracks": [],
                    "telemetry": None,
                    "alerts": [],
                }
            detections = self._rows(
                connection.execute(
                    """
                    SELECT * FROM detections
                    WHERE sequence_id = ? AND frame_number = ?
                    ORDER BY detection_id
                    """,
                    (seq, int(frame_number)),
                )
            )
            tracks = self._rows(
                connection.execute(
                    """
                    SELECT * FROM tracks
                    WHERE sequence_id = ? AND frame_number = ?
                    ORDER BY track_id
                    """,
                    (seq, int(frame_number)),
                )
            )
            telemetry = connection.execute(
                """
                SELECT * FROM telemetry
                WHERE sequence_id = ? AND frame_number = ?
                """,
                (seq, int(frame_number)),
            ).fetchone()
            alerts = self._rows(
                connection.execute(
                    """
                    SELECT * FROM alerts
                    WHERE sequence_id = ? AND frame_number = ?
                    ORDER BY alert_id
                    """,
                    (seq, int(frame_number)),
                )
            )
            return {
                "sequence_id": seq,
                "frame_number": int(frame_number),
                "found": True,
                "frame": dict(frame),
                "detections": detections,
                "tracks": tracks,
                "telemetry": dict(telemetry) if telemetry is not None else None,
                "alerts": alerts,
            }

    def search_by_class(
        self,
        class_name: str,
        sequence_id: str | None = None,
    ) -> dict[str, Any]:
        """Search detections and tracks by class name, keeping the sources separate."""
        normalized = str(class_name).strip().lower()
        with self._connect() as connection:
            seq = self._sequence_id(connection, sequence_id)
            detections = self._rows(
                connection.execute(
                    """
                    SELECT * FROM detections
                    WHERE sequence_id = ? AND LOWER(class_name) = ?
                    ORDER BY frame_number, detection_id
                    """,
                    (seq, normalized),
                )
            )
            tracks = self._rows(
                connection.execute(
                    """
                    SELECT * FROM tracks
                    WHERE sequence_id = ? AND LOWER(class_name) = ?
                    ORDER BY frame_number, track_id
                    """,
                    (seq, normalized),
                )
            )
            return {
                "sequence_id": seq,
                "class_name": normalized,
                "detection_count": len(detections),
                "track_count": len(tracks),
                "detections": detections,
                "tracks": tracks,
            }

    def search_by_track_id(
        self,
        track_id: int,
        sequence_id: str | None = None,
    ) -> dict[str, Any]:
        """Return every tracked observation and related alert for one track ID."""
        with self._connect() as connection:
            seq = self._sequence_id(connection, sequence_id)
            tracks = self._rows(
                connection.execute(
                    """
                    SELECT * FROM tracks
                    WHERE sequence_id = ? AND track_id = ?
                    ORDER BY frame_number
                    """,
                    (seq, int(track_id)),
                )
            )
            alerts = self._rows(
                connection.execute(
                    """
                    SELECT * FROM alerts
                    WHERE sequence_id = ? AND track_id = ?
                    ORDER BY frame_number, alert_id
                    """,
                    (seq, int(track_id)),
                )
            )
            return {
                "sequence_id": seq,
                "track_id": int(track_id),
                "observation_count": len(tracks),
                "alert_count": len(alerts),
                "tracks": tracks,
                "alerts": alerts,
            }

    def search_by_time_range(
        self,
        start_ts: float,
        end_ts: float,
        sequence_id: str | None = None,
    ) -> dict[str, Any]:
        """Return frames and related records in an inclusive timestamp range."""
        if float(end_ts) < float(start_ts):
            raise ValueError("end_ts must be greater than or equal to start_ts")
        with self._connect() as connection:
            seq = self._sequence_id(connection, sequence_id)
            frames = self._rows(
                connection.execute(
                    """
                    SELECT * FROM frames
                    WHERE sequence_id = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY frame_number
                    """,
                    (seq, float(start_ts), float(end_ts)),
                )
            )
            detections = self._rows(
                connection.execute(
                    """
                    SELECT * FROM detections
                    WHERE sequence_id = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY frame_number, detection_id
                    """,
                    (seq, float(start_ts), float(end_ts)),
                )
            )
            tracks = self._rows(
                connection.execute(
                    """
                    SELECT * FROM tracks
                    WHERE sequence_id = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY frame_number, track_id
                    """,
                    (seq, float(start_ts), float(end_ts)),
                )
            )
            alerts = self._rows(
                connection.execute(
                    """
                    SELECT * FROM alerts
                    WHERE sequence_id = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY frame_number, alert_id
                    """,
                    (seq, float(start_ts), float(end_ts)),
                )
            )
            telemetry = self._rows(
                connection.execute(
                    """
                    SELECT * FROM telemetry
                    WHERE sequence_id = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY frame_number
                    """,
                    (seq, float(start_ts), float(end_ts)),
                )
            )
            return {
                "sequence_id": seq,
                "start_ts": float(start_ts),
                "end_ts": float(end_ts),
                "frame_count": len(frames),
                "detection_count": len(detections),
                "track_count": len(tracks),
                "alert_count": len(alerts),
                "telemetry_count": len(telemetry),
                "frames": frames,
                "detections": detections,
                "tracks": tracks,
                "alerts": alerts,
                "telemetry": telemetry,
            }

    def get_alerts(
        self,
        frame_number: int | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        sequence_id: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve alerts for one frame or an inclusive time range."""
        with self._connect() as connection:
            seq = self._sequence_id(connection, sequence_id)
            if frame_number is not None:
                alerts = self._rows(
                    connection.execute(
                        """
                        SELECT * FROM alerts
                        WHERE sequence_id = ? AND frame_number = ?
                        ORDER BY alert_id
                        """,
                        (seq, int(frame_number)),
                    )
                )
            elif start_ts is not None and end_ts is not None:
                alerts = self._rows(
                    connection.execute(
                        """
                        SELECT * FROM alerts
                        WHERE sequence_id = ? AND timestamp >= ? AND timestamp <= ?
                        ORDER BY frame_number, alert_id
                        """,
                        (seq, float(start_ts), float(end_ts)),
                    )
                )
            else:
                alerts = self._rows(
                    connection.execute(
                        """
                        SELECT * FROM alerts
                        WHERE sequence_id = ?
                        ORDER BY frame_number, alert_id
                        """,
                        (seq,),
                    )
                )
            return {
                "sequence_id": seq,
                "frame_number": frame_number,
                "start_ts": start_ts,
                "end_ts": end_ts,
                "alert_count": len(alerts),
                "alerts": alerts,
            }

    def get_telemetry(
        self,
        frame_number: int,
        sequence_id: str | None = None,
    ) -> dict[str, Any]:
        """Return simulated telemetry context for one frame."""
        with self._connect() as connection:
            seq = self._sequence_id(connection, sequence_id)
            row = connection.execute(
                """
                SELECT * FROM telemetry
                WHERE sequence_id = ? AND frame_number = ?
                """,
                (seq, int(frame_number)),
            ).fetchone()
            return {
                "sequence_id": seq,
                "frame_number": int(frame_number),
                "found": row is not None,
                "telemetry": dict(row) if row is not None else None,
            }


def _print_payload(payload: dict[str, Any], compact: bool) -> None:
    """Print a query result as compact counts or full JSON."""
    if compact:
        summary = {
            key: value
            for key, value in payload.items()
            if not isinstance(value, (list, dict))
        }
        if "frame" in payload:
            summary["detection_count"] = len(payload.get("detections") or [])
            summary["track_count"] = len(payload.get("tracks") or [])
            summary["alert_count"] = len(payload.get("alerts") or [])
            summary["telemetry_found"] = payload.get("telemetry") is not None
            frame = payload.get("frame") or {}
            summary["timestamp"] = frame.get("timestamp")
        if payload.get("telemetry") and "data_source" in (payload.get("telemetry") or {}):
            summary["data_source"] = payload["telemetry"]["data_source"]
            summary["notes"] = payload["telemetry"].get("notes")
        print(json.dumps(summary, indent=2))
        return
    print(json.dumps(payload, indent=2, default=str))


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for frame-index queries."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Query the DroneGuard AI searchable frame index",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=project_root
        / "outputs"
        / "index"
        / "uav0000086_00000_v_frame_index.sqlite",
    )
    parser.add_argument("--sequence-id", default=None)
    parser.add_argument("--class", dest="class_name", default=None)
    parser.add_argument("--track-id", type=int, default=None)
    parser.add_argument("--frame", type=int, default=None)
    parser.add_argument("--start", type=float, default=None)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--alerts", action="store_true")
    parser.add_argument("--telemetry", action="store_true")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Print full JSON records instead of compact counts.",
    )
    return parser.parse_args()


def main() -> None:
    """Run one CLI query against the frame index."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    engine = FrameQueryEngine(args.db)
    started = time.perf_counter()
    if args.class_name:
        payload = engine.search_by_class(args.class_name, args.sequence_id)
    elif args.track_id is not None:
        payload = engine.search_by_track_id(args.track_id, args.sequence_id)
    elif args.frame is not None and args.telemetry and not args.alerts:
        payload = engine.get_telemetry(args.frame, args.sequence_id)
    elif args.alerts and args.frame is None and args.start is None:
        payload = engine.get_alerts(sequence_id=args.sequence_id)
    elif args.alerts and args.frame is not None:
        payload = engine.get_alerts(frame_number=args.frame, sequence_id=args.sequence_id)
    elif args.alerts and args.start is not None and args.end is not None:
        payload = engine.get_alerts(
            start_ts=args.start,
            end_ts=args.end,
            sequence_id=args.sequence_id,
        )
    elif args.frame is not None:
        payload = engine.get_frame(args.frame, args.sequence_id)
    elif args.start is not None and args.end is not None:
        payload = engine.search_by_time_range(args.start, args.end, args.sequence_id)
    else:
        raise SystemExit(
            "Specify --class, --track-id, --frame, --alerts, or --start/--end."
        )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    payload["query_ms"] = round(elapsed_ms, 3)
    _print_payload(payload, compact=not args.full)
    LOGGER.info("Query completed in %.3f ms", elapsed_ms)


if __name__ == "__main__":
    if str(Path(__file__).resolve().parents[2]) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
