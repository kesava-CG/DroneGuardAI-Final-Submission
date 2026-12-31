"""Synchronize simulated telemetry with M3 tracking observations."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.telemetry.telemetry_simulator import DISCLAIMER


LOGGER = logging.getLogger("droneguard.telemetry")

SYNC_FIELDS = [
    "frame_number",
    "timestamp",
    "track_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "latitude",
    "longitude",
    "altitude_m",
    "heading_deg",
    "speed_mps",
    "battery_percent",
    "flight_status",
    "data_source",
    "notes",
]


class TelemetrySynchronizer:
    """Join tracking observations to simulated telemetry by frame and timestamp."""

    def __init__(self, output_dir: str | Path | None = None) -> None:
        """Initialize the synchronizer.

        Args:
            output_dir: Directory for synchronized CSV output.
        """
        self.project_root = Path(__file__).resolve().parents[2]
        self.output_dir = Path(
            output_dir or (self.project_root / "outputs" / "telemetry")
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def synchronize(
        self,
        telemetry_csv: str | Path,
        tracking_csv: str | Path,
        timestamp_tolerance: float = 1e-4,
    ) -> dict[str, Any]:
        """Join tracking rows to telemetry and write the synchronized CSV.

        Args:
            telemetry_csv: Simulated telemetry CSV from M4.
            tracking_csv: Tracking CSV from M3.
            timestamp_tolerance: Allowed timestamp difference in seconds.

        Returns:
            Synchronization summary dictionary.
        """
        telemetry_csv = Path(telemetry_csv)
        tracking_csv = Path(tracking_csv)
        sequence_id = telemetry_csv.stem.replace("_telemetry", "")
        synced_csv = self.output_dir / f"{sequence_id}_synced_frames.csv"

        summary: dict[str, Any] = {
            "status": "failed",
            "telemetry_csv": str(telemetry_csv),
            "tracking_csv": str(tracking_csv),
            "synced_csv": str(synced_csv),
            "telemetry_rows": 0,
            "tracking_rows": 0,
            "joined_rows": 0,
            "unmatched_tracking_rows": 0,
            "duplicate_telemetry_frames": 0,
            "timestamp_mismatches": 0,
            "error": "",
        }

        if not telemetry_csv.exists():
            summary["error"] = f"Telemetry CSV not found: {telemetry_csv}"
            LOGGER.error(summary["error"])
            return summary
        if not tracking_csv.exists():
            summary["error"] = f"Tracking CSV not found: {tracking_csv}"
            LOGGER.error(summary["error"])
            return summary

        try:
            telemetry = pd.read_csv(telemetry_csv)
            tracking = pd.read_csv(tracking_csv)
        except Exception as exc:
            summary["error"] = f"Failed to read input CSV files: {exc}"
            LOGGER.exception(summary["error"])
            return summary

        summary["telemetry_rows"] = int(len(telemetry))
        summary["tracking_rows"] = int(len(tracking))

        required_telemetry = {"frame_number", "timestamp", "data_source"}
        required_tracking = {"frame_number", "timestamp", "track_id"}
        missing_telemetry = required_telemetry - set(telemetry.columns)
        missing_tracking = required_tracking - set(tracking.columns)
        if missing_telemetry or missing_tracking:
            summary["error"] = (
                f"Missing columns. telemetry={sorted(missing_telemetry)} "
                f"tracking={sorted(missing_tracking)}"
            )
            LOGGER.error(summary["error"])
            return summary

        duplicate_frames = int(telemetry["frame_number"].duplicated().sum())
        summary["duplicate_telemetry_frames"] = duplicate_frames
        if duplicate_frames:
            summary["error"] = "Telemetry contains duplicate frame_number values."
            LOGGER.error(summary["error"])
            return summary

        if not (telemetry["data_source"] == "simulated").all():
            summary["error"] = "Telemetry contains non-simulated data_source values."
            LOGGER.error(summary["error"])
            return summary

        telemetry_lookup = telemetry.set_index("frame_number", drop=False)
        joined_rows: list[dict[str, Any]] = []
        unmatched = 0
        timestamp_mismatches = 0

        for record in tracking.to_dict(orient="records"):
            frame_number = int(record["frame_number"])
            tracking_timestamp = float(record["timestamp"])

            if frame_number not in telemetry_lookup.index:
                unmatched += 1
                continue

            telemetry_row = telemetry_lookup.loc[frame_number]
            if isinstance(telemetry_row, pd.DataFrame):
                unmatched += 1
                continue

            telemetry_timestamp = float(telemetry_row["timestamp"])
            if abs(telemetry_timestamp - tracking_timestamp) > timestamp_tolerance:
                timestamp_mismatches += 1
                continue

            joined_rows.append(
                {
                    "frame_number": frame_number,
                    "timestamp": tracking_timestamp,
                    "track_id": int(record["track_id"]),
                    "class_name": record["class_name"],
                    "confidence": record["confidence"],
                    "x1": record["x1"],
                    "y1": record["y1"],
                    "x2": record["x2"],
                    "y2": record["y2"],
                    "latitude": telemetry_row["latitude"],
                    "longitude": telemetry_row["longitude"],
                    "altitude_m": telemetry_row["altitude_m"],
                    "heading_deg": telemetry_row["heading_deg"],
                    "speed_mps": telemetry_row["speed_mps"],
                    "battery_percent": telemetry_row["battery_percent"],
                    "flight_status": telemetry_row["flight_status"],
                    "data_source": telemetry_row["data_source"],
                    "notes": telemetry_row.get("notes", DISCLAIMER),
                }
            )

        summary["joined_rows"] = len(joined_rows)
        summary["unmatched_tracking_rows"] = unmatched
        summary["timestamp_mismatches"] = timestamp_mismatches

        self._write_synced(synced_csv, joined_rows)

        if unmatched or timestamp_mismatches or len(joined_rows) != len(tracking):
            summary["status"] = "failed"
            summary["error"] = (
                "Tracking-to-telemetry join failed: "
                f"joined={len(joined_rows)} tracking={len(tracking)} "
                f"unmatched={unmatched} timestamp_mismatches={timestamp_mismatches}"
            )
            LOGGER.error(summary["error"])
            return summary

        summary["status"] = "success"
        LOGGER.info(
            "Synchronized %s tracking observations to telemetry.",
            summary["joined_rows"],
        )
        LOGGER.info(DISCLAIMER)
        return summary

    def _write_synced(
        self,
        synced_csv: Path,
        rows: list[dict[str, Any]],
    ) -> None:
        """Write synchronized tracking and telemetry rows to CSV."""
        synced_csv.parent.mkdir(parents=True, exist_ok=True)
        with synced_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=SYNC_FIELDS)
            writer.writeheader()
            writer.writerows(rows)


def _configure_logging() -> None:
    """Configure console logging for telemetry synchronization."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for telemetry synchronization."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="DroneGuard AI telemetry synchronizer",
    )
    parser.add_argument(
        "--telemetry-csv",
        type=Path,
        default=project_root
        / "outputs"
        / "telemetry"
        / "uav0000086_00000_v_telemetry.csv",
    )
    parser.add_argument(
        "--tracking-csv",
        type=Path,
        default=project_root
        / "outputs"
        / "tracking"
        / "uav0000086_00000_v_tracking.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "telemetry",
    )
    return parser.parse_args()


def main() -> None:
    """Synchronize existing telemetry and tracking CSV files."""
    _configure_logging()
    args = _parse_args()
    synchronizer = TelemetrySynchronizer(output_dir=args.output_dir)
    synchronizer.synchronize(args.telemetry_csv, args.tracking_csv)


if __name__ == "__main__":
    main()
