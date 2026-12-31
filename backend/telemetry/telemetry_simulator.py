"""Seeded drone telemetry simulator synchronized to reconstructed video frames."""

from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


LOGGER = logging.getLogger("droneguard.telemetry")

DISCLAIMER = (
    "Simulated telemetry for pipeline testing only. "
    "These values do not represent actual VisDrone flight measurements, "
    "GPS logs, or real drone sensor data."
)

TELEMETRY_FIELDS = [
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
    "gps_satellites",
    "data_source",
    "simulation_id",
    "notes",
]

SUMMARY_FIELDS = ["metric", "value"]

# Fictional site origin used only for simulation. Not a VisDrone capture location.
FICTIONAL_ORIGIN_LAT = 12.000000
FICTIONAL_ORIGIN_LON = 77.000000
METERS_PER_DEG_LAT = 111_320.0


class TelemetrySimulator:
    """Generate deterministic simulated telemetry aligned to video timestamps."""

    def __init__(
        self,
        output_dir: str | Path | None = None,
        max_frames: int | None = 100,
        seed: int = 42,
        drone_id: str = "droneguard-sim-01",
        origin_lat: float = FICTIONAL_ORIGIN_LAT,
        origin_lon: float = FICTIONAL_ORIGIN_LON,
        start_altitude_m: float = 30.0,
        start_battery_percent: float = 96.0,
    ) -> None:
        """Initialize the simulator.

        Args:
            output_dir: Directory for telemetry CSV outputs.
            max_frames: Optional frame limit. ``None`` uses the full video.
            seed: Fixed RNG seed for reproducibility.
            drone_id: Simulated drone identifier.
            origin_lat: Fictional starting latitude.
            origin_lon: Fictional starting longitude.
            start_altitude_m: Simulated starting altitude in meters.
            start_battery_percent: Simulated starting battery percentage.
        """
        if max_frames is not None and max_frames <= 0:
            raise ValueError("max_frames must be greater than 0 when provided.")
        if not -90.0 <= origin_lat <= 90.0:
            raise ValueError("origin_lat must be between -90 and 90.")
        if not -180.0 <= origin_lon <= 180.0:
            raise ValueError("origin_lon must be between -180 and 180.")
        if start_altitude_m < 0:
            raise ValueError("start_altitude_m must be non-negative.")
        if not 0.0 <= start_battery_percent <= 100.0:
            raise ValueError("start_battery_percent must be between 0 and 100.")

        self.project_root = Path(__file__).resolve().parents[2]
        self.output_dir = Path(
            output_dir or (self.project_root / "outputs" / "telemetry")
        )
        self.max_frames = max_frames
        self.seed = int(seed)
        self.drone_id = drone_id
        self.origin_lat = float(origin_lat)
        self.origin_lon = float(origin_lon)
        self.start_altitude_m = float(start_altitude_m)
        self.start_battery_percent = float(start_battery_percent)
        self.simulation_id = f"sim-seed-{self.seed}"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(self, video_path: str | Path) -> dict[str, Any]:
        """Generate telemetry for a reconstructed video and write CSV outputs.

        Args:
            video_path: Path to the reconstructed source video.

        Returns:
            Summary dictionary with generation metrics and output paths.
        """
        video_path = Path(video_path)
        summary = self._empty_summary(video_path)

        if not video_path.exists():
            summary["status"] = "failed"
            summary["error"] = f"Video not found: {video_path}"
            LOGGER.error(summary["error"])
            self._write_summary(summary)
            return summary

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            summary["status"] = "failed"
            summary["error"] = f"OpenCV could not open video: {video_path}"
            LOGGER.error(summary["error"])
            self._write_summary(summary)
            return summary

        try:
            source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 24.0)
            if source_fps <= 0:
                source_fps = 24.0
            source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            capture.release()

        frame_limit = source_frames
        if self.max_frames is not None:
            frame_limit = min(source_frames, self.max_frames) if source_frames else self.max_frames

        if frame_limit <= 0:
            summary["status"] = "failed"
            summary["error"] = "No frames available for telemetry generation."
            LOGGER.error(summary["error"])
            self._write_summary(summary)
            return summary

        sequence_id = video_path.stem
        telemetry_csv = self.output_dir / f"{sequence_id}_telemetry.csv"
        summary_csv = self.output_dir / f"{sequence_id}_telemetry_summary.csv"
        summary["source_fps"] = round(source_fps, 3)
        summary["source_frames"] = source_frames
        summary["telemetry_csv"] = str(telemetry_csv)
        summary["summary_csv"] = str(summary_csv)

        LOGGER.info(
            "Generating simulated telemetry for %s (%s frames, fps=%.3f, seed=%s)",
            video_path.name,
            frame_limit,
            source_fps,
            self.seed,
        )
        LOGGER.info(DISCLAIMER)

        records = self._simulate_records(
            sequence_id=sequence_id,
            frame_limit=frame_limit,
            source_fps=source_fps,
        )
        range_errors = self.validate_records(records)

        self._write_telemetry(telemetry_csv, records)

        summary["frames_generated"] = len(records)
        summary["range_errors"] = len(range_errors)
        summary["first_timestamp"] = records[0]["timestamp"] if records else ""
        summary["last_timestamp"] = records[-1]["timestamp"] if records else ""
        summary["min_latitude"] = min(row["latitude"] for row in records)
        summary["max_latitude"] = max(row["latitude"] for row in records)
        summary["min_longitude"] = min(row["longitude"] for row in records)
        summary["max_longitude"] = max(row["longitude"] for row in records)
        summary["min_heading_deg"] = min(row["heading_deg"] for row in records)
        summary["max_heading_deg"] = max(row["heading_deg"] for row in records)
        summary["min_altitude_m"] = min(row["altitude_m"] for row in records)
        summary["max_altitude_m"] = max(row["altitude_m"] for row in records)
        summary["min_speed_mps"] = min(row["speed_mps"] for row in records)
        summary["max_speed_mps"] = max(row["speed_mps"] for row in records)
        summary["min_battery_percent"] = min(row["battery_percent"] for row in records)
        summary["max_battery_percent"] = max(row["battery_percent"] for row in records)

        if range_errors:
            summary["status"] = "failed"
            summary["error"] = "; ".join(range_errors[:5])
        else:
            summary["status"] = "success"

        self._write_summary(summary)
        self._log_summary(summary)
        return summary

    def validate_records(self, records: list[dict[str, Any]]) -> list[str]:
        """Return range and provenance errors found in telemetry records."""
        errors: list[str] = []
        seen_frames: set[int] = set()

        for record in records:
            frame_number = int(record["frame_number"])
            if frame_number in seen_frames:
                errors.append(f"Duplicate telemetry frame_number {frame_number}.")
            seen_frames.add(frame_number)

            latitude = float(record["latitude"])
            longitude = float(record["longitude"])
            heading = float(record["heading_deg"])
            altitude = float(record["altitude_m"])
            speed = float(record["speed_mps"])
            battery = float(record["battery_percent"])

            if not -90.0 <= latitude <= 90.0:
                errors.append(f"Frame {frame_number}: latitude {latitude} out of range.")
            if not -180.0 <= longitude <= 180.0:
                errors.append(f"Frame {frame_number}: longitude {longitude} out of range.")
            if not 0.0 <= heading <= 360.0:
                errors.append(f"Frame {frame_number}: heading {heading} out of range.")
            if altitude < 0:
                errors.append(f"Frame {frame_number}: altitude {altitude} is negative.")
            if speed < 0:
                errors.append(f"Frame {frame_number}: speed {speed} is negative.")
            if not 0.0 <= battery <= 100.0:
                errors.append(f"Frame {frame_number}: battery {battery} out of range.")
            if record.get("data_source") != "simulated":
                errors.append(
                    f"Frame {frame_number}: data_source is not 'simulated'."
                )
            if DISCLAIMER not in str(record.get("notes", "")):
                errors.append(f"Frame {frame_number}: missing simulation disclaimer.")

        expected_frames = list(range(1, len(records) + 1))
        actual_frames = [int(record["frame_number"]) for record in records]
        if actual_frames != expected_frames:
            errors.append("Telemetry frame numbers are not contiguous starting at 1.")

        return errors

    def _simulate_records(
        self,
        sequence_id: str,
        frame_limit: int,
        source_fps: float,
    ) -> list[dict[str, Any]]:
        """Create one simulated telemetry record per frame."""
        rng = np.random.default_rng(self.seed)
        latitude = self.origin_lat
        longitude = self.origin_lon
        altitude = self.start_altitude_m
        heading = 45.0
        battery = self.start_battery_percent
        dt = 1.0 / source_fps
        records: list[dict[str, Any]] = []

        for frame_number in range(1, frame_limit + 1):
            timestamp = round((frame_number - 1) / source_fps, 4)
            heading = (heading + float(rng.normal(0.0, 1.5))) % 360.0
            speed = max(0.0, 1.2 + float(rng.normal(0.0, 0.15)))
            altitude = max(0.0, altitude + float(rng.normal(0.0, 0.05)))
            battery = min(100.0, max(0.0, battery - (0.015 * dt) - abs(float(rng.normal(0.0, 0.001)))))

            distance_m = speed * dt
            heading_rad = math.radians(heading)
            north_m = distance_m * math.cos(heading_rad)
            east_m = distance_m * math.sin(heading_rad)
            latitude = min(90.0, max(-90.0, latitude + (north_m / METERS_PER_DEG_LAT)))
            meters_per_deg_lon = METERS_PER_DEG_LAT * max(math.cos(math.radians(latitude)), 0.01)
            longitude = longitude + (east_m / meters_per_deg_lon)
            if longitude > 180.0:
                longitude -= 360.0
            elif longitude < -180.0:
                longitude += 360.0

            records.append(
                {
                    "sequence_id": sequence_id,
                    "frame_number": frame_number,
                    "timestamp": timestamp,
                    "drone_id": self.drone_id,
                    "latitude": round(latitude, 8),
                    "longitude": round(longitude, 8),
                    "altitude_m": round(altitude, 3),
                    "heading_deg": round(heading, 3),
                    "speed_mps": round(speed, 3),
                    "battery_percent": round(battery, 3),
                    "flight_status": "patrol",
                    "gps_satellites": 12,
                    "data_source": "simulated",
                    "simulation_id": self.simulation_id,
                    "notes": DISCLAIMER,
                }
            )

        return records

    def _write_telemetry(
        self,
        telemetry_csv: Path,
        records: list[dict[str, Any]],
    ) -> None:
        """Write frame-level simulated telemetry to CSV."""
        telemetry_csv.parent.mkdir(parents=True, exist_ok=True)
        with telemetry_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=TELEMETRY_FIELDS)
            writer.writeheader()
            writer.writerows(records)

    def _write_summary(self, summary: dict[str, Any]) -> None:
        """Write the telemetry generation summary to CSV."""
        summary_path = Path(
            summary.get("summary_csv")
            or (
                self.output_dir
                / f"{Path(summary['video_path']).stem}_telemetry_summary.csv"
            )
        )
        summary["summary_csv"] = str(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)

        rows = [
            ("status", summary.get("status", "")),
            ("video_path", summary.get("video_path", "")),
            ("sequence_id", summary.get("sequence_id", "")),
            ("drone_id", self.drone_id),
            ("seed", self.seed),
            ("simulation_id", self.simulation_id),
            ("data_source", "simulated"),
            ("origin_latitude", self.origin_lat),
            ("origin_longitude", self.origin_lon),
            ("max_frames", self.max_frames if self.max_frames is not None else "all"),
            ("source_fps", summary.get("source_fps", "")),
            ("source_frames", summary.get("source_frames", "")),
            ("frames_generated", summary.get("frames_generated", 0)),
            ("first_timestamp", summary.get("first_timestamp", "")),
            ("last_timestamp", summary.get("last_timestamp", "")),
            ("range_errors", summary.get("range_errors", 0)),
            ("min_latitude", summary.get("min_latitude", "")),
            ("max_latitude", summary.get("max_latitude", "")),
            ("min_longitude", summary.get("min_longitude", "")),
            ("max_longitude", summary.get("max_longitude", "")),
            ("min_heading_deg", summary.get("min_heading_deg", "")),
            ("max_heading_deg", summary.get("max_heading_deg", "")),
            ("min_altitude_m", summary.get("min_altitude_m", "")),
            ("max_altitude_m", summary.get("max_altitude_m", "")),
            ("min_speed_mps", summary.get("min_speed_mps", "")),
            ("max_speed_mps", summary.get("max_speed_mps", "")),
            ("min_battery_percent", summary.get("min_battery_percent", "")),
            ("max_battery_percent", summary.get("max_battery_percent", "")),
            ("telemetry_csv", summary.get("telemetry_csv", "")),
            ("disclaimer", DISCLAIMER),
            ("error", summary.get("error", "")),
        ]

        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(SUMMARY_FIELDS)
            writer.writerows(rows)

    def _empty_summary(self, video_path: Path) -> dict[str, Any]:
        """Create a default summary payload."""
        sequence_id = video_path.stem
        return {
            "status": "running",
            "video_path": str(video_path),
            "sequence_id": sequence_id,
            "source_fps": "",
            "source_frames": "",
            "frames_generated": 0,
            "first_timestamp": "",
            "last_timestamp": "",
            "range_errors": 0,
            "telemetry_csv": str(self.output_dir / f"{sequence_id}_telemetry.csv"),
            "summary_csv": str(self.output_dir / f"{sequence_id}_telemetry_summary.csv"),
            "error": "",
        }

    @staticmethod
    def _log_summary(summary: dict[str, Any]) -> None:
        """Log the telemetry generation summary."""
        LOGGER.info("Telemetry status: %s", summary.get("status"))
        LOGGER.info("Frames generated: %s", summary.get("frames_generated"))
        LOGGER.info(
            "Timestamp span: %s -> %s",
            summary.get("first_timestamp"),
            summary.get("last_timestamp"),
        )
        LOGGER.info("Range errors: %s", summary.get("range_errors"))
        if summary.get("error"):
            LOGGER.error("Telemetry error: %s", summary["error"])


def _configure_logging() -> None:
    """Configure console logging for telemetry generation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the M4 telemetry run."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="DroneGuard AI simulated telemetry generator",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=project_root / "outputs" / "videos" / "uav0000086_00000_v.mp4",
        help="Reconstructed MP4 used as the frame/timestamp source.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=100,
        help="Maximum frames to simulate. Use 0 for the full video.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Fixed simulation seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "telemetry",
        help="Directory for telemetry CSV outputs.",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        default=True,
        help="Join generated telemetry to the M3 tracking CSV.",
    )
    parser.add_argument(
        "--no-sync",
        action="store_false",
        dest="sync",
        help="Skip tracking-to-telemetry synchronization.",
    )
    return parser.parse_args()


def main() -> None:
    """Generate simulated telemetry and optionally synchronize it with tracking."""
    _configure_logging()
    args = _parse_args()
    max_frames = None if args.max_frames == 0 else args.max_frames

    simulator = TelemetrySimulator(
        output_dir=args.output_dir,
        max_frames=max_frames,
        seed=args.seed,
    )
    summary = simulator.generate(args.video)

    if args.sync and summary.get("status") == "success":
        project_root = Path(__file__).resolve().parents[2]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        from backend.telemetry.telemetry_synchronizer import TelemetrySynchronizer

        tracking_csv = (
            project_root
            / "outputs"
            / "tracking"
            / f"{Path(args.video).stem}_tracking.csv"
        )
        synchronizer = TelemetrySynchronizer(output_dir=args.output_dir)
        synchronizer.synchronize(
            telemetry_csv=summary["telemetry_csv"],
            tracking_csv=tracking_csv,
        )


if __name__ == "__main__":
    main()
