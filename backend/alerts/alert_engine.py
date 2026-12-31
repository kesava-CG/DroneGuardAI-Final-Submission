"""Deterministic security rules and alert engine for DroneGuard AI."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.alerts.rules import (
    DISCLAIMER,
    SEVERITY_ORDER,
    VEHICLE_CLASSES,
    AlertRuleConfig,
    box_center,
    gap_frames,
    heading_delta_deg,
    interval_duration_seconds,
    make_alert_id,
    point_in_zone,
)


LOGGER = logging.getLogger("droneguard.alerts")

ALERT_FIELDS = [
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
]
SUMMARY_FIELDS = ["metric", "value"]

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
    "frame_number",
    "timestamp",
    "latitude",
    "longitude",
    "altitude_m",
    "heading_deg",
    "speed_mps",
    "battery_percent",
    "flight_status",
    "data_source",
}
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
SYNC_REQUIRED = TRACKING_REQUIRED | {
    "latitude",
    "longitude",
    "altitude_m",
    "heading_deg",
    "speed_mps",
    "battery_percent",
    "data_source",
}


class AlertEngine:
    """Evaluate deterministic security rules and write alert reports."""

    def __init__(
        self,
        output_dir: str | Path | None = None,
        config: AlertRuleConfig | None = None,
    ) -> None:
        """Initialize the alert engine.

        Args:
            output_dir: Directory for alert CSV outputs.
            config: Optional rule thresholds. Defaults are the approved demo values.
        """
        self.project_root = Path(__file__).resolve().parents[2]
        self.output_dir = Path(
            output_dir or (self.project_root / "outputs" / "alerts")
        )
        self.config = config or AlertRuleConfig()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        tracking_csv: str | Path,
        telemetry_csv: str | Path,
        detections_csv: str | Path,
        synced_csv: str | Path,
        sequence_id: str = "uav0000086_00000_v",
    ) -> dict[str, Any]:
        """Validate inputs, evaluate rules, and write alert outputs."""
        tracking_csv = Path(tracking_csv)
        telemetry_csv = Path(telemetry_csv)
        detections_csv = Path(detections_csv)
        synced_csv = Path(synced_csv)
        alerts_csv = self.output_dir / f"{sequence_id}_alerts.csv"
        summary_csv = self.output_dir / f"{sequence_id}_alert_summary.csv"

        summary = self._empty_summary(sequence_id, alerts_csv, summary_csv)
        validation_errors = self.validate_inputs(
            tracking_csv,
            telemetry_csv,
            detections_csv,
            synced_csv,
        )
        summary["validation_errors"] = len(validation_errors)
        if validation_errors:
            summary["status"] = "failed"
            summary["error"] = " | ".join(validation_errors)
            LOGGER.error(summary["error"])
            self._write_alerts(alerts_csv, [])
            self._write_summary(summary)
            return summary

        tracking = pd.read_csv(tracking_csv)
        telemetry = pd.read_csv(telemetry_csv)
        detections = pd.read_csv(detections_csv)
        synced = pd.read_csv(synced_csv)

        alerts, suppressed = self.evaluate(tracking, telemetry, detections, synced)
        self._write_alerts(alerts_csv, alerts)

        summary["status"] = "success"
        summary["frames_evaluated"] = int(telemetry["frame_number"].nunique())
        summary["alerts_total"] = len(alerts)
        summary["suppressed_duplicates"] = suppressed
        summary["alerts_by_severity"] = self._count_by(alerts, "severity")
        summary["alerts_by_event_type"] = self._count_by(alerts, "event_type")
        self._write_summary(summary)
        self._log_summary(summary)
        return summary

    def validate_inputs(
        self,
        tracking_csv: Path,
        telemetry_csv: Path,
        detections_csv: Path,
        synced_csv: Path,
    ) -> list[str]:
        """Validate required files, columns, timestamps, joins, and ranges."""
        errors: list[str] = []
        paths = {
            "tracking": tracking_csv,
            "telemetry": telemetry_csv,
            "detections": detections_csv,
            "synced": synced_csv,
        }
        for label, path in paths.items():
            if not path.exists():
                errors.append(f"Missing {label} file: {path}")
        if errors:
            return errors

        try:
            tracking = pd.read_csv(tracking_csv)
            telemetry = pd.read_csv(telemetry_csv)
            detections = pd.read_csv(detections_csv)
            synced = pd.read_csv(synced_csv)
        except Exception as exc:
            return [f"Failed to read input CSV files: {exc}"]

        errors.extend(self._missing_columns("tracking", tracking, TRACKING_REQUIRED))
        errors.extend(self._missing_columns("telemetry", telemetry, TELEMETRY_REQUIRED))
        errors.extend(self._missing_columns("detections", detections, DETECTION_REQUIRED))
        errors.extend(self._missing_columns("synced", synced, SYNC_REQUIRED))
        if errors:
            return errors

        if tracking.empty:
            errors.append("Tracking CSV contains no observations.")
        if telemetry.empty:
            errors.append("Telemetry CSV contains no records.")
        if synced.empty:
            errors.append("Synced CSV contains no records.")

        fps = self.config.fps
        for label, frame in (("tracking", tracking), ("telemetry", telemetry), ("synced", synced)):
            if (frame["frame_number"] <= 0).any():
                errors.append(f"{label} contains non-positive frame numbers.")
            expected = ((frame["frame_number"] - 1) / fps).round(4)
            actual = frame["timestamp"].astype(float).round(4)
            if (expected != actual).any():
                errors.append(f"{label} timestamps do not match the video clock.")

        if telemetry["frame_number"].duplicated().any():
            errors.append("Telemetry contains duplicate frame numbers.")

        telemetry_frames = set(telemetry["frame_number"].astype(int))
        tracking_frames = set(tracking["frame_number"].astype(int))
        missing_join = sorted(tracking_frames - telemetry_frames)
        if missing_join:
            errors.append(
                f"Tracking frames missing telemetry: {missing_join[:8]}"
            )

        merged = tracking.merge(
            telemetry[["frame_number", "timestamp"]],
            on="frame_number",
            how="left",
            suffixes=("_trk", "_tel"),
        )
        if merged["timestamp_tel"].isna().any():
            errors.append("One or more tracking rows failed to join telemetry.")
        elif (
            (merged["timestamp_trk"] - merged["timestamp_tel"]).abs() > 1e-4
        ).any():
            errors.append("Tracking and telemetry timestamps are inconsistent.")

        if (tracking["x2"] <= tracking["x1"]).any() or (tracking["y2"] <= tracking["y1"]).any():
            errors.append("Tracking contains invalid bounding boxes.")

        if not telemetry["battery_percent"].between(0, 100).all():
            errors.append("Telemetry battery_percent is outside [0, 100].")
        if not telemetry["heading_deg"].between(0, 360).all():
            errors.append("Telemetry heading_deg is outside [0, 360].")
        if (telemetry["altitude_m"] < 0).any() or (telemetry["speed_mps"] < 0).any():
            errors.append("Telemetry altitude or speed is negative.")
        if not telemetry["latitude"].between(-90, 90).all():
            errors.append("Telemetry latitude is outside [-90, 90].")
        if not telemetry["longitude"].between(-180, 180).all():
            errors.append("Telemetry longitude is outside [-180, 180].")
        if telemetry["data_source"].isna().any():
            errors.append("Telemetry data_source is missing.")

        return errors

    def evaluate(
        self,
        tracking: pd.DataFrame,
        telemetry: pd.DataFrame,
        detections: pd.DataFrame,
        synced: pd.DataFrame,
    ) -> tuple[list[dict[str, Any]], int]:
        """Evaluate all configured rules and return alerts plus suppressed count."""
        telemetry = telemetry.sort_values("frame_number").reset_index(drop=True)
        tracking = tracking.sort_values(["frame_number", "track_id"]).reset_index(drop=True)
        detections = detections.sort_values(["frame_number"]).reset_index(drop=True)
        telemetry_by_frame = {
            int(row.frame_number): row for row in telemetry.itertuples(index=False)
        }

        person_tracking = tracking
        if self.config.person_only_person_rules:
            person_tracking = tracking[tracking["class_name"].astype(str) == "person"]

        alerts: list[dict[str, Any]] = []
        suppressed = 0
        active: dict[tuple[str, str, str], dict[str, Any]] = {}

        alerts.append(self._simulated_notice(telemetry.iloc[0]))

        suppressed += self._evaluate_restricted_zone(
            person_tracking, telemetry_by_frame, alerts, active
        )
        suppressed += self._evaluate_loitering(
            person_tracking, telemetry_by_frame, alerts, active
        )
        if self.config.enable_vehicle_track_rules:
            vehicle_tracking = tracking[
                tracking["class_name"].astype(str).isin(VEHICLE_CLASSES)
            ]
            suppressed += self._evaluate_vehicle_track_rules(
                vehicle_tracking, telemetry_by_frame, alerts, active
            )
        else:
            suppressed += self._evaluate_vehicle_dwell(
                detections, telemetry_by_frame, alerts, active
            )
        suppressed += self._evaluate_battery(telemetry, alerts, active)
        suppressed += self._evaluate_telemetry_anomalies(telemetry, alerts, active)

        alerts.sort(
            key=lambda row: (
                float(row["timestamp"]),
                SEVERITY_ORDER.get(str(row["severity"]), 0),
                str(row["alert_id"]),
            )
        )
        return alerts, suppressed

    def _evaluate_restricted_zone(
        self,
        tracking: pd.DataFrame,
        telemetry_by_frame: dict[int, Any],
        alerts: list[dict[str, Any]],
        active: dict[tuple[str, str, str], dict[str, Any]],
    ) -> int:
        """Raise restricted-zone alerts after consecutive in-zone frames."""
        suppressed = 0
        streaks: dict[int, int] = defaultdict(int)
        last_seen: dict[int, int] = {}
        zone = self.config.restricted_zone
        zone_id = self.config.restricted_zone_id

        for row in tracking.itertuples(index=False):
            track_id = int(row.track_id)
            frame_number = int(row.frame_number)
            cx, cy = box_center(row.x1, row.y1, row.x2, row.y2)
            inside = point_in_zone(cx, cy, zone)

            previous = last_seen.get(track_id)
            if previous is None or frame_number != previous + 1:
                streaks[track_id] = 0
            last_seen[track_id] = frame_number

            if inside:
                streaks[track_id] += 1
            else:
                streaks[track_id] = 0

            key = ("RESTRICTED_ZONE_INTRUSION", str(track_id), zone_id)
            if streaks[track_id] >= self.config.zone_consecutive_frames:
                suppressed += self._emit_or_suppress(
                    alerts,
                    active,
                    key,
                    self._build_alert(
                        rule_id="RULE_A_RESTRICTED_ZONE",
                        event_type="RESTRICTED_ZONE_INTRUSION",
                        severity="HIGH",
                        timestamp=float(row.timestamp),
                        frame_number=frame_number,
                        track_id=track_id,
                        class_name=str(row.class_name),
                        zone_id=zone_id,
                        explanation=(
                            f"Track {track_id} entered demo restricted zone "
                            f"{zone_id} for {streaks[track_id]} consecutive frames."
                        ),
                        telemetry=telemetry_by_frame.get(frame_number),
                    ),
                )
            else:
                self._clear_if_inactive(active, key, frame_number)

        return suppressed

    def _evaluate_loitering(
        self,
        tracking: pd.DataFrame,
        telemetry_by_frame: dict[int, Any],
        alerts: list[dict[str, Any]],
        active: dict[tuple[str, str, str], dict[str, Any]],
    ) -> int:
        """Raise loitering alerts from continuous presence with gap tolerance."""
        suppressed = 0
        zone_id = "scene"
        observations: dict[int, list[Any]] = defaultdict(list)
        for row in tracking.itertuples(index=False):
            observations[int(row.track_id)].append(row)

        for track_id, rows in observations.items():
            interval_start_frame = None
            interval_start_ts = None
            previous_frame = None
            medium_alert_id = ""
            high_emitted = False

            for row in rows:
                frame_number = int(row.frame_number)
                timestamp = float(row.timestamp)
                if (
                    previous_frame is None
                    or gap_frames(previous_frame, frame_number)
                    > self.config.gap_tolerance_frames
                ):
                    interval_start_frame = frame_number
                    interval_start_ts = timestamp
                    medium_alert_id = ""
                    high_emitted = False

                duration = interval_duration_seconds(
                    float(interval_start_ts),
                    timestamp,
                    self.config.fps,
                )
                key = ("LOITERING", str(track_id), zone_id)

                if duration >= self.config.loiter_medium_seconds:
                    medium_alert = self._build_alert(
                        rule_id="RULE_B_LOITERING",
                        event_type="LOITERING",
                        severity="MEDIUM",
                        timestamp=timestamp,
                        frame_number=frame_number,
                        track_id=track_id,
                        class_name=str(row.class_name),
                        zone_id=zone_id,
                        explanation=(
                            f"Track {track_id} remained present for {duration:.2f}s, "
                            f"exceeding the {self.config.loiter_medium_seconds:.1f}s "
                            "demo loitering threshold."
                        ),
                        telemetry=telemetry_by_frame.get(frame_number),
                    )
                    if not medium_alert_id:
                        medium_alert_id = medium_alert["alert_id"]
                        suppressed += self._emit_or_suppress(
                            alerts, active, key, medium_alert
                        )
                    else:
                        suppressed += 1

                if (
                    duration >= self.config.loiter_high_seconds
                    and medium_alert_id
                    and not high_emitted
                ):
                    high_alert = self._build_alert(
                        rule_id="RULE_B_LOITERING",
                        event_type="LOITERING",
                        severity="HIGH",
                        timestamp=timestamp,
                        frame_number=frame_number,
                        track_id=track_id,
                        class_name=str(row.class_name),
                        zone_id=zone_id,
                        explanation=(
                            f"Track {track_id} remained present for {duration:.2f}s, "
                            f"reaching the {self.config.loiter_high_seconds:.1f}s "
                            "demo loitering escalation threshold."
                        ),
                        telemetry=telemetry_by_frame.get(frame_number),
                        parent_alert_id=medium_alert_id,
                    )
                    alerts.append(high_alert)
                    high_emitted = True

                previous_frame = frame_number

            key = ("LOITERING", str(track_id), zone_id)
            if key in active:
                active[key]["last_frame"] = int(rows[-1].frame_number)

        return suppressed

    def _evaluate_vehicle_dwell(
        self,
        detections: pd.DataFrame,
        telemetry_by_frame: dict[int, Any],
        alerts: list[dict[str, Any]],
        active: dict[tuple[str, str, str], dict[str, Any]],
    ) -> int:
        """Raise vehicle dwell alerts from M2 detections grouped by image cell."""
        suppressed = 0
        vehicles = detections[detections["class_name"].isin(VEHICLE_CLASSES)]
        if vehicles.empty:
            return suppressed

        cell = self.config.vehicle_cell_size
        grouped: dict[tuple[str, str], list[Any]] = defaultdict(list)
        for row in vehicles.itertuples(index=False):
            cx, cy = box_center(row.x1, row.y1, row.x2, row.y2)
            cell_id = f"cell_{int(cx // cell)}_{int(cy // cell)}"
            grouped[(str(row.class_name), cell_id)].append(row)

        fps = self.config.fps
        for (class_name, cell_id), rows in grouped.items():
            rows = sorted(rows, key=lambda item: int(item.frame_number))
            interval_start_ts = None
            previous_frame = None
            fired = False
            entity_id = f"{class_name}:{cell_id}"
            key = ("VEHICLE_DWELL", entity_id, cell_id)

            for row in rows:
                frame_number = int(row.frame_number)
                timestamp = round((frame_number - 1) / fps, 4)
                if (
                    previous_frame is None
                    or gap_frames(previous_frame, frame_number)
                    > self.config.gap_tolerance_frames
                ):
                    interval_start_ts = timestamp
                    fired = False

                duration = interval_duration_seconds(
                    float(interval_start_ts),
                    timestamp,
                    fps,
                )
                if duration >= self.config.vehicle_dwell_seconds:
                    alert = self._build_alert(
                        rule_id="RULE_C_VEHICLE_DWELL",
                        event_type="VEHICLE_DWELL",
                        severity="MEDIUM",
                        timestamp=timestamp,
                        frame_number=frame_number,
                        track_id="",
                        class_name=class_name,
                        zone_id=cell_id,
                        explanation=(
                            f"{class_name} remained in {cell_id} for {duration:.2f}s, "
                            f"exceeding the {self.config.vehicle_dwell_seconds:.1f}s "
                            "demo vehicle dwell threshold."
                        ),
                        telemetry=telemetry_by_frame.get(frame_number),
                    )
                    if not fired:
                        suppressed += self._emit_or_suppress(alerts, active, key, alert)
                        fired = True
                    else:
                        suppressed += 1
                previous_frame = frame_number

        return suppressed

    def _evaluate_vehicle_track_rules(
        self,
        tracking: pd.DataFrame,
        telemetry_by_frame: dict[int, Any],
        alerts: list[dict[str, Any]],
        active: dict[tuple[str, str, str], dict[str, Any]],
    ) -> int:
        """Raise track-based vehicle alerts with gap-aware dwell and presence."""
        suppressed = 0
        if tracking.empty:
            return suppressed

        left_zone = self.config.left_zone or (
            0,
            0,
            self.config.frame_width // 3,
            self.config.frame_height,
        )
        right_zone = self.config.right_zone or (
            (self.config.frame_width * 2) // 3,
            0,
            self.config.frame_width,
            self.config.frame_height,
        )
        identity_map = {
            int(track_id): str(identity)
            for track_id, identity in self.config.trusted_vehicle_identities
        }
        authorized = {str(item) for item in self.config.authorized_identities}
        observations: dict[int, list[Any]] = defaultdict(list)
        for row in tracking.itertuples(index=False):
            observations[int(row.track_id)].append(row)

        for track_id, rows in observations.items():
            rows = sorted(rows, key=lambda item: int(item.frame_number))
            first = rows[0]
            class_name = str(first.class_name)
            suppressed += self._emit_or_suppress(
                alerts,
                active,
                ("VEHICLE_PRESENCE", str(track_id), "scene"),
                self._build_alert(
                    rule_id="RULE_G_VEHICLE_PRESENCE",
                    event_type="VEHICLE_PRESENCE",
                    severity="INFO",
                    timestamp=float(first.timestamp),
                    frame_number=int(first.frame_number),
                    track_id=track_id,
                    class_name=class_name,
                    zone_id="scene",
                    explanation=(
                        f"{class_name} track {track_id} was first observed at "
                        f"frame {int(first.frame_number)}."
                    ),
                    telemetry=telemetry_by_frame.get(int(first.frame_number)),
                ),
            )

            identity = identity_map.get(track_id)
            authorization_ref = str(self.config.authorization_reference or "").strip()
            if identity and authorization_ref:
                fixture_note = (
                    " Simulated fixture authorization; not a real vehicle identity."
                    if self.config.authorization_is_simulated
                    else ""
                )
                if identity in authorized:
                    pass
                else:
                    suppressed += self._emit_or_suppress(
                        alerts,
                        active,
                        ("UNAUTHORIZED_VEHICLE", str(track_id), authorization_ref),
                        self._build_alert(
                            rule_id="RULE_H_UNAUTHORIZED_VEHICLE",
                            event_type="UNAUTHORIZED_VEHICLE",
                            severity="HIGH",
                            timestamp=float(first.timestamp),
                            frame_number=int(first.frame_number),
                            track_id=track_id,
                            class_name=class_name,
                            zone_id=authorization_ref,
                            explanation=(
                                f"{class_name} track {track_id} has trusted identity "
                                f"{identity} and authorization reference "
                                f"{authorization_ref}, which does not list that identity."
                                + fixture_note
                            ),
                            telemetry=telemetry_by_frame.get(int(first.frame_number)),
                        ),
                    )
            else:
                suppressed += self._emit_or_suppress(
                    alerts,
                    active,
                    ("UNVERIFIED_VEHICLE", str(track_id), "unverified"),
                    self._build_alert(
                        rule_id="RULE_H_UNVERIFIED_VEHICLE",
                        event_type="UNVERIFIED_VEHICLE",
                        severity="LOW",
                        timestamp=float(first.timestamp),
                        frame_number=int(first.frame_number),
                        track_id=track_id,
                        class_name=class_name,
                        zone_id="unverified",
                        explanation=(
                            f"{class_name} track {track_id} cannot be authorized "
                            "because no trusted vehicle identity and explicit "
                            "authorization reference are available. A tracking ID "
                            "alone is not used to classify a vehicle as unauthorized."
                        ),
                        telemetry=telemetry_by_frame.get(int(first.frame_number)),
                    ),
                )

            streaks = 0
            last_seen = None
            interval_start_ts = None
            previous_frame = None
            dwell_fired = False
            presence_fired = False
            saw_left = False
            saw_right = False
            movement_fired = False

            for row in rows:
                frame_number = int(row.frame_number)
                timestamp = float(row.timestamp)
                cx, cy = box_center(row.x1, row.y1, row.x2, row.y2)
                inside = point_in_zone(cx, cy, self.config.restricted_zone)
                if last_seen is None or frame_number != last_seen + 1:
                    streaks = 0
                last_seen = frame_number
                streaks = streaks + 1 if inside else 0
                zone_key = (
                    "VEHICLE_RESTRICTED_ZONE_INTRUSION",
                    str(track_id),
                    self.config.restricted_zone_id,
                )
                if streaks >= self.config.zone_consecutive_frames:
                    suppressed += self._emit_or_suppress(
                        alerts,
                        active,
                        zone_key,
                        self._build_alert(
                            rule_id="RULE_I_VEHICLE_RESTRICTED_ZONE",
                            event_type="VEHICLE_RESTRICTED_ZONE_INTRUSION",
                            severity="HIGH",
                            timestamp=timestamp,
                            frame_number=frame_number,
                            track_id=track_id,
                            class_name=class_name,
                            zone_id=self.config.restricted_zone_id,
                            explanation=(
                                f"{class_name} track {track_id} entered demo restricted "
                                f"zone {self.config.restricted_zone_id} for {streaks} "
                                "consecutive frames."
                            ),
                            telemetry=telemetry_by_frame.get(frame_number),
                        ),
                    )
                else:
                    self._clear_if_inactive(active, zone_key, frame_number)

                if (
                    previous_frame is None
                    or gap_frames(previous_frame, frame_number)
                    > self.config.gap_tolerance_frames
                ):
                    interval_start_ts = timestamp
                    dwell_fired = False
                    presence_fired = False

                duration = interval_duration_seconds(
                    float(interval_start_ts),
                    timestamp,
                    self.config.fps,
                )
                dwell_key = ("VEHICLE_DWELL", str(track_id), "scene")
                if duration >= self.config.vehicle_dwell_seconds:
                    dwell_alert = self._build_alert(
                        rule_id="RULE_C_VEHICLE_DWELL",
                        event_type="VEHICLE_DWELL",
                        severity="MEDIUM",
                        timestamp=timestamp,
                        frame_number=frame_number,
                        track_id=track_id,
                        class_name=class_name,
                        zone_id="scene",
                        explanation=(
                            f"{class_name} track {track_id} remained present for "
                            f"{duration:.2f}s, exceeding the "
                            f"{self.config.vehicle_dwell_seconds:.1f}s demo vehicle "
                            "dwell threshold. Gaps longer than "
                            f"{self.config.gap_tolerance_frames} frames reset the interval."
                        ),
                        telemetry=telemetry_by_frame.get(frame_number),
                    )
                    if not dwell_fired:
                        suppressed += self._emit_or_suppress(
                            alerts, active, dwell_key, dwell_alert
                        )
                        dwell_fired = True
                    else:
                        suppressed += 1

                presence_key = ("VEHICLE_CONTINUOUS_PRESENCE", str(track_id), "scene")
                if duration >= self.config.vehicle_dwell_seconds:
                    presence_alert = self._build_alert(
                        rule_id="RULE_J_VEHICLE_CONTINUOUS_PRESENCE",
                        event_type="VEHICLE_CONTINUOUS_PRESENCE",
                        severity="MEDIUM",
                        timestamp=timestamp,
                        frame_number=frame_number,
                        track_id=track_id,
                        class_name=class_name,
                        zone_id="scene",
                        explanation=(
                            f"{class_name} track {track_id} maintained continuous "
                            f"presence for {duration:.2f}s with a "
                            f"{self.config.gap_tolerance_frames}-frame gap tolerance."
                        ),
                        telemetry=telemetry_by_frame.get(frame_number),
                    )
                    if not presence_fired:
                        suppressed += self._emit_or_suppress(
                            alerts, active, presence_key, presence_alert
                        )
                        presence_fired = True
                    else:
                        suppressed += 1

                if point_in_zone(cx, cy, left_zone):
                    saw_left = True
                if point_in_zone(cx, cy, right_zone):
                    saw_right = True
                if saw_left and saw_right and not movement_fired:
                    suppressed += self._emit_or_suppress(
                        alerts,
                        active,
                        ("VEHICLE_ZONE_MOVEMENT", str(track_id), "left_to_right"),
                        self._build_alert(
                            rule_id="RULE_K_VEHICLE_ZONE_MOVEMENT",
                            event_type="VEHICLE_ZONE_MOVEMENT",
                            severity="MEDIUM",
                            timestamp=timestamp,
                            frame_number=frame_number,
                            track_id=track_id,
                            class_name=class_name,
                            zone_id="left_to_right",
                            explanation=(
                                f"{class_name} track {track_id} was observed in both "
                                "the left and right monitored zones."
                            ),
                            telemetry=telemetry_by_frame.get(frame_number),
                        ),
                    )
                    movement_fired = True

                previous_frame = frame_number

        return suppressed

    def _evaluate_battery(
        self,
        telemetry: pd.DataFrame,
        alerts: list[dict[str, Any]],
        active: dict[tuple[str, str, str], dict[str, Any]],
    ) -> int:
        """Raise battery low and critical alerts from simulated telemetry."""
        suppressed = 0
        drone_id = self.config.drone_id
        for row in telemetry.itertuples(index=False):
            battery = float(row.battery_percent)
            frame_number = int(row.frame_number)
            timestamp = float(row.timestamp)

            low_key = ("BATTERY_LOW", drone_id, "drone")
            crit_key = ("BATTERY_CRITICAL", drone_id, "drone")

            if battery <= self.config.battery_critical_percent:
                suppressed += self._emit_or_suppress(
                    alerts,
                    active,
                    crit_key,
                    self._build_alert(
                        rule_id="RULE_D_BATTERY_CRITICAL",
                        event_type="BATTERY_CRITICAL",
                        severity="CRITICAL",
                        timestamp=timestamp,
                        frame_number=frame_number,
                        track_id="",
                        class_name="",
                        zone_id="drone",
                        explanation=(
                            f"Simulated battery is {battery:.2f}%, at or below the "
                            f"{self.config.battery_critical_percent:.1f}% critical threshold."
                        ),
                        telemetry=row,
                    ),
                )
            else:
                self._clear_if_inactive(active, crit_key, frame_number)

            if battery <= self.config.battery_low_percent:
                suppressed += self._emit_or_suppress(
                    alerts,
                    active,
                    low_key,
                    self._build_alert(
                        rule_id="RULE_D_BATTERY_LOW",
                        event_type="BATTERY_LOW",
                        severity="LOW",
                        timestamp=timestamp,
                        frame_number=frame_number,
                        track_id="",
                        class_name="",
                        zone_id="drone",
                        explanation=(
                            f"Simulated battery is {battery:.2f}%, at or below the "
                            f"{self.config.battery_low_percent:.1f}% low threshold."
                        ),
                        telemetry=row,
                    ),
                )
            else:
                self._clear_if_inactive(active, low_key, frame_number)

        return suppressed

    def _evaluate_telemetry_anomalies(
        self,
        telemetry: pd.DataFrame,
        alerts: list[dict[str, Any]],
        active: dict[tuple[str, str, str], dict[str, Any]],
    ) -> int:
        """Raise telemetry anomaly alerts for impossible or abrupt values."""
        suppressed = 0
        drone_id = self.config.drone_id
        previous = None

        for row in telemetry.itertuples(index=False):
            frame_number = int(row.frame_number)
            timestamp = float(row.timestamp)
            reasons: list[tuple[str, str, str]] = []

            speed = float(row.speed_mps)
            altitude = float(row.altitude_m)
            heading = float(row.heading_deg)
            battery = float(row.battery_percent)
            latitude = float(row.latitude)
            longitude = float(row.longitude)

            if not -90.0 <= latitude <= 90.0 or not -180.0 <= longitude <= 180.0:
                reasons.append(("position_range", "HIGH", "Simulated position is outside physical range."))
            if not 0.0 <= heading <= 360.0:
                reasons.append(("heading_range", "HIGH", "Simulated heading is outside [0, 360]."))
            if not 0.0 <= battery <= 100.0:
                reasons.append(("battery_range", "HIGH", "Simulated battery is outside [0, 100]."))
            if altitude < 0 or speed < 0:
                reasons.append(("negative_motion", "HIGH", "Simulated altitude or speed is negative."))
            if speed > self.config.max_speed_mps:
                reasons.append(
                    (
                        "speed_limit",
                        "MEDIUM",
                        f"Simulated speed {speed:.2f} m/s exceeds {self.config.max_speed_mps:.1f} m/s.",
                    )
                )
            if altitude < self.config.min_altitude_m or altitude > self.config.max_altitude_m:
                reasons.append(
                    (
                        "altitude_limit",
                        "MEDIUM",
                        f"Simulated altitude {altitude:.2f} m is outside "
                        f"[{self.config.min_altitude_m:.1f}, {self.config.max_altitude_m:.1f}].",
                    )
                )

            if previous is not None:
                heading_change = heading_delta_deg(previous.heading_deg, heading)
                speed_change = abs(speed - float(previous.speed_mps))
                if heading_change > self.config.max_heading_delta_deg:
                    reasons.append(
                        (
                            "heading_jump",
                            "MEDIUM",
                            f"Simulated heading changed by {heading_change:.2f} deg.",
                        )
                    )
                if speed_change > self.config.max_speed_delta_mps:
                    reasons.append(
                        (
                            "speed_jump",
                            "MEDIUM",
                            f"Simulated speed changed by {speed_change:.2f} m/s.",
                        )
                    )

            active_subtypes = set()
            for subtype, severity, explanation in reasons:
                active_subtypes.add(subtype)
                key = ("TELEMETRY_ANOMALY", drone_id, subtype)
                suppressed += self._emit_or_suppress(
                    alerts,
                    active,
                    key,
                    self._build_alert(
                        rule_id="RULE_E_TELEMETRY_ANOMALY",
                        event_type="TELEMETRY_ANOMALY",
                        severity=severity,
                        timestamp=timestamp,
                        frame_number=frame_number,
                        track_id="",
                        class_name="",
                        zone_id=subtype,
                        explanation=explanation,
                        telemetry=row,
                    ),
                )

            for key in list(active):
                if key[0] == "TELEMETRY_ANOMALY" and key[2] not in active_subtypes:
                    self._clear_if_inactive(active, key, frame_number)

            previous = row

        return suppressed

    def _simulated_notice(self, telemetry_row: Any) -> dict[str, Any]:
        """Create the once-per-run simulated telemetry INFO alert."""
        return self._build_alert(
            rule_id="RULE_F_SIMULATED_CONTEXT",
            event_type="SIMULATED_TELEMETRY_CONTEXT",
            severity="INFO",
            timestamp=float(telemetry_row.timestamp),
            frame_number=int(telemetry_row.frame_number),
            track_id="",
            class_name="",
            zone_id="drone",
            explanation=(
                "Telemetry context for this run is simulated and is not real drone sensor data."
            ),
            telemetry=telemetry_row,
        )

    def _emit_or_suppress(
        self,
        alerts: list[dict[str, Any]],
        active: dict[tuple[str, str, str], dict[str, Any]],
        key: tuple[str, str, str],
        alert: dict[str, Any],
    ) -> int:
        """Emit a new alert or suppress it when the same condition is already open."""
        frame_number = int(alert["frame_number"])
        current = active.get(key)
        if current is None:
            alerts.append(alert)
            active[key] = {
                "alert_id": alert["alert_id"],
                "severity": alert["severity"],
                "last_frame": frame_number,
            }
            return 0

        if frame_number - int(current["last_frame"]) > self.config.clear_frames:
            alerts.append(alert)
            active[key] = {
                "alert_id": alert["alert_id"],
                "severity": alert["severity"],
                "last_frame": frame_number,
            }
            return 0

        current["last_frame"] = frame_number
        return 1

    def _clear_if_inactive(
        self,
        active: dict[tuple[str, str, str], dict[str, Any]],
        key: tuple[str, str, str],
        frame_number: int,
    ) -> None:
        """Drop an open alert key after the configured clear window."""
        current = active.get(key)
        if current and frame_number - int(current["last_frame"]) > self.config.clear_frames:
            active.pop(key, None)

    def _build_alert(
        self,
        rule_id: str,
        event_type: str,
        severity: str,
        timestamp: float,
        frame_number: int,
        track_id: int | str,
        class_name: str,
        zone_id: str,
        explanation: str,
        telemetry: Any,
        parent_alert_id: str = "",
    ) -> dict[str, Any]:
        """Create one alert record with telemetry context and disclaimer."""
        entity_id = str(track_id) if str(track_id) != "" else self.config.drone_id
        alert = {
            "alert_id": make_alert_id(
                rule_id,
                entity_id,
                zone_id,
                timestamp,
                severity,
            ),
            "timestamp": round(float(timestamp), 4),
            "frame_number": int(frame_number),
            "track_id": track_id,
            "event_type": event_type,
            "severity": severity,
            "explanation": explanation,
            "rule_id": rule_id,
            "class_name": class_name,
            "zone_id": zone_id,
            "latitude": "",
            "longitude": "",
            "altitude_m": "",
            "heading_deg": "",
            "speed_mps": "",
            "battery_percent": "",
            "data_source": "simulated",
            "disclaimer": DISCLAIMER,
            "parent_alert_id": parent_alert_id,
        }
        if telemetry is not None:
            alert["latitude"] = getattr(telemetry, "latitude", "")
            alert["longitude"] = getattr(telemetry, "longitude", "")
            alert["altitude_m"] = getattr(telemetry, "altitude_m", "")
            alert["heading_deg"] = getattr(telemetry, "heading_deg", "")
            alert["speed_mps"] = getattr(telemetry, "speed_mps", "")
            alert["battery_percent"] = getattr(telemetry, "battery_percent", "")
            alert["data_source"] = getattr(telemetry, "data_source", "simulated")
        return alert

    def _write_alerts(self, alerts_csv: Path, alerts: list[dict[str, Any]]) -> None:
        """Write alert records to CSV."""
        alerts_csv.parent.mkdir(parents=True, exist_ok=True)
        with alerts_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=ALERT_FIELDS)
            writer.writeheader()
            writer.writerows(alerts)

    def _write_summary(self, summary: dict[str, Any]) -> None:
        """Write the alert summary CSV."""
        summary_csv = Path(summary["summary_csv"])
        rows = [
            ("status", summary.get("status", "")),
            ("sequence_id", summary.get("sequence_id", "")),
            ("frames_evaluated", summary.get("frames_evaluated", 0)),
            ("alerts_total", summary.get("alerts_total", 0)),
            ("suppressed_duplicates", summary.get("suppressed_duplicates", 0)),
            ("validation_errors", summary.get("validation_errors", 0)),
            ("alerts_csv", summary.get("alerts_csv", "")),
            ("disclaimer", DISCLAIMER),
            ("error", summary.get("error", "")),
        ]
        for severity in ("INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"):
            rows.append(
                (
                    f"severity_{severity}",
                    summary.get("alerts_by_severity", {}).get(severity, 0),
                )
            )
        for event_type, count in sorted(summary.get("alerts_by_event_type", {}).items()):
            rows.append((f"event_{event_type}", count))

        with summary_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(SUMMARY_FIELDS)
            writer.writerows(rows)

    def _empty_summary(
        self,
        sequence_id: str,
        alerts_csv: Path,
        summary_csv: Path,
    ) -> dict[str, Any]:
        """Create a default summary payload."""
        return {
            "status": "failed",
            "sequence_id": sequence_id,
            "frames_evaluated": 0,
            "alerts_total": 0,
            "suppressed_duplicates": 0,
            "validation_errors": 0,
            "alerts_by_severity": {},
            "alerts_by_event_type": {},
            "alerts_csv": str(alerts_csv),
            "summary_csv": str(summary_csv),
            "error": "",
        }

    @staticmethod
    def _missing_columns(
        label: str,
        frame: pd.DataFrame,
        required: set[str],
    ) -> list[str]:
        """Return missing-column errors for one input table."""
        missing = sorted(required - set(frame.columns))
        if missing:
            return [f"{label} missing columns: {missing}"]
        return []

    @staticmethod
    def _count_by(alerts: list[dict[str, Any]], field: str) -> dict[str, int]:
        """Count alerts by a field name."""
        counts: dict[str, int] = defaultdict(int)
        for alert in alerts:
            counts[str(alert[field])] += 1
        return dict(counts)

    @staticmethod
    def _log_summary(summary: dict[str, Any]) -> None:
        """Log the completed alert summary."""
        LOGGER.info("Alert status: %s", summary.get("status"))
        LOGGER.info("Frames evaluated: %s", summary.get("frames_evaluated"))
        LOGGER.info("Alerts total: %s", summary.get("alerts_total"))
        LOGGER.info("Suppressed duplicates: %s", summary.get("suppressed_duplicates"))
        LOGGER.info("By severity: %s", summary.get("alerts_by_severity"))
        LOGGER.info("By event type: %s", summary.get("alerts_by_event_type"))
        if summary.get("error"):
            LOGGER.error("Alert error: %s", summary["error"])


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    """Write fixture rows to a temporary CSV."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_self_tests() -> dict[str, Any]:
    """Run fixture tests for battery, speed, determinism, and invalid inputs."""
    results: dict[str, Any] = {}
    project_root = Path(__file__).resolve().parents[2]
    engine = AlertEngine(output_dir=Path(tempfile.mkdtemp(prefix="dg_m5_tests_")))

    tracking_csv = project_root / "outputs" / "tracking" / "uav0000086_00000_v_tracking.csv"
    telemetry_csv = project_root / "outputs" / "telemetry" / "uav0000086_00000_v_telemetry.csv"
    detections_csv = project_root / "outputs" / "detections" / "uav0000086_00000_v_detections.csv"
    synced_csv = project_root / "outputs" / "telemetry" / "uav0000086_00000_v_synced_frames.csv"

    first = engine.run(
        tracking_csv,
        telemetry_csv,
        detections_csv,
        synced_csv,
        sequence_id="determinism_a",
    )
    second = engine.run(
        tracking_csv,
        telemetry_csv,
        detections_csv,
        synced_csv,
        sequence_id="determinism_b",
    )
    alerts_a = pd.read_csv(engine.output_dir / "determinism_a_alerts.csv")
    alerts_b = pd.read_csv(engine.output_dir / "determinism_b_alerts.csv")
    results["deterministic_rerun"] = (
        first["status"] == "success"
        and second["status"] == "success"
        and list(alerts_a["alert_id"]) == list(alerts_b["alert_id"])
        and first["alerts_total"] == second["alerts_total"]
    )

    invalid = engine.run(
        tracking_csv=project_root / "outputs" / "tracking" / "missing_tracking.csv",
        telemetry_csv=telemetry_csv,
        detections_csv=detections_csv,
        synced_csv=synced_csv,
        sequence_id="invalid_missing",
    )
    results["invalid_missing_file"] = (
        invalid["status"] == "failed" and invalid["validation_errors"] > 0
    )

    bad_tracking = engine.output_dir / "bad_tracking.csv"
    _write_csv(
        bad_tracking,
        [{"frame_number": 1, "timestamp": 0.0}],
        ["frame_number", "timestamp"],
    )
    invalid_columns = engine.run(
        tracking_csv=bad_tracking,
        telemetry_csv=telemetry_csv,
        detections_csv=detections_csv,
        synced_csv=synced_csv,
        sequence_id="invalid_columns",
    )
    results["invalid_missing_columns"] = (
        invalid_columns["status"] == "failed"
        and "missing columns" in invalid_columns["error"]
    )

    telemetry = pd.read_csv(telemetry_csv)
    tracking = pd.read_csv(tracking_csv)
    detections = pd.read_csv(detections_csv)
    synced = pd.read_csv(synced_csv)

    battery_dir = Path(tempfile.mkdtemp(prefix="dg_m5_battery_"))
    battery_tel = telemetry.copy()
    battery_tel["battery_percent"] = 15.0
    battery_sync = synced.copy()
    battery_sync["battery_percent"] = 15.0
    battery_tel_path = battery_dir / "telemetry.csv"
    battery_sync_path = battery_dir / "synced.csv"
    battery_tel.to_csv(battery_tel_path, index=False)
    battery_sync.to_csv(battery_sync_path, index=False)
    tracking.to_csv(battery_dir / "tracking.csv", index=False)
    detections.to_csv(battery_dir / "detections.csv", index=False)
    battery_engine = AlertEngine(output_dir=battery_dir)
    battery_summary = battery_engine.run(
        battery_dir / "tracking.csv",
        battery_tel_path,
        battery_dir / "detections.csv",
        battery_sync_path,
        sequence_id="battery_fixture",
    )
    battery_alerts = pd.read_csv(battery_dir / "battery_fixture_alerts.csv")
    results["critical_battery"] = (
        battery_summary["status"] == "success"
        and (battery_alerts["event_type"] == "BATTERY_CRITICAL").any()
        and (battery_alerts["severity"] == "CRITICAL").any()
    )

    speed_dir = Path(tempfile.mkdtemp(prefix="dg_m5_speed_"))
    speed_tel = telemetry.copy()
    speed_tel["speed_mps"] = 12.0
    speed_sync = synced.copy()
    speed_sync["speed_mps"] = 12.0
    speed_tel.to_csv(speed_dir / "telemetry.csv", index=False)
    speed_sync.to_csv(speed_dir / "synced.csv", index=False)
    tracking.to_csv(speed_dir / "tracking.csv", index=False)
    detections.to_csv(speed_dir / "detections.csv", index=False)
    speed_engine = AlertEngine(output_dir=speed_dir)
    speed_summary = speed_engine.run(
        speed_dir / "tracking.csv",
        speed_dir / "telemetry.csv",
        speed_dir / "detections.csv",
        speed_dir / "synced.csv",
        sequence_id="speed_fixture",
    )
    speed_alerts = pd.read_csv(speed_dir / "speed_fixture_alerts.csv")
    results["abnormal_speed"] = (
        speed_summary["status"] == "success"
        and (speed_alerts["event_type"] == "TELEMETRY_ANOMALY").any()
        and speed_alerts["explanation"].astype(str).str.contains("speed").any()
    )

    results["all_passed"] = all(bool(value) for value in results.values())
    return results


def _configure_logging() -> None:
    """Configure console logging for the alert engine."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the M5 alert run."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="DroneGuard AI security rules and alert engine",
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
        "--detections-csv",
        type=Path,
        default=project_root / "outputs" / "detections" / "uav0000086_00000_v_detections.csv",
    )
    parser.add_argument(
        "--synced-csv",
        type=Path,
        default=project_root / "outputs" / "telemetry" / "uav0000086_00000_v_synced_frames.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "alerts",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run fixture tests after the primary experiment.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the primary 100-frame alert experiment and optional tests."""
    _configure_logging()
    args = _parse_args()
    engine = AlertEngine(output_dir=args.output_dir)
    summary = engine.run(
        tracking_csv=args.tracking_csv,
        telemetry_csv=args.telemetry_csv,
        detections_csv=args.detections_csv,
        synced_csv=args.synced_csv,
    )
    if args.test:
        test_results = run_self_tests()
        LOGGER.info("Self-test results: %s", test_results)
        if not test_results.get("all_passed"):
            raise SystemExit(1)
    if summary.get("status") != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
