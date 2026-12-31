"""Allowlisted retrieval tools for the DroneGuard AI security analyst."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.alerts.rules import AlertRuleConfig, box_center, point_in_zone
from backend.index.query_engine import FrameQueryEngine
from backend.telemetry.telemetry_simulator import DISCLAIMER as TELEMETRY_DISCLAIMER


ALLOWED_TOOLS = {
    "get_index_overview",
    "list_alerts",
    "get_alert",
    "explain_alert",
    "search_objects",
    "get_track",
    "get_frame",
    "search_time_range",
    "get_telemetry",
}

LIMITATIONS = (
    "This answer is limited to the indexed 100-frame sample of "
    "uav0000086_00000_v, which contains 464 reconstructed frames. "
    "Telemetry values are simulated and are not real drone measurements. "
    "Unique track IDs are not equal to unique people. "
    "The analyst reports only indexed detections, tracks, alerts, and telemetry."
)


def _refs_from_alerts(alerts: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Collect evidence references from alert rows."""
    refs = {
        "alert_ids": [],
        "track_ids": [],
        "frame_numbers": [],
        "timestamps": [],
        "record_ids": [],
    }
    for alert in alerts:
        alert_id = alert.get("alert_id")
        if alert_id:
            refs["alert_ids"].append(str(alert_id))
            refs["record_ids"].append(str(alert_id))
        if alert.get("track_id") is not None:
            refs["track_ids"].append(int(alert["track_id"]))
        if alert.get("frame_number") is not None:
            refs["frame_numbers"].append(int(alert["frame_number"]))
        if alert.get("timestamp") is not None:
            refs["timestamps"].append(float(alert["timestamp"]))
        if alert.get("parent_alert_id"):
            refs["alert_ids"].append(str(alert["parent_alert_id"]))
            refs["record_ids"].append(str(alert["parent_alert_id"]))
    return refs


def _merge_refs(*groups: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Merge evidence-reference dictionaries without duplicates."""
    merged = {
        "alert_ids": [],
        "track_ids": [],
        "frame_numbers": [],
        "timestamps": [],
        "record_ids": [],
    }
    for group in groups:
        for key in merged:
            for value in group.get(key, []):
                if value not in merged[key]:
                    merged[key].append(value)
    merged["frame_numbers"] = sorted(int(v) for v in merged["frame_numbers"] if v is not None)
    merged["timestamps"] = sorted(float(v) for v in merged["timestamps"] if v is not None)
    merged["track_ids"] = sorted({int(v) for v in merged["track_ids"] if v is not None})
    return merged


class AnalystQueryTools:
    """Read-only analyst tools built on FrameQueryEngine."""

    def __init__(self, db_path: str | Path) -> None:
        """Initialize tools against a validated frame index.

        Args:
            db_path: Path to the M6 SQLite index.
        """
        self.engine = FrameQueryEngine(db_path)
        self.db_path = Path(db_path)
        self.rule_config = AlertRuleConfig()
        with self.engine._connect() as connection:
            self.sequence_id = self.engine._sequence_id(connection, None)
            meta = connection.execute("SELECT * FROM index_meta LIMIT 1").fetchone()
        self.index_meta = dict(meta) if meta is not None else {}
        self.limitations = self._limitations_for_sequence(self.sequence_id)
        self._configure_rule_geometry()

    def _limitations_for_sequence(self, sequence_id: str) -> str:
        """Return sequence-specific limitation text."""
        if sequence_id == "uav0000086_00000_v":
            return LIMITATIONS
        indexed = self.index_meta.get("indexed_frames") or self.index_meta.get("max_frames") or 100
        return (
            f"This answer is limited to the indexed {indexed}-frame sample of "
            f"{sequence_id}. Telemetry values are simulated and are not real drone "
            "measurements. Unique track IDs are not equal to unique objects. "
            "The analyst reports only indexed detections, tracks, alerts, and telemetry. "
            "Vehicle authorization cannot be established from a tracking ID alone."
        )

    def _configure_rule_geometry(self) -> None:
        """Align demo zone geometry with the indexed frame size."""
        width = int(self.index_meta.get("frame_width") or self.rule_config.frame_width)
        height = int(self.index_meta.get("frame_height") or self.rule_config.frame_height)
        self.rule_config.frame_width = width
        self.rule_config.frame_height = height
        self.rule_config.restricted_zone = (width // 2, 0, width, height)

    def call(self, tool_name: str, **kwargs: Any) -> dict[str, Any]:
        """Invoke one allowlisted tool. Unknown tools are rejected."""
        if tool_name not in ALLOWED_TOOLS:
            raise ValueError(f"Tool is not allowlisted: {tool_name}")
        method = getattr(self, tool_name)
        return method(**kwargs)

    def get_index_overview(self) -> dict[str, Any]:
        """Return indexed counts, coverage, and limitation metadata."""
        alerts = self.engine.get_alerts()
        span = self.engine.search_by_time_range(0.0, 60.0)
        telemetry = self.engine.get_telemetry(1)
        frames = span["frames"]
        detections = span["detections"]
        tracks = span["tracks"]
        unique_tracks = sorted({int(row["track_id"]) for row in tracks})
        class_names = sorted({str(row["class_name"]) for row in detections})
        class_detection_counts: dict[str, int] = {}
        class_track_counts: dict[str, int] = {}
        for row in detections:
            name = str(row["class_name"])
            class_detection_counts[name] = class_detection_counts.get(name, 0) + 1
        for row in tracks:
            name = str(row["class_name"])
            class_track_counts[name] = class_track_counts.get(name, 0) + 1
        event_counts: dict[str, int] = {}
        severity_counts: dict[str, int] = {}
        for alert in alerts["alerts"]:
            event_counts[str(alert["event_type"])] = event_counts.get(str(alert["event_type"]), 0) + 1
            severity_counts[str(alert["severity"])] = severity_counts.get(str(alert["severity"]), 0) + 1
        tel_rows = span["telemetry"]
        overview = {
            "sequence_id": alerts["sequence_id"],
            "indexed_frames": len(frames),
            "first_frame": frames[0]["frame_number"] if frames else None,
            "last_frame": frames[-1]["frame_number"] if frames else None,
            "first_timestamp": frames[0]["timestamp"] if frames else None,
            "last_timestamp": frames[-1]["timestamp"] if frames else None,
            "detection_count": len(detections),
            "track_observation_count": len(tracks),
            "unique_track_ids": len(unique_tracks),
            "class_detection_counts": class_detection_counts,
            "class_track_counts": class_track_counts,
            "alert_count": alerts["alert_count"],
            "telemetry_count": span["telemetry_count"],
            "class_names": class_names,
            "event_counts": event_counts,
            "severity_counts": severity_counts,
            "battery_min": min(float(row["battery_percent"]) for row in tel_rows) if tel_rows else None,
            "battery_max": max(float(row["battery_percent"]) for row in tel_rows) if tel_rows else None,
            "altitude_min": min(float(row["altitude_m"]) for row in tel_rows) if tel_rows else None,
            "altitude_max": max(float(row["altitude_m"]) for row in tel_rows) if tel_rows else None,
            "speed_min": min(float(row["speed_mps"]) for row in tel_rows) if tel_rows else None,
            "speed_max": max(float(row["speed_mps"]) for row in tel_rows) if tel_rows else None,
            "flight_status": sorted({str(row["flight_status"]) for row in tel_rows}),
            "data_source": (telemetry.get("telemetry") or {}).get("data_source"),
            "telemetry_notes": (telemetry.get("telemetry") or {}).get("notes"),
            "disclaimer": TELEMETRY_DISCLAIMER,
            "limitations": self.limitations,
        }
        refs = _merge_refs(
            _refs_from_alerts(alerts["alerts"]),
            {
                "alert_ids": [],
                "track_ids": unique_tracks[:8],
                "frame_numbers": [overview["first_frame"], overview["last_frame"]],
                "timestamps": [overview["first_timestamp"], overview["last_timestamp"]],
                "record_ids": [f"frames:{overview['indexed_frames']}"],
            },
        )
        return {
            "tool": "get_index_overview",
            "overview": overview,
            "alerts": alerts["alerts"],
            "refs": refs,
        }

    def list_alerts(
        self,
        event_type: str | None = None,
        severity: str | None = None,
        track_id: int | None = None,
        frame_number: int | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> dict[str, Any]:
        """List alerts with optional event, severity, track, frame, or time filters."""
        payload = self.engine.get_alerts(
            frame_number=frame_number,
            start_ts=start_ts,
            end_ts=end_ts,
        )
        alerts = payload["alerts"]
        if event_type:
            alerts = [row for row in alerts if str(row["event_type"]) == str(event_type)]
        if severity:
            alerts = [row for row in alerts if str(row["severity"]) == str(severity).upper()]
        if track_id is not None:
            alerts = [
                row
                for row in alerts
                if row.get("track_id") is not None and int(row["track_id"]) == int(track_id)
            ]
        track_ids = sorted(
            {int(row["track_id"]) for row in alerts if row.get("track_id") is not None}
        )
        return {
            "tool": "list_alerts",
            "event_type": event_type,
            "severity": severity,
            "track_id": track_id,
            "alert_count": len(alerts),
            "track_ids": track_ids,
            "alerts": alerts,
            "refs": _refs_from_alerts(alerts),
        }

    def get_alert(self, alert_id: str) -> dict[str, Any]:
        """Fetch one alert by deterministic alert ID."""
        payload = self.engine.get_alerts()
        matches = [row for row in payload["alerts"] if str(row["alert_id"]) == str(alert_id)]
        return {
            "tool": "get_alert",
            "alert_id": alert_id,
            "found": bool(matches),
            "alert": matches[0] if matches else None,
            "refs": _refs_from_alerts(matches),
        }

    def explain_alert(
        self,
        alert_id: str | None = None,
        track_id: int | None = None,
        event_type: str | None = None,
        severity: str | None = None,
    ) -> dict[str, Any]:
        """Join an alert to track observations, frames, telemetry, and rule evidence."""
        listed = self.list_alerts(
            event_type=event_type,
            severity=severity,
            track_id=track_id,
        )
        alerts = listed["alerts"]
        if alert_id:
            alerts = [row for row in alerts if str(row["alert_id"]) == str(alert_id)]
        explanations = []
        refs = listed["refs"]
        for alert in alerts:
            frame_payload = self.engine.get_frame(int(alert["frame_number"]))
            track_payload = None
            nearby_tracks: list[dict[str, Any]] = []
            zone_evidence: dict[str, Any] | None = None
            if alert.get("track_id") is not None:
                track_payload = self.engine.search_by_track_id(int(alert["track_id"]))
                nearby_tracks = [
                    row
                    for row in track_payload["tracks"]
                    if int(row["frame_number"]) <= int(alert["frame_number"])
                ][- self.rule_config.zone_consecutive_frames :]
                if str(alert["event_type"]) in {
                    "RESTRICTED_ZONE_INTRUSION",
                    "VEHICLE_RESTRICTED_ZONE_INTRUSION",
                }:
                    zone_hits = []
                    for row in nearby_tracks:
                        cx, cy = box_center(row["x1"], row["y1"], row["x2"], row["y2"])
                        zone_hits.append(
                            {
                                "frame_number": int(row["frame_number"]),
                                "timestamp": float(row["timestamp"]),
                                "track_obs_id": f"{alert.get('sequence_id', self.sequence_id)}:{int(row['frame_number'])}:{int(row['track_id'])}",
                                "center_x": round(cx, 2),
                                "center_y": round(cy, 2),
                                "in_zone": point_in_zone(
                                    cx,
                                    cy,
                                    self.rule_config.restricted_zone,
                                ),
                            }
                        )
                    zone_evidence = {
                        "zone_id": self.rule_config.restricted_zone_id,
                        "zone_rect": self.rule_config.restricted_zone,
                        "required_consecutive_frames": self.rule_config.zone_consecutive_frames,
                        "observations": zone_hits,
                    }
            parent = None
            if alert.get("parent_alert_id"):
                parent_payload = self.get_alert(str(alert["parent_alert_id"]))
                parent = parent_payload.get("alert")
            explanations.append(
                {
                    "alert": alert,
                    "rule_id": alert.get("rule_id"),
                    "stored_explanation": alert.get("explanation"),
                    "frame": frame_payload.get("frame"),
                    "frame_tracks": frame_payload.get("tracks"),
                    "telemetry": frame_payload.get("telemetry"),
                    "track_observation_count": (
                        track_payload["observation_count"] if track_payload else 0
                    ),
                    "nearby_tracks": nearby_tracks,
                    "zone_evidence": zone_evidence,
                    "parent_alert": parent,
                    "loiter_medium_seconds": self.rule_config.loiter_medium_seconds,
                    "loiter_high_seconds": self.rule_config.loiter_high_seconds,
                }
            )
            extra_refs = {
                "alert_ids": [str(alert["alert_id"])],
                "track_ids": [int(alert["track_id"])] if alert.get("track_id") is not None else [],
                "frame_numbers": [int(alert["frame_number"])],
                "timestamps": [float(alert["timestamp"])],
                "record_ids": [str(alert["alert_id"])],
            }
            for row in nearby_tracks:
                extra_refs["record_ids"].append(
                    f"{self.sequence_id}:{int(row['frame_number'])}:{int(row['track_id'])}"
                )
                extra_refs["frame_numbers"].append(int(row["frame_number"]))
                extra_refs["timestamps"].append(float(row["timestamp"]))
            if parent:
                extra_refs["alert_ids"].append(str(parent["alert_id"]))
                extra_refs["record_ids"].append(str(parent["alert_id"]))
            refs = _merge_refs(refs, extra_refs)
        return {
            "tool": "explain_alert",
            "alert_count": len(explanations),
            "explanations": explanations,
            "refs": refs,
        }

    def search_objects(self, class_name: str) -> dict[str, Any]:
        """Search M2 detections and M3 tracks separately by class name."""
        payload = self.engine.search_by_class(class_name)
        detections = payload["detections"]
        tracks = payload["tracks"]
        refs = {
            "alert_ids": [],
            "track_ids": sorted({int(row["track_id"]) for row in tracks}),
            "frame_numbers": sorted(
                {int(row["frame_number"]) for row in detections + tracks}
            ),
            "timestamps": sorted({float(row["timestamp"]) for row in tracks}),
            "record_ids": [row["detection_id"] for row in detections[:5]]
            + [
                f"{self.sequence_id}:{int(row['frame_number'])}:{int(row['track_id'])}"
                for row in tracks[:5]
            ],
        }
        return {
            "tool": "search_objects",
            "class_name": payload["class_name"],
            "detection_count": payload["detection_count"],
            "track_count": payload["track_count"],
            "sample_detection_ids": [row["detection_id"] for row in detections[:5]],
            "sample_track_obs_ids": [
                f"{self.sequence_id}:{int(row['frame_number'])}:{int(row['track_id'])}"
                for row in tracks[:5]
            ],
            "refs": refs,
        }

    def get_track(self, track_id: int) -> dict[str, Any]:
        """Return observations and alerts for one tracking ID."""
        payload = self.engine.search_by_track_id(int(track_id))
        tracks = payload["tracks"]
        refs = _merge_refs(
            _refs_from_alerts(payload["alerts"]),
            {
                "alert_ids": [],
                "track_ids": [int(track_id)] if tracks or payload["alerts"] else [int(track_id)],
                "frame_numbers": [int(row["frame_number"]) for row in tracks],
                "timestamps": [float(row["timestamp"]) for row in tracks],
                "record_ids": [
                    f"{self.sequence_id}:{int(row['frame_number'])}:{int(row['track_id'])}"
                    for row in tracks[:8]
                ],
            },
        )
        return {
            "tool": "get_track",
            "track_id": int(track_id),
            "observation_count": payload["observation_count"],
            "alert_count": payload["alert_count"],
            "first_frame": tracks[0]["frame_number"] if tracks else None,
            "last_frame": tracks[-1]["frame_number"] if tracks else None,
            "first_timestamp": tracks[0]["timestamp"] if tracks else None,
            "last_timestamp": tracks[-1]["timestamp"] if tracks else None,
            "tracks": tracks,
            "alerts": payload["alerts"],
            "refs": refs,
        }

    def get_frame(self, frame_number: int) -> dict[str, Any]:
        """Return detections, tracks, telemetry, and alerts for one frame."""
        payload = self.engine.get_frame(int(frame_number))
        refs = _merge_refs(
            _refs_from_alerts(payload.get("alerts") or []),
            {
                "alert_ids": [],
                "track_ids": [int(row["track_id"]) for row in payload.get("tracks") or []],
                "frame_numbers": [int(frame_number)],
                "timestamps": (
                    [float(payload["frame"]["timestamp"])] if payload.get("frame") else []
                ),
                "record_ids": [
                    row["detection_id"] for row in (payload.get("detections") or [])[:5]
                ],
            },
        )
        payload["tool"] = "get_frame"
        payload["detection_count"] = len(payload.get("detections") or [])
        payload["track_count"] = len(payload.get("tracks") or [])
        payload["alert_count"] = len(payload.get("alerts") or [])
        payload["refs"] = refs
        return payload

    def search_time_range(self, start_ts: float, end_ts: float) -> dict[str, Any]:
        """Return indexed records in an inclusive timestamp range."""
        payload = self.engine.search_by_time_range(float(start_ts), float(end_ts))
        frames = payload["frames"]
        refs = _merge_refs(
            _refs_from_alerts(payload["alerts"]),
            {
                "alert_ids": [],
                "track_ids": sorted({int(row["track_id"]) for row in payload["tracks"]}),
                "frame_numbers": [int(row["frame_number"]) for row in frames],
                "timestamps": [float(row["timestamp"]) for row in frames],
                "record_ids": [
                    f"frame:{int(row['frame_number'])}" for row in frames[:8]
                ],
            },
        )
        payload["tool"] = "search_time_range"
        payload["refs"] = refs
        payload["first_frame"] = frames[0]["frame_number"] if frames else None
        payload["last_frame"] = frames[-1]["frame_number"] if frames else None
        return payload

    def get_telemetry(
        self,
        frame_number: int | None = None,
        timestamp: float | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> dict[str, Any]:
        """Return simulated telemetry for one frame or a timestamp range."""
        if frame_number is None and timestamp is not None:
            span = self.engine.search_by_time_range(float(timestamp), float(timestamp))
            frames = span.get("frames") or []
            if len(frames) == 1:
                frame_number = int(frames[0]["frame_number"])
            else:
                return {
                    "tool": "get_telemetry",
                    "frame_number": None,
                    "timestamp": float(timestamp),
                    "found": False,
                    "telemetry": None,
                    "disclaimer": TELEMETRY_DISCLAIMER,
                    "refs": {
                        "alert_ids": [],
                        "track_ids": [],
                        "frame_numbers": [],
                        "timestamps": [float(timestamp)],
                        "record_ids": [],
                    },
                }
        if frame_number is not None:
            payload = self.engine.get_telemetry(int(frame_number))
            telemetry = payload.get("telemetry")
            refs = {
                "alert_ids": [],
                "track_ids": [],
                "frame_numbers": [int(frame_number)],
                "timestamps": [float(telemetry["timestamp"])] if telemetry else [],
                "record_ids": [f"telemetry:{int(frame_number)}"] if telemetry else [],
            }
            return {
                "tool": "get_telemetry",
                "frame_number": int(frame_number),
                "found": payload["found"],
                "telemetry": telemetry,
                "disclaimer": TELEMETRY_DISCLAIMER,
                "refs": refs,
            }
        if start_ts is None or end_ts is None:
            raise ValueError("Provide frame_number or start_ts and end_ts")
        span = self.engine.search_by_time_range(float(start_ts), float(end_ts))
        rows = span["telemetry"]
        return {
            "tool": "get_telemetry",
            "start_ts": float(start_ts),
            "end_ts": float(end_ts),
            "telemetry_count": len(rows),
            "telemetry": rows,
            "disclaimer": TELEMETRY_DISCLAIMER,
            "refs": {
                "alert_ids": [],
                "track_ids": [],
                "frame_numbers": [int(row["frame_number"]) for row in rows],
                "timestamps": [float(row["timestamp"]) for row in rows],
                "record_ids": [f"telemetry:{int(row['frame_number'])}" for row in rows[:8]],
            },
        }
