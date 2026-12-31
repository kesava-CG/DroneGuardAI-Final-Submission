"""Shared constants, paths and validation for the apartment simulator."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.alerts.rules import SEVERITY_ORDER

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config" / "apartment"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "apartment_sim" / "v1"
DB_PATH = OUTPUT_DIR / "apartment_scenarios.sqlite"

SOURCE_TYPE = "SIMULATED"
SIMULATION_DISCLAIMER = (
    "SIMULATED DATA: synthetic apartment scenario with fictional entities. "
    "Not derived from real footage."
)
SAMPLING_NOTE = (
    "Frames are compact text samples taken at fixed intervals (typically 10-120 seconds) "
    "inside scheduled patrol windows. They are not continuous real-time video, and the "
    "gaps between patrol windows contain no records."
)
ANSWER_LABEL = "[SIMULATED DATA]"

VEHICLE_CLASSES = ("bicycle", "car", "motorcycle", "bus", "truck")
OBJECT_CLASSES = ("person",) + VEHICLE_CLASSES
ROLES = ("resident", "visitor", "service", "unverified")
SEVERITIES = tuple(sorted(SEVERITY_ORDER, key=SEVERITY_ORDER.get))
FLIGHT_STATUSES = ("TAKEOFF", "PATROL", "HOVER", "RETURN_TO_DOCK", "DOCKED")
REGISTRATION_RE = re.compile(r"^SIM-REG-\d{4}$")

ALERT_REQUIRED_FIELDS = (
    "alert_id",
    "event_type",
    "severity",
    "timestamp",
    "zone_id",
    "entity_id",
    "evidence_frames",
    "explanation",
    "recommended_action",
    "simulation_disclaimer",
)


class ValidationError(ValueError):
    """Raised when simulator input is malformed."""


def simulated(record: dict[str, Any]) -> dict[str, Any]:
    """Stamp a record as synthetic."""
    record["source_type"] = SOURCE_TYPE
    record["simulation_disclaimer"] = SIMULATION_DISCLAIMER
    return record


def category_of(object_class: str) -> str:
    if object_class == "person":
        return "person"
    if object_class in VEHICLE_CLASSES:
        return "vehicle"
    return "drone" if object_class == "drone" else "none"


def severity_rank(severity: str) -> int:
    if severity not in SEVERITY_ORDER:
        raise ValidationError(f"Unknown severity: {severity!r}")
    return SEVERITY_ORDER[severity]


def severities_at_least(minimum: str) -> list[str]:
    rank = severity_rank(minimum)
    return [s for s in SEVERITIES if SEVERITY_ORDER[s] >= rank]


def parse_clock(value: str) -> int:
    """Convert HH:MM or HH:MM:SS to seconds after midnight."""
    match = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", str(value).strip())
    if not match:
        raise ValidationError(f"Invalid clock time: {value!r}")
    hours, minutes, seconds = int(match[1]), int(match[2]), int(match[3] or 0)
    if hours == 24 and minutes == 0 and seconds == 0:
        return 86400
    if hours > 23 or minutes > 59 or seconds > 59:
        raise ValidationError(f"Invalid clock time: {value!r}")
    return hours * 3600 + minutes * 60 + seconds


def format_clock(seconds: int, with_seconds: bool = False) -> str:
    seconds = int(seconds)
    text = f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}"
    return f"{text}:{seconds % 60:02d}" if with_seconds else text


def in_window(second: int, window: list[str] | tuple[str, str]) -> bool:
    """Half-open time window that may wrap past midnight."""
    start, end = parse_clock(window[0]), parse_clock(window[1])
    if start <= end:
        return start <= second < end
    return second >= start or second < end


def parse_timestamp(value: str) -> datetime:
    try:
        stamp = datetime.fromisoformat(str(value))
    except ValueError as exc:
        raise ValidationError(f"Invalid timestamp: {value!r}") from exc
    if stamp.tzinfo is None:
        raise ValidationError(f"Timestamp needs a UTC offset: {value!r}")
    return stamp


def second_of_day(stamp: datetime) -> int:
    return stamp.hour * 3600 + stamp.minute * 60 + stamp.second


def validate_frame(frame: dict[str, Any], zone_ids: set[str]) -> None:
    """Validate one streamed frame before the rule engine sees it."""
    for key in ("scenario_id", "frame_number", "timestamp", "zone_id", "telemetry", "observations"):
        if key not in frame:
            raise ValidationError(f"Frame is missing {key!r}")
    if not isinstance(frame["frame_number"], int) or frame["frame_number"] < 1:
        raise ValidationError("frame_number must be a positive integer")
    parse_timestamp(frame["timestamp"])
    if frame["zone_id"] not in zone_ids:
        raise ValidationError(f"Unknown zone: {frame['zone_id']!r}")
    if frame.get("source_type", SOURCE_TYPE) != SOURCE_TYPE:
        raise ValidationError("The apartment engine only accepts SIMULATED frames")
    telemetry = frame["telemetry"]
    for key in ("drone_id", "flight_status", "battery_percent", "altitude_m", "speed_mps",
                "link_quality", "gps_satellites"):
        if key not in telemetry:
            raise ValidationError(f"Telemetry is missing {key!r}")
    if telemetry["flight_status"] not in FLIGHT_STATUSES:
        raise ValidationError(f"Unknown flight status: {telemetry['flight_status']!r}")
    if not 0 <= telemetry["battery_percent"] <= 100:
        raise ValidationError("battery_percent must be within 0-100")
    seen: set[str] = set()
    for obs in frame["observations"]:
        for key in ("simulated_track_id", "object_class", "zone_id"):
            if not obs.get(key):
                raise ValidationError(f"Observation is missing {key!r}")
        if obs["object_class"] not in OBJECT_CLASSES:
            raise ValidationError(f"Unknown object class: {obs['object_class']!r}")
        if obs["zone_id"] not in zone_ids:
            raise ValidationError(f"Unknown zone: {obs['zone_id']!r}")
        if obs["simulated_track_id"] in seen:
            raise ValidationError(f"Duplicate track in frame: {obs['simulated_track_id']}")
        seen.add(obs["simulated_track_id"])
        if obs.get("crossing") not in (None, "entry", "exit"):
            raise ValidationError(f"Unknown crossing: {obs.get('crossing')!r}")
        registration = (obs.get("attributes") or {}).get("registration")
        if registration and not REGISTRATION_RE.match(registration):
            raise ValidationError("Registration labels must be fictional (SIM-REG-####)")
