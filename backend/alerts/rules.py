"""Deterministic security rule definitions and helpers for DroneGuard AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


DISCLAIMER = (
    "Demo alert generated from VisDrone video analytics and simulated telemetry. "
    "This is not real-world security intelligence and does not represent actual "
    "VisDrone flight measurements or a certified security assessment."
)

VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}
SEVERITY_ORDER = {
    "INFO": 0,
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


@dataclass
class AlertRuleConfig:
    """Configurable thresholds for the M5 demo security rules."""

    fps: float = 24.0
    frame_width: int = 1344
    frame_height: int = 756
    restricted_zone_id: str = "demo_restricted_zone"
    restricted_zone: tuple[int, int, int, int] = (672, 0, 1344, 756)
    zone_consecutive_frames: int = 3
    loiter_medium_seconds: float = 3.0
    loiter_high_seconds: float = 4.0
    gap_tolerance_frames: int = 12
    vehicle_dwell_seconds: float = 3.0
    vehicle_cell_size: int = 128
    battery_low_percent: float = 30.0
    battery_critical_percent: float = 20.0
    max_speed_mps: float = 8.0
    min_altitude_m: float = 5.0
    max_altitude_m: float = 80.0
    max_heading_delta_deg: float = 45.0
    max_speed_delta_mps: float = 3.0
    clear_frames: int = 12
    drone_id: str = "droneguard-sim-01"
    person_only_person_rules: bool = False
    enable_vehicle_track_rules: bool = False
    authorization_reference: str = ""
    authorized_identities: tuple[str, ...] = ()
    trusted_vehicle_identities: tuple[tuple[int, str], ...] = ()
    authorization_is_simulated: bool = False
    left_zone: tuple[int, int, int, int] | None = None
    right_zone: tuple[int, int, int, int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def make_alert_id(
    rule_id: str,
    entity_id: str,
    zone_id: str,
    timestamp: float,
    severity: str,
) -> str:
    """Build a deterministic alert ID from rule, entity, zone, time, and severity."""
    return (
        f"{rule_id}:{entity_id}:{zone_id}:"
        f"{float(timestamp):.4f}:{severity}"
    )


def box_center(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    """Return the center point of a bounding box."""
    return ((float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0)


def point_in_zone(
    x: float,
    y: float,
    zone: tuple[int, int, int, int],
) -> bool:
    """Return True when a point lies inside an axis-aligned zone."""
    x1, y1, x2, y2 = zone
    return x1 <= x <= x2 and y1 <= y <= y2


def heading_delta_deg(previous: float, current: float) -> float:
    """Return the smallest absolute heading change in degrees."""
    delta = abs(float(current) - float(previous)) % 360.0
    return min(delta, 360.0 - delta)


def interval_duration_seconds(
    first_timestamp: float,
    last_timestamp: float,
    fps: float,
) -> float:
    """Return inclusive duration for a continuous observation interval."""
    if fps <= 0:
        fps = 24.0
    return float(last_timestamp) - float(first_timestamp) + (1.0 / fps)


def gap_frames(previous_frame: int, current_frame: int) -> int:
    """Return the number of unobserved frames between two observations."""
    return max(0, int(current_frame) - int(previous_frame) - 1)
