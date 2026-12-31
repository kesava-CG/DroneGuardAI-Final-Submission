"""Constants and helpers for the Synthetic Drone Demo.

This module supplies the names that the reused rule engine, tools and analyst expect, with
fully simulated provenance. It has no paths to any dataset or stored output.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config" / "synthetic_demo"
SCENARIO_PATH = CONFIG_DIR / "scenario.json"
DB_PATH = None  # The demo is held in memory.

SOURCE_TYPE = "SIMULATED"
ORIGIN = "SYNTHETIC_DEMO_GENERATOR"
DISCLAIMER = "SIMULATED DATA: synthetic drone demo with text-described frames. No real footage is used."
SCENE_NOTE = ("The property, frames, detections, tracks, zones, authorizations, telemetry and alerts are all "
              "fictional and generated from a fixed script.")
TRACK_NOTE = "Demo track IDs label fictional objects in this script and identify no one."
TIME_NOTE = "Frame numbers are the only time reference. The demo has no clock times or durations."

PROVENANCE = {"footage": SOURCE_TYPE, "evidence": SOURCE_TYPE, "event": SOURCE_TYPE,
              "zone": SOURCE_TYPE, "authorization": SOURCE_TYPE, "telemetry": SOURCE_TYPE}

SEVERITIES = ("INFO", "LOW", "MEDIUM", "HIGH")
CLASSES = ("person", "car")
CLASS_LABELS = {"person": "person", "car": "vehicle"}
FLIGHT_STATUSES = ("TAKEOFF", "PATROL", "HOVER", "RETURN")
MONITORING_STATUSES = ("STARTING", "MONITORING", "COMPLETE")

# Same event types and categories as the reused engine, worded for synthetic input.
EVENT_TYPES = {
    "PERSON_ZONE_INTRUSION": ("simulated_security", "A demo person track moved from outside into a fictional restricted zone."),
    "VEHICLE_ZONE_INTRUSION": ("simulated_security", "A demo vehicle track moved from outside into a fictional restricted zone without a valid simulated permit."),
    "ZONE_OCCUPANCY_OBSERVED": ("simulated_observation", "A demo track was observed inside a fictional restricted zone without an observed crossing. This is not an intrusion."),
    "SIMULATED_UNVERIFIED_VEHICLE": ("simulated_security", "No valid simulated authorization is assigned to this demo vehicle track in a fictional monitored area."),
    "POTENTIAL_PERSON_LOITERING": ("simulated_security", "One demo person track stayed nearly stationary in a fictional zone for the configured number of frames."),
    "TRACKING_CONTINUITY_LOST": ("tracking_diagnostic", "Tracker diagnostic: the script stopped reporting this demo track ID. It is not a security breach."),
    "RESTRICTED_AREA_OCCUPANCY": ("simulated_security", "Several demo person tracks were inside a fictional restricted zone together. It implies no intent."),
}
EVENT_LABELS = {
    "PERSON_ZONE_INTRUSION": "Person entered restricted zone",
    "VEHICLE_ZONE_INTRUSION": "Vehicle entered restricted zone",
    "ZONE_OCCUPANCY_OBSERVED": "Observed inside restricted zone",
    "SIMULATED_UNVERIFIED_VEHICLE": "Unverified vehicle",
    "POTENTIAL_PERSON_LOITERING": "Potential loitering",
    "TRACKING_CONTINUITY_LOST": "Tracking continuity lost",
    "RESTRICTED_AREA_OCCUPANCY": "Multiple people in restricted zone",
}

ID_PATTERNS = {
    "zone": re.compile(r"^SIM-ZONE-[A-Z0-9-]+$"),
    "vehicle": re.compile(r"^SIM-VEH-\d{3}$"),
    "registration": re.compile(r"^SIM-REG-\d{4}$"),
    "pass": re.compile(r"^SIM-PASS-\d{3}$"),
    "unit": re.compile(r"^SIM-UNIT-[A-Z0-9-]+$"),
    "rule": re.compile(r"^SIM-RULE-[A-Z0-9-]+$"),
    "drone": re.compile(r"^SIM-DRONE-\d{2}$"),
}

REQUIRED_EVENT_FIELDS = ("event_id", "event_type", "severity", "frame_number", "pred_track_id", "track_id",
                         "zone_id", "evidence", "evidence_ids", "rule_id", "rule", "thresholds", "provenance",
                         "source_type")


class ValidationError(ValueError):
    """Invalid scenario or query."""


class StaleAssignmentError(ValidationError):
    """Scenario assignments were written for different observations."""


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


def track_ref(pred_track_id: int) -> str:
    return f"SIM-TRK-{int(pred_track_id):02d}"


def event_ref(n: int) -> str:
    return f"SIM-EVT-{int(n):04d}"


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def simulated(record: dict[str, Any]) -> dict[str, Any]:
    return {**record, "source_type": SOURCE_TYPE}
