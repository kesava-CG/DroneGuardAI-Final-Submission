"""Constants, paths and shared helpers for the KIOS simulation layer."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from backend.kios.config import (ASSUMED_PLAYBACK_FPS, ATTRIBUTION, FPS_NOTICE, PUBLIC_CLIP_ID, KiosConfig,
                                 private_clip)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config" / "kios_sim"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "kios_sim" / "v1-public"
DB_NAME = "kios_sim.sqlite"
EVAL_DB_NAME = "kios_eval.sqlite"
VIDEO_NAME = "kios_playback.mp4"
DB_PATH = OUTPUT_DIR / DB_NAME

_KIOS = KiosConfig()
_PRIVATE = private_clip()
SEQUENCE_ID = PUBLIC_CLIP_ID
# Original identifier of the local source files. Never written to any output.
SOURCE_SEQUENCE_ID = _PRIVATE.get("original_sequence_id")
SOURCE_DB = (PROJECT_ROOT / _PRIVATE["source_db"] if "source_db" in _PRIVATE
             else _KIOS.output_dir / "index" / f"{SEQUENCE_ID}_frame_index.sqlite")
SOURCE_TRACKS = (PROJECT_ROOT / _PRIVATE["source_tracks"] if "source_tracks" in _PRIVATE
                 else _KIOS.output_dir / "tracking" / f"{SEQUENCE_ID}_tracking.csv")
SOURCE_FRAMES = _KIOS.frames_dir

SOURCE_TYPE = "SIMULATED"
DISCLAIMER = "SIMULATED SECURITY EVENTS ON REAL KIOS DRONE FOOTAGE."
SCENE_NOTE = ("The footage is real KIOS drone video of a parking area. It does not depict an apartment "
              "complex. Zones, policies, vehicles in the registry, authorizations and events are fictional.")
TRACK_NOTE = "Predicted track IDs are tracker labels. One person or vehicle can receive several IDs."
PLAYBACK_FPS = ASSUMED_PLAYBACK_FPS

PROVENANCE = {
    "footage": "REAL_KIOS_FOOTAGE",
    "evidence": "MODEL_PREDICTION",
    "event": "SIMULATED",
    "zone": "SIMULATED",
    "authorization": "SIMULATED",
    "evaluation": "EVALUATION_ONLY",
}

SEVERITIES = ("INFO", "LOW", "MEDIUM", "HIGH")
CLASSES = ("person", "car")
ZONE_KINDS = ("parking", "restricted", "entry_exit", "pedestrian")

# event type -> (category, meaning)
EVENT_TYPES = {
    "PERSON_ZONE_INTRUSION": ("simulated_security", "Observed outside-to-inside crossing of a fictional restricted zone by a predicted person track."),
    "VEHICLE_ZONE_INTRUSION": ("simulated_security", "Observed outside-to-inside crossing of a fictional restricted zone by a predicted car track without a valid simulated permit."),
    "ZONE_OCCUPANCY_OBSERVED": ("simulated_observation", "A predicted track was observed inside a fictional restricted zone without an observed crossing. This is not an intrusion."),
    "SIMULATED_UNVERIFIED_VEHICLE": ("simulated_security", "No valid simulated authorization is assigned to this predicted car track. It says nothing about the real vehicle."),
    "POTENTIAL_PERSON_LOITERING": ("simulated_security", "One predicted person track stayed nearly stationary in a fictional zone for the configured number of frames."),
    "TRACKING_CONTINUITY_LOST": ("tracking_diagnostic", "Tracking-system diagnostic: the tracker stopped reporting this ID. It is not a physical disappearance or a security breach."),
    "RESTRICTED_AREA_OCCUPANCY": ("simulated_security", "Simulated occupancy monitoring: several predicted person tracks were inside a fictional restricted zone together. It is not proof of suspicious intent."),
}

AUTH_STATUSES = ("SIMULATED_AUTHORIZED", "SIMULATED_NO_ASSIGNMENT", "SIMULATED_EXPIRED",
                 "SIMULATED_NOT_YET_VALID", "SIMULATED_ZONE_NOT_PERMITTED")

ID_PATTERNS = {
    "zone": re.compile(r"^SIM-ZONE-[A-Z0-9-]+$"),
    "vehicle": re.compile(r"^SIM-VEH-\d{3}$"),
    "registration": re.compile(r"^SIM-REG-\d{4}$"),
    "pass": re.compile(r"^SIM-PASS-\d{3}$"),
    "unit": re.compile(r"^SIM-UNIT-[A-Z0-9-]+$"),
    "rule": re.compile(r"^SIM-RULE-[A-Z0-9-]+$"),
    "drone": re.compile(r"^SIM-DRONE-\d{2}$"),
}


class ValidationError(ValueError):
    """Invalid configuration or query."""


class StaleAssignmentError(ValidationError):
    """Scenario assignments were written for different predictions."""


def track_ref(pred_track_id: int) -> str:
    return f"P-{int(pred_track_id)}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def simulated(record: dict[str, Any]) -> dict[str, Any]:
    return {**record, "source_type": SOURCE_TYPE}
