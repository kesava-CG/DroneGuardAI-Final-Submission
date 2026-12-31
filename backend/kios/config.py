"""Configuration, provenance, and disclaimers for the KIOS pilot."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "kios" / "pilot"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "kios"
WEIGHTS_PATH = PROJECT_ROOT / "models" / "yolo11n.pt"

PUBLIC_CLIP_ID = "KIOS-CLIP-06"
# Git-ignored local mapping from the public identifier to the original dataset clip.
PRIVATE_MAP_PATH = PROJECT_ROOT / "local" / "private_clip_map.json"


def private_clip(path: Path = PRIVATE_MAP_PATH) -> dict[str, Any]:
    """Return the local mapping entry, or an empty dict when it is absent."""
    path = Path(path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(PUBLIC_CLIP_ID, {})


_PRIVATE = private_clip()

# KIOS label -> (COCO class id, COCO class name)
CLASS_MAP: dict[str, tuple[int, str]] = {"Human": (0, "person"), "Car": (2, "car")}
TARGET_CLASSES: dict[int, str] = {cid: name for cid, name in CLASS_MAP.values()}
CLASS_NAMES: tuple[str, ...] = tuple(TARGET_CLASSES.values())

ASSUMED_PLAYBACK_FPS = 24.0
FPS_NOTICE = (
    "Source frame rate unavailable. Playback rate of 24 FPS is assumed and does not "
    "represent verified capture timing."
)
TIME_REFERENCE_NOTE = (
    "frame_number (1-based) is the authoritative time reference. Any 'timestamp' or 'fps' "
    "column inherited from the M3-M6 schema is derived from the assumed playback rate."
)
SCENE_NOTE = (
    "Real KIOS footage of a parking area recorded by a DJI Mavic 3M. It is not "
    "apartment-specific footage and has no connection to DroneGuard's simulated "
    "apartment-security scenarios."
)
TELEMETRY_DISCLAIMER = (
    "Simulated telemetry for pipeline testing only. The KIOS dataset provides no flight "
    "telemetry; these values are synthetic and are not measurements from the recorded flight."
)
ALERT_DISCLAIMER = (
    "Demo alert from generic DroneGuard rules applied to real KIOS parking-area footage with "
    "simulated telemetry. The zone is an arbitrary image region, the dataset has no event "
    "labels, and this is not a real security event."
)
ALERT_POLICY_NOTE = (
    "Duration-based rules (loitering, vehicle dwell, continuous presence) are disabled for "
    "KIOS because real elapsed time is unknown. Only frame-based rules are evaluated."
)
ID_NOTE = (
    "gt_track_id comes from the Pascal annotations and is used only for evaluation. "
    "track_id / pred_track_id is assigned by ByteTrack. Equal numbers carry no shared meaning."
)

ATTRIBUTION = {
    "title": "Aerial Dataset for Car and Person Detection",
    "creators": ["Alexandros Vasileiadis", "Antonis Savva", "Christos Kyrkou"],
    "affiliation": "KIOS Research and Innovation Center of Excellence",
    "publisher": "Zenodo",
    "publication_date": "2026-07-06",
    "doi": "10.5281/zenodo.21216709",
    "url": "https://doi.org/10.5281/zenodo.21216709",
    "record_url": "https://zenodo.org/records/21216709",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "citation": (
        "Vasileiadis, A., Savva, A., & Kyrkou, C. (2026). Aerial Dataset for Car and Person "
        "Detection [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.21216709"
    ),
    "funding": "European Commission grant 101168067 (GuardAI)",
    "modifications": (
        "Frames were reassembled into an MP4 at an assumed playback rate, annotations were "
        "converted to DroneGuard's evaluation format, and detections and tracks were overlaid "
        "in visualizations. The dataset creators do not endorse this project."
    ),
}


@dataclass(frozen=True)
class KiosConfig:
    sequence_id: str = _PRIVATE.get("original_sequence_id", PUBLIC_CLIP_ID)
    source_archive: str = "40m-random-walking.zip"
    source_clip: str = _PRIVATE.get("original_clip", PUBLIC_CLIP_ID)
    annotation_archive: str = "PASCAL.zip"
    annotation_folder: str = "PASCAL/06D"
    frames_dir: Path = DATA_ROOT / "frames"
    annotations_dir: Path = DATA_ROOT / "annotations"
    output_dir: Path = OUTPUT_ROOT
    width: int = 1920
    height: int = 1080
    expected_frames: int | None = 1026
    expected_boxes: dict[str, int] = field(default_factory=lambda: {"person": 15233, "car": 50379})
    expected_tracks: int | None = 65
    nominal_altitude_m: float = 40.0
    playback_fps: float = ASSUMED_PLAYBACK_FPS
    conf: float = 0.25
    nms_iou: float = 0.45
    map_conf: float = 0.001
    eval_iou: float = 0.5
    moving_car_min_displacement_px: float = 50.0


def playback_timestamp(frame_number: int, fps: float = ASSUMED_PLAYBACK_FPS) -> float:
    """Compatibility timestamp for the M3-M6 schema; not real capture time."""
    return round((int(frame_number) - 1) / float(fps), 4)


def timing_metadata(config: KiosConfig) -> dict[str, Any]:
    return {
        "source_fps": None,
        "source_fps_available": False,
        "assumed_playback_fps": config.playback_fps,
        "playback_fps_is_assumed": True,
        "authoritative_time_reference": "frame_number",
        "notice": FPS_NOTICE,
        "note": TIME_REFERENCE_NOTE,
    }


def dataset_metadata(config: KiosConfig) -> dict[str, Any]:
    return {
        "sequence_id": config.sequence_id,
        "data_origin": "real_kios_observations",
        "is_apartment_footage": False,
        "scene_note": SCENE_NOTE,
        "source": {
            "image_archive": config.source_archive,
            "clip": config.source_clip,
            "annotation_archive": config.annotation_archive,
            "annotation_folder": config.annotation_folder,
            "platform": "DJI Mavic 3M (RGB)",
            "nominal_altitude_m": config.nominal_altitude_m,
        },
        "image": {"width": config.width, "height": config.height},
        "frame_numbering": "pipeline frame_number = KIOS frame index + 1",
        "class_map": {k: {"coco_id": c, "name": n} for k, (c, n) in CLASS_MAP.items()},
        "timing": timing_metadata(config),
        "attribution": ATTRIBUTION,
        "id_note": ID_NOTE,
        "disclaimers": {
            "telemetry": TELEMETRY_DISCLAIMER,
            "alerts": ALERT_DISCLAIMER,
            "alert_policy": ALERT_POLICY_NOTE,
        },
    }
