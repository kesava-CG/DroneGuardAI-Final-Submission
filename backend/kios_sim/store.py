"""Separate SQLite store for the simulation layer."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from backend.kios_sim.schema import (ATTRIBUTION, DISCLAIMER, EVENT_TYPES, FPS_NOTICE, PLAYBACK_FPS, PROVENANCE,
                                     SCENE_NOTE, SOURCE_TYPE, TRACK_NOTE, canonical)

SIM = "source_type TEXT NOT NULL CHECK (source_type = 'SIMULATED')"
SCHEMA = f"""
PRAGMA foreign_keys = ON;
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE provenance (component TEXT PRIMARY KEY, origin TEXT NOT NULL, description TEXT NOT NULL);
CREATE TABLE tracks (pred_track_id INTEGER PRIMARY KEY, class_name TEXT NOT NULL, first_frame INTEGER NOT NULL,
    last_frame INTEGER NOT NULL, observations INTEGER NOT NULL, gaps TEXT NOT NULL, mean_confidence REAL,
    displacement_px REAL, origin TEXT NOT NULL CHECK (origin = 'MODEL_PREDICTION'));
CREATE TABLE observations (obs_id TEXT PRIMARY KEY, frame_number INTEGER NOT NULL,
    pred_track_id INTEGER NOT NULL REFERENCES tracks, confidence REAL NOT NULL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL, UNIQUE (pred_track_id, frame_number));
CREATE INDEX idx_obs_frame ON observations(frame_number);
CREATE TABLE zones (zone_id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, color TEXT, polygon TEXT NOT NULL, aliases TEXT NOT NULL, {SIM});
CREATE TABLE grants (authorization_ref TEXT PRIMARY KEY, grant_type TEXT NOT NULL, sim_vehicle_id TEXT NOT NULL,
    record TEXT NOT NULL, {SIM});
CREATE TABLE assignments (pred_track_id INTEGER PRIMARY KEY REFERENCES tracks,
    authorization_ref TEXT NOT NULL REFERENCES grants, {SIM});
CREATE TABLE auth_checks (pred_track_id INTEGER NOT NULL REFERENCES tracks, zone_id TEXT NOT NULL REFERENCES zones,
    checked_frame INTEGER NOT NULL, status TEXT NOT NULL, authorization_ref TEXT REFERENCES grants,
    sim_vehicle_id TEXT, grant_type TEXT, {SIM});
CREATE TABLE stays (pred_track_id INTEGER NOT NULL REFERENCES tracks, zone_id TEXT NOT NULL REFERENCES zones,
    start_frame INTEGER NOT NULL, end_frame INTEGER NOT NULL, observed_frames INTEGER NOT NULL, entry_mode TEXT NOT NULL, {SIM});
CREATE TABLE events (event_id TEXT PRIMARY KEY, event_type TEXT NOT NULL, category TEXT NOT NULL, severity TEXT NOT NULL,
    pred_track_id INTEGER NOT NULL REFERENCES tracks, class_name TEXT NOT NULL, zone_id TEXT NOT NULL REFERENCES zones,
    trigger_frame INTEGER NOT NULL, start_frame INTEGER NOT NULL, end_frame INTEGER NOT NULL,
    evidence_frame INTEGER NOT NULL, rule_id TEXT NOT NULL, rule_version TEXT NOT NULL, record TEXT NOT NULL, {SIM},
    CHECK (start_frame <= trigger_frame AND trigger_frame <= end_frame));
CREATE TABLE evidence (evidence_id TEXT PRIMARY KEY, event_id TEXT NOT NULL REFERENCES events,
    obs_id TEXT NOT NULL REFERENCES observations, role TEXT NOT NULL);
CREATE TABLE sim_telemetry (frame_number INTEGER PRIMARY KEY, drone_id TEXT NOT NULL, flight_status TEXT NOT NULL,
    altitude_m REAL, battery_percent REAL, link_quality_percent REAL, gps_satellites INTEGER, {SIM});
"""

COMPONENTS = [
    ("footage", PROVENANCE["footage"], "Real KIOS drone frames of a parking area."),
    ("tracks", PROVENANCE["evidence"], "Saved YOLO11n detections linked by ByteTrack."),
    ("evidence", PROVENANCE["evidence"], "Predicted boxes and confidences cited by events."),
    ("zones", SOURCE_TYPE, "Fictional polygons drawn over the footage."),
    ("authorization", SOURCE_TYPE, "Fictional registry, passes and hand-authored assignments."),
    ("events", SOURCE_TYPE, "Output of fictional rules applied to predicted tracks."),
    ("telemetry", SOURCE_TYPE, "Synthetic drone telemetry."),
]


def _insert(con, table, rows):
    if rows:
        cols = list(rows[0])
        con.executemany(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                        [[r[c] for c in cols] for r in rows])


def write_store(path: Path, pred, fx, result) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    meta = {"sequence_id": pred.sequence_id, "frames": pred.frames, "width": pred.width, "height": pred.height,
            "prediction_sha256": pred.checksum, "fixtures_sha256": fx.checksum,
            "policy_version": fx.policies["policy_version"], "policies": fx.policies,
            "scenario_id": fx.raw["scenario_assignments"]["scenario_id"],
            "disclaimer": DISCLAIMER, "scene_note": SCENE_NOTE, "track_note": TRACK_NOTE, "fps_notice": FPS_NOTICE,
            "assumed_playback_fps": PLAYBACK_FPS, "time_reference": "frame_number", "attribution": ATTRIBUTION,
            "event_types": {k: {"category": c, "meaning": m} for k, (c, m) in EVENT_TYPES.items()}}
    with closing(sqlite3.connect(tmp)) as con:
        con.executescript(SCHEMA)
        with con:
            con.executemany("INSERT INTO meta VALUES (?,?)", [(k, json.dumps(v)) for k, v in meta.items()])
            con.executemany("INSERT INTO provenance VALUES (?,?,?)", COMPONENTS)
            _insert(con, "tracks", [{**t, "gaps": canonical(t["gaps"]), "origin": PROVENANCE["evidence"]} for t in result["tracks"]])
            con.executemany("INSERT INTO observations VALUES (?,?,?,?,?,?,?,?)",
                            [(o.obs_id, o.frame, o.track, o.conf, o.x1, o.y1, o.x2, o.y2) for o in pred.observations])
            _insert(con, "zones", [{"zone_id": z["zone_id"], "name": z["name"], "kind": z["kind"], "color": z.get("color"),
                                    "polygon": canonical(z["polygon"]), "aliases": canonical(z.get("aliases", [])), "source_type": SOURCE_TYPE} for z in fx.zones.values()])
            _insert(con, "grants", [{"authorization_ref": k, "grant_type": g["grant_type"], "sim_vehicle_id": g["vehicle_id"],
                                     "record": canonical(g), "source_type": SOURCE_TYPE} for k, g in fx.grants.items()])
            _insert(con, "assignments", [{"pred_track_id": t, "authorization_ref": a, "source_type": SOURCE_TYPE}
                                         for t, a in sorted(fx.assignments.items())])
            _insert(con, "auth_checks", result["auth_checks"])
            _insert(con, "stays", result["stays"])
            cols = ("event_id", "event_type", "category", "severity", "pred_track_id", "class_name", "zone_id",
                    "trigger_frame", "start_frame", "end_frame", "evidence_frame", "rule_id", "rule_version", "source_type")
            _insert(con, "events", [{**{c: e[c] for c in cols}, "record": canonical(e)} for e in result["events"]])
            _insert(con, "evidence", [{"evidence_id": v["evidence_id"], "event_id": e["event_id"], "obs_id": v["obs_id"],
                                       "role": v["role"]} for e in result["events"] for v in e["evidence"]])
            _insert(con, "sim_telemetry", fx.telemetry(pred.frames))
        if con.execute("PRAGMA foreign_key_check").fetchall() or con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("Simulation store failed integrity checks")
    tmp.replace(path)
    return path


def connect_readonly(path: Path) -> sqlite3.Connection:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Database not found: {path}")
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con
