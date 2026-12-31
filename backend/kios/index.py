"""M4-M6 for KIOS: simulated telemetry, frame-based demo alerts, and an extended SQLite index."""

from __future__ import annotations

import csv
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from backend.alerts.alert_engine import AlertEngine
from backend.alerts.rules import AlertRuleConfig
from backend.index.frame_indexer import FrameIndexer
from backend.kios import config as C
from backend.kios.config import KiosConfig
from backend.kios.io_utils import relabel_summary
from backend.telemetry.telemetry_simulator import TelemetrySimulator
from backend.telemetry.telemetry_synchronizer import TelemetrySynchronizer

DURATION_EVENTS = {"LOITERING", "VEHICLE_DWELL", "VEHICLE_CONTINUOUS_PRESENCE"}

KIOS_SCHEMA = """
CREATE TABLE kios_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE kios_provenance (table_name TEXT PRIMARY KEY, origin TEXT NOT NULL, description TEXT NOT NULL);
CREATE TABLE kios_frames (
    sequence_id TEXT NOT NULL, frame_number INTEGER NOT NULL, source_frame_index INTEGER NOT NULL UNIQUE,
    image_file TEXT NOT NULL, annotation_file TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
    gt_person_count INTEGER NOT NULL, gt_car_count INTEGER NOT NULL,
    PRIMARY KEY (sequence_id, frame_number),
    FOREIGN KEY (sequence_id, frame_number) REFERENCES frames(sequence_id, frame_number));
CREATE TABLE kios_ground_truth (
    frame_number INTEGER NOT NULL, gt_track_id INTEGER NOT NULL, source_label TEXT NOT NULL,
    class_id INTEGER NOT NULL, class_name TEXT NOT NULL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL, is_keyframe INTEGER NOT NULL,
    PRIMARY KEY (frame_number, gt_track_id));
CREATE TABLE kios_detection_matches (
    frame_number INTEGER NOT NULL, class_name TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('TP','FP','FN')), gt_track_id INTEGER, iou REAL, confidence REAL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    FOREIGN KEY (frame_number, gt_track_id) REFERENCES kios_ground_truth(frame_number, gt_track_id));
CREATE TABLE kios_track_matches (
    frame_number INTEGER NOT NULL, class_name TEXT NOT NULL, gt_track_id INTEGER NOT NULL,
    pred_track_id INTEGER NOT NULL, iou REAL NOT NULL, id_switch INTEGER NOT NULL, fragmentation INTEGER NOT NULL,
    PRIMARY KEY (frame_number, gt_track_id), UNIQUE (frame_number, pred_track_id),
    FOREIGN KEY (frame_number, gt_track_id) REFERENCES kios_ground_truth(frame_number, gt_track_id));
CREATE TABLE kios_gt_track_eval (
    gt_track_id INTEGER PRIMARY KEY, class_name TEXT NOT NULL, track_group TEXT NOT NULL,
    first_frame INTEGER, last_frame INTEGER, gt_frames INTEGER, matched_frames INTEGER, coverage REAL,
    id_switches INTEGER, fragmentations INTEGER, assigned_pred_track_id INTEGER, idtp INTEGER,
    distinct_pred_ids INTEGER, pred_ids TEXT);
CREATE TABLE kios_gap_analysis (
    gt_track_id INTEGER NOT NULL, gap_start_frame INTEGER NOT NULL, gap_end_frame INTEGER NOT NULL,
    gap_frames INTEGER, pred_id_before INTEGER, pred_id_after INTEGER, outcome TEXT,
    id_switch_spanning_gap INTEGER, recovery_delay_frames INTEGER,
    frames_prior_id_present_in_gap INTEGER, fp_near_interpolated_position INTEGER,
    PRIMARY KEY (gt_track_id, gap_start_frame));
CREATE TABLE kios_metrics (
    run TEXT NOT NULL, category TEXT NOT NULL, scope TEXT NOT NULL, metric TEXT NOT NULL, value REAL,
    PRIMARY KEY (run, category, scope, metric));
CREATE INDEX idx_kios_det_matches ON kios_detection_matches(frame_number, class_name);
CREATE INDEX idx_kios_gt_track ON kios_ground_truth(gt_track_id);
"""

PROVENANCE = [
    ("frames", "real_kios_observations", "Real KIOS frames. The timestamp column uses the assumed playback rate."),
    ("kios_frames", "real_kios_observations", "Mapping from pipeline frame numbers to source files."),
    ("kios_ground_truth", "real_kios_annotations", "Human annotations from PASCAL.zip. Used for evaluation only."),
    ("detections", "model_predictions", "YOLO11n detections on real KIOS frames."),
    ("tracks", "model_predictions", "ByteTrack IDs computed from YOLO11n detections only."),
    ("kios_detection_matches", "evaluation", "Comparison of detections with ground truth."),
    ("kios_track_matches", "evaluation", "Comparison of predicted tracks with ground truth."),
    ("kios_gt_track_eval", "evaluation", "Per ground-truth track results."),
    ("kios_gap_analysis", "evaluation", "Tracker behaviour around gaps in the ground truth."),
    ("kios_metrics", "evaluation", "Accuracy and runtime metrics."),
    ("telemetry", "simulated", C.TELEMETRY_DISCLAIMER),
    ("alerts", "simulated_demo_rules", C.ALERT_DISCLAIMER + " " + C.ALERT_POLICY_NOTE),
]


def _require(summary: dict[str, Any], stage: str) -> dict[str, Any]:
    if summary.get("status") != "success":
        raise RuntimeError(f"{stage} failed: {summary.get('error')}")
    return summary


def _rewrite(path: str | Path, fn) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as h:
        reader = csv.DictReader(h)
        fields, rows = reader.fieldnames, list(reader)
    for r in rows:
        fn(r)
    with Path(path).open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return rows


def alert_config(config: KiosConfig) -> AlertRuleConfig:
    w, h = config.width, config.height
    return AlertRuleConfig(
        fps=config.playback_fps, frame_width=w, frame_height=h,
        restricted_zone_id="kios_demo_zone_right_half", restricted_zone=(w // 2, 0, w, h),
        left_zone=(0, 0, w // 3, h), right_zone=((w * 2) // 3, 0, w, h),
        loiter_medium_seconds=math.inf, loiter_high_seconds=math.inf, vehicle_dwell_seconds=math.inf,
        person_only_person_rules=True, enable_vehicle_track_rules=True)


def run_downstream(config: KiosConfig, video: Path, det_csv: Path, trk_csv: Path, n: int) -> dict[str, Any]:
    """Run M4-M6 into the KIOS output folder."""
    out = Path(config.output_dir)
    tel_dir = out / "telemetry"
    note = {"timing_notice": C.FPS_NOTICE, "time_reference": "frame_number"}
    tel = _require(TelemetrySimulator(output_dir=tel_dir, max_frames=n, seed=42,
                                      start_altitude_m=config.nominal_altitude_m).generate(video), "Telemetry")
    _rewrite(tel["telemetry_csv"], lambda r: r.update(notes=C.TELEMETRY_DISCLAIMER))
    relabel_summary(tel["summary_csv"], {"disclaimer": C.TELEMETRY_DISCLAIMER, "source_fps": config.playback_fps}, note)
    sync = _require(TelemetrySynchronizer(output_dir=tel_dir).synchronize(tel["telemetry_csv"], trk_csv), "Synchronization")
    alerts = _require(AlertEngine(output_dir=out / "alerts", config=alert_config(config)).run(
        tracking_csv=trk_csv, telemetry_csv=tel["telemetry_csv"], detections_csv=det_csv,
        synced_csv=sync["synced_csv"], sequence_id=config.sequence_id), "Alerts")
    rows = _rewrite(alerts["alerts_csv"], lambda r: r.update(disclaimer=C.ALERT_DISCLAIMER))
    if any(r["event_type"] in DURATION_EVENTS for r in rows):
        raise RuntimeError("A duration-based alert was generated for KIOS")
    relabel_summary(alerts["summary_csv"], {"disclaimer": C.ALERT_DISCLAIMER}, {"alert_policy": C.ALERT_POLICY_NOTE})
    idx = _require(FrameIndexer(output_dir=out / "index").run(
        video_path=video, detections_csv=det_csv, tracking_csv=trk_csv, telemetry_csv=tel["telemetry_csv"],
        synced_csv=sync["synced_csv"], alerts_csv=alerts["alerts_csv"], sequence_id=config.sequence_id,
        max_frames=n), "Indexing")
    relabel_summary(idx["summary_csv"], {"disclaimer": C.TELEMETRY_DISCLAIMER}, note)
    idx["disclaimer"] = C.TELEMETRY_DISCLAIMER
    return {"telemetry": tel, "sync": sync, "alerts": alerts, "index": idx}


def _insert(con, table: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    cols = [c[1] for c in con.execute(f"PRAGMA table_info({table})")]
    con.executemany(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                    [[r.get(c) for c in cols] for r in rows])


def metric_rows(run: str, category: str, scope: str, values: dict[str, Any]) -> list[tuple]:
    return [(run, category, scope, k, float(v)) for k, v in values.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)]


def extend_index(db: Path, config: KiosConfig, frames, gt, det_eval, trk_eval, metrics: list[tuple],
                 extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add KIOS tables to a database built by FrameIndexer."""
    meta = {**C.dataset_metadata(config), **(extra_meta or {})}
    con = sqlite3.connect(str(db))
    try:
        con.execute("PRAGMA foreign_keys = ON")
        con.executescript(KIOS_SCHEMA)
        with con:
            con.execute("UPDATE index_meta SET disclaimer = ?", (f"{C.TELEMETRY_DISCLAIMER} {C.FPS_NOTICE}",))
            con.executemany("INSERT INTO kios_metadata VALUES (?, ?)",
                            [(k, v if isinstance(v, str) else json.dumps(v)) for k, v in meta.items()])
            con.executemany("INSERT INTO kios_provenance VALUES (?, ?, ?)", PROVENANCE)
            _insert(con, "kios_frames", [{**f, "sequence_id": config.sequence_id} for f in frames])
            _insert(con, "kios_ground_truth", gt)
            _insert(con, "kios_detection_matches", det_eval["comparison"])
            _insert(con, "kios_track_matches", trk_eval["matches"])
            _insert(con, "kios_gt_track_eval", [{**t, "track_group": t["group"]} for t in trk_eval["per_track"]])
            _insert(con, "kios_gap_analysis", trk_eval["gaps"])
            con.executemany("INSERT INTO kios_metrics VALUES (?, ?, ?, ?, ?)", metrics)
    finally:
        con.close()
    return check_index(db)


def check_index(db: Path) -> dict[str, Any]:
    con = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True)
    one = lambda q: con.execute(q).fetchone()[0]
    try:
        errors = []
        if one("PRAGMA integrity_check") != "ok":
            errors.append("integrity_check failed")
        if con.execute("PRAGMA foreign_key_check").fetchall():
            errors.append("foreign_key_check failed")
        checks = {
            "frame mapping": "SELECT COUNT(*) FROM frames f LEFT JOIN kios_frames k USING(sequence_id, frame_number) "
                             "WHERE k.frame_number IS NULL OR k.source_frame_index != f.frame_number - 1",
            "track matches without prediction": "SELECT COUNT(*) FROM kios_track_matches m LEFT JOIN tracks t "
                "ON t.frame_number = m.frame_number AND t.track_id = m.pred_track_id AND t.class_name = m.class_name "
                "WHERE t.track_id IS NULL",
            "ground truth coverage": "SELECT ABS((SELECT COUNT(*) FROM kios_ground_truth) - "
                "(SELECT COUNT(*) FROM kios_detection_matches WHERE outcome IN ('TP','FN')))",
            "detection coverage": "SELECT ABS((SELECT COUNT(*) FROM detections) - "
                "(SELECT COUNT(*) FROM kios_detection_matches WHERE outcome IN ('TP','FP')))",
            "mixed-class tracks": "SELECT COUNT(*) FROM (SELECT track_id FROM tracks GROUP BY track_id "
                                  "HAVING COUNT(DISTINCT class_name) > 1)",
            "duration alerts": "SELECT COUNT(*) FROM alerts WHERE event_type IN ('LOITERING','VEHICLE_DWELL','VEHICLE_CONTINUOUS_PRESENCE')",
            "stale disclaimers": "SELECT (SELECT COUNT(*) FROM index_meta WHERE disclaimer LIKE '%VisDrone%') + "
                "(SELECT COUNT(*) FROM telemetry WHERE notes LIKE '%VisDrone%') + "
                "(SELECT COUNT(*) FROM alerts WHERE disclaimer LIKE '%VisDrone%')",
        }
        errors += [name for name, q in checks.items() if one(q)]
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        counts = {t: one(f"SELECT COUNT(*) FROM {t}") for t in tables}
    finally:
        con.close()
    if errors:
        raise RuntimeError(f"KIOS index check failed: {errors}")
    return {"status": "ok", "database": str(db), "bytes": Path(db).stat().st_size, "row_counts": counts}
