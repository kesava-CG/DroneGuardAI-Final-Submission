"""Build and export the apartment simulation database."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from backend.apartment.generator import ScenarioGenerator, load_scenarios
from backend.apartment.property_model import PropertyModel, config_hash
from backend.apartment.rule_engine import RuleEngine
from backend.apartment.schema import (
    CONFIG_DIR,
    DB_PATH,
    SAMPLING_NOTE,
    SEVERITIES,
    SIMULATION_DISCLAIMER,
    SOURCE_TYPE,
    format_clock,
    parse_timestamp,
    second_of_day,
    severity_rank,
    simulated,
)

SIM_COLUMNS = (
    "source_type TEXT NOT NULL CHECK (source_type = 'SIMULATED'), "
    "simulation_disclaimer TEXT NOT NULL CHECK (length(simulation_disclaimer) > 0)"
)

TABLES: dict[str, str] = {
    "dataset_meta": "key TEXT PRIMARY KEY, value TEXT NOT NULL",
    "zones": "zone_id TEXT PRIMARY KEY, name TEXT, zone_group TEXT, purpose TEXT, config_json TEXT",
    "rules": "rule_name TEXT PRIMARY KEY, rule_group TEXT, enabled INTEGER, description TEXT, "
             "recommendation TEXT, config_json TEXT",
    "scenarios": "scenario_id TEXT PRIMARY KEY, title TEXT, category TEXT, start_time TEXT, end_time TEXT, "
                 "sample_seconds INTEGER, focus_zone TEXT, first_frame INTEGER, last_frame INTEGER, "
                 "frame_count INTEGER, alert_count INTEGER, summary TEXT",
    "entities": "entity_id TEXT PRIMARY KEY, category TEXT, object_class TEXT, description TEXT, color TEXT, "
                "make TEXT, model TEXT, registration TEXT, access_role TEXT, registry_holder TEXT, "
                "identity_basis TEXT, first_seen TEXT, last_seen TEXT, entry_count INTEGER, "
                "exit_count INTEGER, visit_count INTEGER",
    "frames": "frame_number INTEGER PRIMARY KEY, scenario_id TEXT REFERENCES scenarios, timestamp TEXT UNIQUE, "
              "second_of_day INTEGER, zone_id TEXT REFERENCES zones, frame_description TEXT, object_count INTEGER",
    "telemetry": "frame_number INTEGER PRIMARY KEY REFERENCES frames, scenario_id TEXT, timestamp TEXT, "
                 "second_of_day INTEGER, drone_id TEXT, flight_status TEXT, x REAL, y REAL, altitude_m REAL, "
                 "speed_mps REAL, heading_deg REAL, battery_percent REAL, link_quality INTEGER, "
                 "gps_satellites INTEGER",
    "observations": "observation_id INTEGER PRIMARY KEY, frame_number INTEGER REFERENCES frames, scenario_id TEXT, "
                    "timestamp TEXT, second_of_day INTEGER, zone_id TEXT REFERENCES zones, object_class TEXT, "
                    "entity_id TEXT REFERENCES entities, simulated_track_id TEXT, activity TEXT, x REAL, y REAL, "
                    "dwell_seconds INTEGER, event_id TEXT, alert_id TEXT, event_type TEXT, severity TEXT, "
                    "event_description TEXT",
    "events": "event_id TEXT PRIMARY KEY, scenario_id TEXT, event_type TEXT, timestamp TEXT, second_of_day INTEGER, "
              "frame_number INTEGER REFERENCES frames, entity_id TEXT REFERENCES entities, simulated_track_id TEXT, "
              "object_class TEXT, category TEXT, zone_id TEXT REFERENCES zones, from_zone_id TEXT, description TEXT",
    "alerts": "alert_id TEXT PRIMARY KEY, scenario_id TEXT, event_type TEXT, rule_group TEXT, severity TEXT, "
              "severity_rank INTEGER, initial_severity TEXT, timestamp TEXT NOT NULL, second_of_day INTEGER, "
              "started_at TEXT, escalated_at TEXT, cleared_at TEXT, status TEXT, frame_number INTEGER, "
              "zone_id TEXT NOT NULL REFERENCES zones, zone_name TEXT, entity_id TEXT NOT NULL, entity_label TEXT, "
              "category TEXT, simulated_track_id TEXT, evidence_frames TEXT NOT NULL, explanation TEXT NOT NULL, "
              "recommended_action TEXT NOT NULL CHECK (length(recommended_action) > 0)",
}

INDEXES = (
    "CREATE INDEX idx_frames_time ON frames(second_of_day)",
    "CREATE INDEX idx_obs_frame ON observations(frame_number)",
    "CREATE INDEX idx_obs_entity ON observations(entity_id, frame_number)",
    "CREATE INDEX idx_obs_zone ON observations(zone_id, object_class)",
    "CREATE INDEX idx_obs_track ON observations(simulated_track_id)",
    "CREATE INDEX idx_events_time ON events(second_of_day)",
    "CREATE INDEX idx_events_entity ON events(entity_id)",
    "CREATE INDEX idx_alerts_time ON alerts(second_of_day)",
)

TELEMETRY_JSON = (
    "json_object('drone_id', t.drone_id, 'flight_status', t.flight_status, 'x', t.x, 'y', t.y, "
    "'altitude_m', t.altitude_m, 'speed_mps', t.speed_mps, 'heading_deg', t.heading_deg, "
    "'battery_percent', t.battery_percent, 'link_quality', t.link_quality, 'gps_satellites', t.gps_satellites)"
)

VIEW = f"""
CREATE VIEW frame_records AS
SELECT f.scenario_id, f.frame_number, f.timestamp, o.zone_id, o.object_class, o.entity_id,
       o.simulated_track_id, o.event_id, o.alert_id, o.event_description, o.event_type, o.severity,
       {TELEMETRY_JSON} AS telemetry, o.source_type, o.simulation_disclaimer
FROM frames f JOIN observations o USING (frame_number) JOIN telemetry t USING (frame_number)
UNION ALL
SELECT f.scenario_id, f.frame_number, f.timestamp, f.zone_id, 'none', NULL, NULL, NULL,
       a.alert_id, f.frame_description, COALESCE(a.event_type, 'NO_ACTIVITY'), COALESCE(a.severity, 'INFO'),
       {TELEMETRY_JSON}, f.source_type, f.simulation_disclaimer
FROM frames f JOIN telemetry t USING (frame_number)
LEFT JOIN alerts a ON a.alert_id = (
    SELECT b.alert_id FROM alerts b
    WHERE b.category = 'drone' AND b.scenario_id = f.scenario_id
      AND f.timestamp >= b.timestamp AND f.timestamp < b.cleared_at
    ORDER BY b.severity_rank DESC LIMIT 1)
WHERE f.object_count = 0
"""


def _plural(n: int, word: str, plural: str | None = None) -> str:
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def summarize(events: list[dict], alerts: list[dict], entities: dict[str, dict], prefix: str) -> str:
    """One-sentence summary computed from engine output."""
    seen = {e["entity_id"] for e in events}
    vehicles = sum(entities[e]["category"] == "vehicle" for e in seen)
    people = len(seen) - vehicles
    entries = sum(e["event_type"] == "ENTRY" for e in events)
    text = (f"{prefix} the simulated drone observed {_plural(vehicles, 'vehicle')} and "
            f"{_plural(people, 'person', 'people')} with {_plural(entries, 'entry', 'entries')}")
    if not alerts:
        return text + " and no alerts were raised."
    top = max(alerts, key=lambda a: severity_rank(a["severity"]))
    return (text + f"; {_plural(len(alerts), 'alert')} raised, the most severe being "
            f"{top['severity']} {top['event_type'].replace('_', ' ').lower()} at {top['zone_name']} "
            f"({format_clock(top['second_of_day'])}).")


def build_dataset(config_dir: Path = CONFIG_DIR, seed: int | None = None) -> dict[str, list[dict[str, Any]]]:
    """Generate frames, run the rule engine and return all tables in memory."""
    model = PropertyModel.load(config_dir)
    script = load_scenarios(config_dir)
    generator = ScenarioGenerator(model, script, seed)
    frames = generator.generate()
    engine = RuleEngine(model)
    results = engine.run(frames)

    frame_rows, telemetry_rows, obs_rows = [], [], []
    for frame, result in zip(frames, results):
        base = {"frame_number": frame["frame_number"], "scenario_id": frame["scenario_id"],
                "timestamp": frame["timestamp"],
                "second_of_day": second_of_day(parse_timestamp(frame["timestamp"]))}
        frame_rows.append(simulated({**base, "zone_id": frame["zone_id"],
                                     "frame_description": frame["frame_description"],
                                     "object_count": len(result["observations"])}))
        telemetry_rows.append(simulated({**base, **frame["telemetry"]}))
        for obs in result["observations"]:
            obs_rows.append(simulated({**base, **obs, "observation_id": len(obs_rows) + 1}))

    scenario_rows = []
    for scenario in generator.scenarios():
        sid = scenario["scenario_id"]
        numbers = [f["frame_number"] for f in frame_rows if f["scenario_id"] == sid]
        alerts = [a for a in engine.alerts if a["scenario_id"] == sid]
        events = [e for e in engine.events if e["scenario_id"] == sid]
        window = f"Between {scenario['start_time'][11:16]} and {scenario['end_time'][11:16]}"
        scenario_rows.append({**scenario, "first_frame": numbers[0], "last_frame": numbers[-1],
                              "frame_count": len(numbers), "alert_count": len(alerts),
                              "summary": summarize(events, alerts, engine.entities, window)})

    public_script = {**script, "scenarios": [{k: v for k, v in s.items() if k != "expected_alerts"}
                                             for s in script["scenarios"]]}
    meta = {
        "dataset_version": script.get("dataset_version", "v1"),
        "seed": str(generator.seed),
        "property_id": model.config["property_id"],
        "property_name": model.name,
        "simulated_date": model.date,
        "config_sha256": config_hash(model.config, model.rules, public_script),
        "sampling_note": SAMPLING_NOTE,
        "daily_summary": summarize(engine.events, engine.alerts, engine.entities,
                                   f"On {model.date} at {model.name}"),
        "property_config": json.dumps(model.config),
        "rules_config": json.dumps(model.rules),
    }
    return {
        "dataset_meta": [simulated({"key": k, "value": v}) for k, v in meta.items()],
        "zones": [simulated({"zone_id": z["zone_id"], "name": z["name"], "zone_group": z["zone_group"],
                             "purpose": z["purpose"], "config_json": json.dumps(z)})
                  for z in model.zones.values()],
        "rules": [simulated({"rule_name": n, "rule_group": r["group"], "enabled": int(r.get("enabled", True)),
                             "description": r["description"], "recommendation": r["recommendation"],
                             "config_json": json.dumps(r)}) for n, r in model.rules.items()],
        "scenarios": scenario_rows,
        "entities": list(engine.entities.values()),
        "frames": frame_rows,
        "telemetry": telemetry_rows,
        "observations": obs_rows,
        "events": engine.events,
        "alerts": [{**a, "severity_rank": severity_rank(a["severity"]),
                    "evidence_frames": json.dumps(a["evidence_frames"])} for a in engine.alerts],
    }


def write_database(tables: dict[str, list[dict[str, Any]]], db_path: Path = DB_PATH) -> Path:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temp = db_path.with_suffix(".tmp")
    temp.unlink(missing_ok=True)
    conn = sqlite3.connect(temp)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        for name, columns in TABLES.items():
            conn.execute(f"CREATE TABLE {name} ({columns}, {SIM_COLUMNS})")
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({name})")]
            conn.executemany(
                f"INSERT INTO {name} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [[row.get(c) for c in cols] for row in tables[name]],
            )
        for index in INDEXES:
            conn.execute(index)
        conn.execute(VIEW)
        conn.commit()
    finally:
        conn.close()
    os.replace(temp, db_path)
    return db_path


def connect_readonly(db_path: Path = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"Apartment simulation database not found: {path}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def export_files(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Write CSV/JSONL exports and a manifest next to the database."""
    out = Path(db_path).parent
    conn = connect_readonly(db_path)
    try:
        def rows(sql: str) -> list[dict[str, Any]]:
            return [dict(r) for r in conn.execute(sql)]

        records = rows("SELECT * FROM frame_records ORDER BY frame_number, simulated_track_id")
        exports = {
            "frame_records": records,
            "alerts": rows("SELECT * FROM alerts ORDER BY alert_id"),
            "events": rows("SELECT * FROM events ORDER BY event_id"),
            "entities": rows("SELECT * FROM entities ORDER BY entity_id"),
            "scenarios": rows("SELECT * FROM scenarios ORDER BY scenario_id"),
        }
        meta = {r["key"]: r["value"] for r in rows("SELECT key, value FROM dataset_meta")}
        counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}
    finally:
        conn.close()
    for name, data in exports.items():
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    with open(out / "frame_records.jsonl", "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps({**record, "telemetry": json.loads(record["telemetry"])}) + "\n")
    severity = Counter(a["severity"] for a in exports["alerts"])
    manifest = {
        **{k: v for k, v in meta.items() if not k.endswith("_config")},
        "table_counts": counts,
        "frame_record_count": len(records),
        "alerts_by_severity": {s: severity[s] for s in reversed(SEVERITIES) if severity[s]},
        "source_type": SOURCE_TYPE,
        "simulation_disclaimer": SIMULATION_DISCLAIMER,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
