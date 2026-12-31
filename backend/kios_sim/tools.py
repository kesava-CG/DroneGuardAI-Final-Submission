"""Deterministic, read-only query tools over the simulation store."""

from __future__ import annotations

import inspect
import json
import re
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

from backend.kios_sim.geometry import contains
from backend.kios_sim.schema import (CLASSES, DB_PATH, DISCLAIMER, EVENT_TYPES, PROVENANCE, SEVERITIES,
                                     SOURCE_TYPE, TRACK_NOTE, ValidationError, simulated, track_ref)
from backend.kios_sim.store import connect_readonly

ALLOWED_TOOLS = ("list_events", "get_event_evidence", "get_track_history", "list_zones", "get_frame",
                 "summarize_activity", "get_sim_telemetry")
BRIEF = ("event_id", "event_type", "category", "severity", "pred_track_id", "related_track_ids", "class_name",
         "zone_id", "trigger_frame", "start_frame", "end_frame", "evidence_frame", "evidence_ids", "rule_id",
         "rule_version", "thresholds", "measured", "explanation", "authorization", "source_type")


def parse_track(v) -> int:
    m = re.fullmatch(r"(?:P-)?(\d+)", str(v).strip(), re.I)
    if not m or isinstance(v, bool):
        raise ValidationError(f"Invalid predicted track ID: {v!r}")
    return int(m.group(1))


def _tracks(e):
    return sorted({e["pred_track_id"], *e["related_track_ids"]})


class KiosSimTools:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.meta = {r["key"]: json.loads(r["value"]) for r in self._q("SELECT * FROM meta")}
        self.events = [json.loads(r["record"]) for r in self._q("SELECT record FROM events ORDER BY event_id")]
        self.by_id = {e["event_id"]: e for e in self.events}
        self.zones = {r["zone_id"]: {**r, "polygon": json.loads(r["polygon"]), "aliases": json.loads(r["aliases"])}
                      for r in self._q("SELECT * FROM zones ORDER BY rowid")}
        self.tracks = {r["pred_track_id"]: {**r, "gaps": json.loads(r["gaps"])}
                       for r in self._q("SELECT * FROM tracks ORDER BY pred_track_id")}
        self.grants = {r["authorization_ref"]: json.loads(r["record"]) for r in self._q("SELECT * FROM grants")}
        self.assignments = {r["pred_track_id"]: r["authorization_ref"] for r in self._q("SELECT * FROM assignments")}
        self.checks = self._q("SELECT * FROM auth_checks ORDER BY checked_frame, pred_track_id, zone_id")
        self.stays = self._q("SELECT * FROM stays ORDER BY start_frame, pred_track_id, zone_id")

    def _q(self, sql, params=()):
        with closing(connect_readonly(self.db_path)) as con:
            return [dict(r) for r in con.execute(sql, params)]

    def call(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        if tool not in ALLOWED_TOOLS:
            raise ValidationError(f"Unknown tool: {tool}")
        fn, args = getattr(self, tool), dict(args or {})
        try:
            inspect.signature(fn).bind(**args)
        except TypeError as exc:
            raise ValidationError(f"{tool}: {exc}") from None
        return fn(**args)

    # ---------------------------------------------------------------- helpers
    def _frame(self, v, name="frame_number"):
        if isinstance(v, str) and v.strip().isdigit():
            v = int(v)
        if not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= self.meta["frames"]:
            raise ValidationError(f"{name} must be between 1 and {self.meta['frames']}")
        return v

    def _range(self, a, b):
        a = 1 if a is None else self._frame(a, "start_frame")
        b = self.meta["frames"] if b is None else self._frame(b, "end_frame")
        if a > b:
            raise ValidationError("start_frame is after end_frame")
        return a, b

    def _zone(self, z):
        z = str(z).strip().upper()
        if z not in self.zones:
            raise ValidationError(f"Unknown zone: {z}")
        return z

    def _track(self, t):
        t = parse_track(t)
        if t not in self.tracks:
            raise ValidationError(f"Unknown predicted track: {track_ref(t)}")
        return t

    def _out(self, tool, args, count, **body):
        return {"tool": tool, "args": {k: v for k, v in args.items() if v is not None}, "count": count,
                "disclaimer": DISCLAIMER, "source_type": SOURCE_TYPE, **body}

    @staticmethod
    def _brief(e):
        return {k: e[k] for k in BRIEF}

    def _assignment(self, t):
        ref = self.assignments.get(t)
        if not ref:
            return simulated({"status": "SIMULATED_NO_ASSIGNMENT", "authorization_ref": None})
        g = self.grants[ref]
        return simulated({"status": "SIMULATED_ASSIGNED", "authorization_ref": ref, "sim_vehicle_id": g["vehicle_id"],
                          "grant_type": g["grant_type"], "permitted_zones": g["permitted_zones"],
                          "valid_from_frame": g.get("valid_from_frame"), "valid_to_frame": g.get("valid_to_frame")})

    # ------------------------------------------------------------------ tools
    def list_events(self, event_type=None, zone_id=None, severity=None, class_name=None, pred_track_id=None,
                    start_frame=None, end_frame=None):
        types = None
        if event_type is not None:
            types = [event_type] if isinstance(event_type, str) else list(event_type)
            types = [str(t).upper() for t in types]
            if not types or any(t not in EVENT_TYPES for t in types):
                raise ValidationError(f"Unknown event type: {event_type}")
        zone = None if zone_id is None else self._zone(zone_id)
        sev = None if severity is None else str(severity).upper()
        if sev is not None and sev not in SEVERITIES:
            raise ValidationError(f"Unknown severity: {severity}")
        cls = None if class_name is None else str(class_name).lower()
        if cls is not None and cls not in CLASSES:
            raise ValidationError(f"Unknown class: {class_name}")
        trk = None if pred_track_id is None else self._track(pred_track_id)
        a, b = self._range(start_frame, end_frame)
        hits = [self._brief(e) for e in self.events
                if (types is None or e["event_type"] in types) and (zone is None or e["zone_id"] == zone)
                and (sev is None or e["severity"] == sev) and (cls is None or e["class_name"] == cls)
                and (trk is None or trk in _tracks(e)) and a <= e["trigger_frame"] <= b]
        args = dict(event_type=types, zone_id=zone, severity=sev, class_name=cls, pred_track_id=trk,
                    start_frame=None if start_frame is None else a, end_frame=None if end_frame is None else b)
        return self._out("list_events", args, len(hits), events=hits,
                         by_type=dict(Counter(e["event_type"] for e in hits)),
                         distinct_tracks=len({t for e in hits for t in _tracks(e)}), track_note=TRACK_NOTE)

    def get_event_evidence(self, event_id=None, evidence_id=None):
        if evidence_id is not None:
            eid = str(evidence_id).strip().upper()
            found = next((e["event_id"] for e in self.events if eid in e["evidence_ids"]), None)
            if found is None or (event_id is not None and str(event_id).upper() != found):
                raise ValidationError(f"Unknown evidence ID: {evidence_id}")
            event_id = found
        key = str(event_id).strip().upper()
        if key not in self.by_id:
            raise ValidationError(f"Unknown event ID: {event_id}")
        e = self.by_id[key]
        return self._out("get_event_evidence", {"event_id": key}, 1, events=[e],
                         zone_name=self.zones[e["zone_id"]]["name"], track_note=TRACK_NOTE)

    def get_track_history(self, pred_track_id, samples=8):
        t = self._track(pred_track_id)
        if not isinstance(samples, int) or not 2 <= samples <= 50:
            raise ValidationError("samples must be between 2 and 50")
        rows = self._q("SELECT * FROM observations WHERE pred_track_id=? ORDER BY frame_number", (t,))
        idx = sorted({round(i * (len(rows) - 1) / (samples - 1)) for i in range(samples)})
        path = [{"obs_id": r["obs_id"], "frame_number": r["frame_number"], "confidence": r["confidence"],
                 "bbox": [r["x1"], r["y1"], r["x2"], r["y2"]], "origin": PROVENANCE["evidence"]}
                for r in (rows[i] for i in idx)]
        tr = self.tracks[t]
        body = dict(track={**tr, "gap_count": len(tr["gaps"])}, sampled_path=path,
                    zone_stays=[s for s in self.stays if s["pred_track_id"] == t],
                    events=[self._brief(e) for e in self.events if t in _tracks(e)], track_note=TRACK_NOTE)
        if tr["class_name"] == "car":
            body["assignment"] = self._assignment(t)
            body["authorization_checks"] = [c for c in self.checks if c["pred_track_id"] == t]
        return self._out("get_track_history", {"pred_track_id": t}, 1, **body)

    def list_zones(self, zone_id=None):
        ids = list(self.zones) if zone_id is None else [self._zone(zone_id)]
        rules = self.meta["policies"]["rules"]
        out = []
        for z in ids:
            out.append({**self.zones[z],
                        "rules": [{"event_type": k, "rule_id": r["rule_id"], "version": r["version"],
                                   "severity": r["severity"],
                                   "thresholds": {a: v for a, v in r.items()
                                                  if a not in ("rule_id", "version", "enabled", "severity", "zones", "source_type")}}
                                  for k, r in rules.items() if r["enabled"] and z in r["zones"]],
                        "event_count": sum(e["zone_id"] == z for e in self.events)})
        return self._out("list_zones", {"zone_id": None if zone_id is None else ids[0]}, len(out), zones=out)

    def get_frame(self, frame_number, pred_track_id=None):
        f = self._frame(frame_number)
        only = None if pred_track_id is None else self._track(pred_track_id)
        rows = self._q("SELECT * FROM observations WHERE frame_number=? ORDER BY pred_track_id", (f,))
        obs = []
        for r in rows:
            c = ((r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2)
            obs.append({"pred_track_id": r["pred_track_id"], "class_name": self.tracks[r["pred_track_id"]]["class_name"],
                        "obs_id": r["obs_id"], "confidence": r["confidence"], "bbox": [r["x1"], r["y1"], r["x2"], r["y2"]],
                        "zone_id": next((z for z, v in self.zones.items() if contains(v["polygon"], c)), None),
                        "origin": PROVENANCE["evidence"]})
        counts = Counter(o["class_name"] for o in obs)
        per_zone = Counter(o["zone_id"] for o in obs if o["zone_id"])
        active = [self._brief(e) for e in self.events if e["start_frame"] <= f <= e["end_frame"]]
        return self._out("get_frame", {"frame_number": f, "pred_track_id": only}, 1, frame_number=f,
                         total_tracks=len(obs), tracks_by_class={c: counts[c] for c in CLASSES},
                         tracks_by_zone={z: per_zone[z] for z in self.zones}, events=active,
                         observations=[o for o in obs if only is None or o["pred_track_id"] == only],
                         footage_origin=PROVENANCE["footage"])

    def summarize_activity(self, start_frame=None, end_frame=None):
        a, b = self._range(start_frame, end_frame)
        hits = [e for e in self.events if a <= e["trigger_frame"] <= b]
        by = lambda k, keys: {x: sum(e[k] == x for e in hits) for x in keys}
        cats = sorted({c for c, _ in EVENT_TYPES.values()})
        tr = Counter(t["class_name"] for t in self.tracks.values() if t["first_frame"] <= b and t["last_frame"] >= a)
        args = {"start_frame": None if start_frame is None else a, "end_frame": None if end_frame is None else b}
        return self._out("summarize_activity", args, 1, start_frame=a, end_frame=b, total_events=len(hits),
                         by_type=by("event_type", EVENT_TYPES), by_severity=by("severity", SEVERITIES),
                         by_zone=by("zone_id", self.zones), by_category=by("category", cats),
                         distinct_tracks_in_events=len({t for e in hits for t in _tracks(e)}),
                         predicted_tracks_by_class={c: tr[c] for c in CLASSES},
                         event_ids=[e["event_id"] for e in hits],
                         authorization_checks=[c for c in self.checks if a <= c["checked_frame"] <= b],
                         track_note=TRACK_NOTE)

    def get_sim_telemetry(self, frame_number=None):
        if frame_number is not None:
            f = self._frame(frame_number)
            row = self._q("SELECT * FROM sim_telemetry WHERE frame_number=?", (f,))[0]
            return self._out("get_sim_telemetry", {"frame_number": f}, 1, telemetry=row)
        rows = self._q("SELECT * FROM sim_telemetry ORDER BY frame_number")
        ranges = {k: {"min": min(r[k] for r in rows), "max": max(r[k] for r in rows)}
                  for k in ("altitude_m", "battery_percent", "link_quality_percent", "gps_satellites")}
        return self._out("get_sim_telemetry", {}, 1, telemetry=simulated(
            {"drone_id": rows[0]["drone_id"], "flight_status": rows[0]["flight_status"],
             "start_frame": rows[0]["frame_number"], "end_frame": rows[-1]["frame_number"], "ranges": ranges,
             "battery_start": rows[0]["battery_percent"], "battery_end": rows[-1]["battery_percent"]}))
