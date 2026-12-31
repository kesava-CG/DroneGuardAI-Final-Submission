"""Read-only, allowlisted query tools over the apartment simulation database."""

from __future__ import annotations

import inspect
import json
import re
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

from backend.apartment.property_model import PropertyModel
from backend.apartment.schema import (
    DB_PATH,
    OBJECT_CLASSES,
    ROLES,
    SEVERITIES,
    SIMULATION_DISCLAIMER,
    SOURCE_TYPE,
    ValidationError,
    format_clock,
    parse_clock,
    parse_timestamp,
    severity_rank,
)

ALLOWED_TOOLS = (
    "daily_summary", "list_entries", "list_exits", "list_alerts", "explain_alert", "find_entities",
    "find_transitions", "entity_history", "timeline", "get_frame", "get_telemetry", "zone_activity",
)
EVENT_TYPES = ("ENTRY", "EXIT", "ZONE_TRANSITION", "FIRST_SEEN", "LEFT_VIEW")
MAX_ROWS = 200


def clock(row: dict[str, Any], key: str = "timestamp") -> str:
    return (row.get(key) or "")[11:16]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class ApartmentTools:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.meta = {r["key"]: r["value"] for r in self._query("SELECT key, value FROM dataset_meta")}
        self.model = PropertyModel(json.loads(self.meta["property_config"]), json.loads(self.meta["rules_config"]))
        self.entities = {e["entity_id"]: e for e in self._query(
            "SELECT entity_id, category, object_class, description, color, make, model, registration, "
            "access_role, registry_holder, first_seen, last_seen, entry_count, exit_count, visit_count "
            "FROM entities ORDER BY entity_id")}

    # ------------------------------------------------------------- plumbing
    def _query(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        from backend.apartment.store import connect_readonly
        with closing(connect_readonly(self.db_path)) as conn:
            return [dict(r) for r in conn.execute(sql, params)]

    def table(self, name: str, where: str = "", params: tuple = (), order: str = "rowid") -> list[dict[str, Any]]:
        """Internal dashboard access. Not reachable through the tool allowlist."""
        clause = f" WHERE {where}" if where else ""
        return self._query(f"SELECT * FROM {name}{clause} ORDER BY {order}", params)

    def call(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        if tool not in ALLOWED_TOOLS:
            raise ValidationError(f"Tool not allowed: {tool!r}")
        method = getattr(self, tool)
        args = {k: v for k, v in (args or {}).items() if v not in (None, "", [])}
        allowed = inspect.signature(method).parameters
        unknown = set(args) - set(allowed)
        if unknown:
            raise ValidationError(f"Unknown arguments for {tool}: {sorted(unknown)}")
        try:
            inspect.signature(method).bind(**args)
        except TypeError as exc:
            raise ValidationError(str(exc)) from exc
        result = method(**args)
        return {"tool": tool, "args": args, **result,
                "source_type": SOURCE_TYPE, "simulation_disclaimer": SIMULATION_DISCLAIMER}

    def _zones(self, zone: str | None) -> list[str]:
        return self.model.resolve_zones(zone) if zone else []

    def _zone_label(self, zone: str | None) -> str | None:
        if not zone:
            return None
        ids = self._zones(zone)
        return self.model.zone_name(ids[0]) if len(ids) == 1 else self.model.zone(ids[0])["zone_group"]

    @staticmethod
    def _time(start: str | None, end: str | None, col: str = "second_of_day") -> tuple[list[str], list]:
        where, params = [], []
        if start is not None and end is not None and parse_clock(start) > parse_clock(end):
            return [f"({col} >= ? OR {col} < ?)"], [parse_clock(start), parse_clock(end)]
        if start is not None:
            where.append(f"{col} >= ?")
            params.append(parse_clock(start))
        if end is not None:
            where.append(f"{col} < ?")
            params.append(parse_clock(end))
        return where, params

    def _entity_filter(self, category=None, object_class=None, role=None, alias="n") -> tuple[list[str], list]:
        where, params = [], []
        for col, value, valid in (("category", category, ("person", "vehicle")),
                                  ("object_class", object_class, OBJECT_CLASSES),
                                  ("access_role", role, ROLES)):
            if value:
                if value not in valid:
                    raise ValidationError(f"Invalid {col}: {value!r}")
                where.append(f"{alias}.{col} = ?")
                params.append(value)
        return where, params

    @staticmethod
    def _in(col: str, values: list) -> tuple[str, list]:
        return f"{col} IN ({', '.join('?' * len(values))})", list(values)

    def _brief(self, entity_id: str) -> dict[str, Any]:
        e = self.entities[entity_id]
        return {k: e[k] for k in ("entity_id", "object_class", "description", "registration", "access_role")}

    def _event(self, r: dict[str, Any]) -> dict[str, Any]:
        return {"event_id": r["event_id"], "event_type": r["event_type"], "time": clock(r),
                "frame_number": r["frame_number"], "entity_id": r["entity_id"],
                "simulated_track_id": r["simulated_track_id"], "object_class": r["object_class"],
                "description": self.entities[r["entity_id"]]["description"],
                "zone": self.model.zone_name(r["zone_id"]),
                "from_zone": self.model.zone_name(r["from_zone_id"]) if r["from_zone_id"] else None,
                "text": r["description"]}

    @staticmethod
    def _alert(r: dict[str, Any]) -> dict[str, Any]:
        duration = None
        if r["event_type"] in ("LOITERING", "PARKING_OVERSTAY", "GATE_OBSTRUCTION") and r["cleared_at"]:
            duration = round((parse_timestamp(r["cleared_at"]) - parse_timestamp(r["started_at"])).total_seconds() / 60)
        return {"total_duration_minutes": duration,"alert_id": r["alert_id"], "event_type": r["event_type"], "severity": r["severity"],
                "initial_severity": r["initial_severity"], "time": clock(r),
                "escalated_at": clock(r, "escalated_at") or None, "cleared_at": clock(r, "cleared_at") or None,
                "zone": r["zone_name"], "entity_id": r["entity_id"], "entity": r["entity_label"],
                "simulated_track_id": r["simulated_track_id"], "frame_number": r["frame_number"],
                "evidence_frames": json.loads(r["evidence_frames"]), "explanation": r["explanation"],
                "recommended_action": r["recommended_action"], "scenario_id": r["scenario_id"]}

    def _select(self, base: str, where: list[str], params: list, tail: str = "") -> list[dict[str, Any]]:
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        return self._query(f"{base}{clause} {tail}", params)

    # ---------------------------------------------------------------- tools
    def daily_summary(self) -> dict[str, Any]:
        alerts = self._query("SELECT severity FROM alerts")
        counts = Counter(a["severity"] for a in alerts)
        vehicles = [e for e in self.entities.values() if e["category"] == "vehicle"]
        return {
            "property": self.model.name, "date": self.model.date, "summary": self.meta["daily_summary"],
            "scenario_count": self._query("SELECT COUNT(*) c FROM scenarios")[0]["c"],
            "sampled_frame_count": self._query("SELECT COUNT(*) c FROM frames")[0]["c"],
            "vehicle_count": len(vehicles), "person_count": len(self.entities) - len(vehicles),
            "vehicle_entries": sum(v["entry_count"] for v in vehicles),
            "alert_count": len(alerts),
            "alerts_by_severity": {s: counts[s] for s in reversed(SEVERITIES) if counts[s]},
        }

    def _crossings(self, kind, category, object_class, role, start, end, min_count=None) -> dict[str, Any]:
        where, params = self._time(start, end, "e.second_of_day")
        w2, p2 = self._entity_filter(category, object_class, role)
        rows = self._select("SELECT e.* FROM events e JOIN entities n USING (entity_id)",
                            ["e.event_type = ?", *where, *w2], [kind, *params, *p2], "ORDER BY e.second_of_day")
        grouped: dict[str, list] = {}
        for r in rows:
            grouped.setdefault(r["entity_id"], []).append(r)
        threshold = int(min_count or 1)
        items = [{**self._brief(eid), "count": len(evs), "times": [clock(e) for e in evs],
                  "event_ids": [e["event_id"] for e in evs], "frames": [e["frame_number"] for e in evs],
                  "zones": sorted({self.model.zone_name(e["zone_id"]) for e in evs})}
                 for eid, evs in grouped.items() if len(evs) >= threshold]
        return {"count": len(items), "total_events": sum(i["count"] for i in items), "entities": items}

    def list_entries(self, category: str | None = "vehicle", object_class: str | None = None,
                     role: str | None = None, start: str | None = None, end: str | None = None,
                     min_entries: int | None = None) -> dict[str, Any]:
        return self._crossings("ENTRY", category, object_class, role, start, end, min_entries)

    def list_exits(self, category: str | None = "vehicle", object_class: str | None = None,
                   role: str | None = None, start: str | None = None, end: str | None = None) -> dict[str, Any]:
        return self._crossings("EXIT", category, object_class, role, start, end)

    def list_alerts(self, rule: str | None = None, rule_group: str | None = None, zone: str | None = None,
                    severity: str | None = None, min_severity: str | None = None,
                    category: str | None = None, entity_id: str | None = None,
                    start: str | None = None, end: str | None = None) -> dict[str, Any]:
        where, params = self._time(start, end)
        if rule:
            rule = rule.upper()
            if rule not in self.model.rules:
                raise ValidationError(f"Unknown rule: {rule}")
            where.append("event_type = ?"); params.append(rule)
        if rule_group:
            if rule_group not in {r["group"] for r in self.model.rules.values()}:
                raise ValidationError(f"Unknown rule group: {rule_group}")
            where.append("rule_group = ?"); params.append(rule_group)
        if zone:
            c, p = self._in("zone_id", self._zones(zone)); where.append(c); params += p
        if severity:
            severity = severity.upper()
            severity_rank(severity)
            if severity == "HIGH":  # "high severity" always covers HIGH and CRITICAL
                min_severity, severity = "HIGH", None
            else:
                where.append("severity = ?"); params.append(severity)
        if min_severity:
            where.append("severity_rank >= ?"); params.append(severity_rank(min_severity.upper()))
        if category:
            if category not in ("person", "vehicle", "drone"):
                raise ValidationError(f"Invalid category: {category}")
            where.append("category = ?"); params.append(category)
        if entity_id:
            where.append("entity_id = ?"); params.append(entity_id.upper())
        rows = self._select("SELECT * FROM alerts", where, params, "ORDER BY second_of_day, alert_id")
        result: dict[str, Any] = {"count": len(rows), "alerts": [self._alert(r) for r in rows[:MAX_ROWS]],
                                  "zone_label": self._zone_label(zone)}
        if rule == "PARKING_OVERSTAY" and zone:
            limits = {self.model.zone_name(z): self.model.zone(z)["rules"].get("parking_overstay", {}).get("minutes")
                      for z in self._zones(zone)}
            result["parking_limit_minutes"] = limits
        return result

    def explain_alert(self, alert_id: str) -> dict[str, Any]:
        rows = self._query("SELECT * FROM alerts WHERE alert_id = ?", (str(alert_id).upper(),))
        if not rows:
            return {"count": 0, "alerts": []}
        alert = self._alert(rows[0])
        rule = self.model.rules[alert["event_type"]]
        frames = [self._query("SELECT frame_number, timestamp, frame_description FROM frames WHERE frame_number = ?",
                              (n,))[0] for n in alert["evidence_frames"]]
        return {"count": 1, "alerts": [alert], "rule_description": rule["description"],
                "evidence": [{"frame_number": f["frame_number"], "time": clock(f),
                              "description": f["frame_description"]} for f in frames]}

    def match_entities(self, text: str, category: str | None = None) -> list[str]:
        """Find entities by ID, registration or descriptive words."""
        upper = text.upper()
        pool = [e for e in self.entities.values() if not category or e["category"] == category]
        exact = [e["entity_id"] for e in pool
                 if e["entity_id"] in upper or (e["registration"] and e["registration"] in upper)]
        if exact:
            return exact
        query = set(_words(text))
        scored = []
        for e in pool:
            vocab = set(_words(" ".join(filter(None, [e["description"], e["object_class"]]))))
            vocab -= {"in", "a", "with", "the", "person", "of"}
            score = len(query & vocab)
            if score:
                scored.append((score, e["entity_id"]))
        if not scored:
            return []
        best = max(s for s, _ in scored)
        return [eid for s, eid in scored if s == best]

    def find_entities(self, category: str | None = None, object_class: str | None = None,
                      zone: str | None = None, role: str | None = None, query: str | None = None,
                      start: str | None = None, end: str | None = None) -> dict[str, Any]:
        where, params = self._time(start, end, "o.second_of_day")
        w2, p2 = self._entity_filter(category, object_class, role)
        where, params = where + w2, params + p2
        if zone:
            c, p = self._in("o.zone_id", self._zones(zone)); where.append(c); params += p
        if query:
            ids = self.match_entities(query, category)
            if not ids:
                return {"count": 0, "entities": [], "zone_label": self._zone_label(zone)}
            c, p = self._in("o.entity_id", ids); where.append(c); params += p
        # Within a zone filter, each separate stay (dwell restarts at 0) is its own sighting.
        stay = "(o.second_of_day - o.dwell_seconds)" if zone else "0"
        rows = self._select(
            "SELECT o.entity_id, o.simulated_track_id, MIN(o.timestamp) AS first, MAX(o.timestamp) AS last, "
            "MIN(o.frame_number) AS frame, GROUP_CONCAT(DISTINCT o.zone_id) AS zones "
            "FROM observations o JOIN entities n USING (entity_id)",
            where, params, f"GROUP BY o.entity_id, o.simulated_track_id, {stay} ORDER BY frame")
        grouped: dict[str, list] = {}
        for r in rows:
            grouped.setdefault(r["entity_id"], []).append(r)
        items = [{**self._brief(eid), "sightings": [
            {"simulated_track_id": r["simulated_track_id"], "from": clock(r, "first"), "to": clock(r, "last"),
             "frame_number": r["frame"],
             "zones": [self.model.zone_name(z) for z in r["zones"].split(",")]} for r in rs]}
            for eid, rs in grouped.items()]
        return {"count": len(items), "entities": items, "zone_label": self._zone_label(zone)}

    def find_transitions(self, from_zone: str | None = None, to_zone: str | None = None,
                         category: str | None = "vehicle", object_class: str | None = None,
                         start: str | None = None, end: str | None = None) -> dict[str, Any]:
        if not from_zone and not to_zone:
            raise ValidationError("find_transitions needs from_zone or to_zone")
        where, params = self._time(start, end, "e.second_of_day")
        w2, p2 = self._entity_filter(category, object_class)
        where, params = ["e.event_type = 'ZONE_TRANSITION'", *where, *w2], params + p2
        for col, zone in (("e.from_zone_id", from_zone), ("e.zone_id", to_zone)):
            if zone:
                c, p = self._in(col, self._zones(zone)); where.append(c); params += p
        rows = self._select("SELECT e.* FROM events e JOIN entities n USING (entity_id)", where, params,
                            "ORDER BY e.second_of_day")
        items = [{**self._event(r), **self._brief(r["entity_id"])} for r in rows]
        return {"count": len(items), "transitions": items,
                "from_label": self._zone_label(from_zone), "to_label": self._zone_label(to_zone)}

    def entity_history(self, entity_id: str | None = None, query: str | None = None,
                       category: str | None = None) -> dict[str, Any]:
        if entity_id:
            ids = [entity_id.upper()] if entity_id.upper() in self.entities else []
        elif query:
            ids = self.match_entities(query, category)
        else:
            raise ValidationError("entity_history needs entity_id or query")
        if len(ids) != 1:
            return {"count": len(ids), "ambiguous": len(ids) > 1, "candidates": [self._brief(i) for i in ids]}
        eid = ids[0]
        events = self._query("SELECT * FROM events WHERE entity_id = ? ORDER BY second_of_day, event_id", (eid,))
        visits: dict[str, list] = {}
        for e in events:
            visits.setdefault(e["simulated_track_id"], []).append(e)
        history = []
        for track, evs in visits.items():
            entry = next((e for e in evs if e["event_type"] == "ENTRY"), None)
            leave = next((e for e in evs if e["event_type"] == "EXIT"), None)
            history.append({
                "simulated_track_id": track,
                "entered": clock(entry) if entry else None,
                "exited": clock(leave) if leave else None,
                "first_seen": clock(evs[0]), "last_seen": clock(evs[-1]),
                "route": [self.model.zone_name(e["zone_id"]) for e in evs
                          if e["event_type"] in ("ENTRY", "FIRST_SEEN", "ZONE_TRANSITION")],
                "events": [self._event(e) for e in evs],
            })
        e = self.entities[eid]
        return {"count": 1, "entity": {**self._brief(eid), "registry_holder": e["registry_holder"],
                                       "entry_count": e["entry_count"], "exit_count": e["exit_count"],
                                       "visit_count": e["visit_count"]},
                "visits": history, "alerts": self.list_alerts(entity_id=eid)["alerts"]}

    def timeline(self, start: str | None = None, end: str | None = None, zone: str | None = None,
                 category: str | None = None) -> dict[str, Any]:
        where, params = self._time(start, end)
        if zone:
            c, p = self._in("zone_id", self._zones(zone)); where.append(c); params += p
        if category:
            if category not in ("person", "vehicle"):
                raise ValidationError(f"Invalid category: {category}")
            where.append("category = ?"); params.append(category)
        events = [self._event(r) for r in
                  self._select("SELECT * FROM events", where, params, "ORDER BY second_of_day, event_id")]
        alerts = self.list_alerts(zone=zone, category=category, start=start, end=end)["alerts"]
        lo = parse_clock(start) if start else 0
        hi = parse_clock(end) if end else 86400
        windows = [{"scenario_id": s["scenario_id"], "title": s["title"], "from": clock(s, "start_time"),
                    "to": clock(s, "end_time")}
                   for s in self._query("SELECT * FROM scenarios ORDER BY start_time")
                   if ((parse_clock(clock(s, "start_time")) < hi and parse_clock(clock(s, "end_time")) >= lo)
                       if lo <= hi else
                       (parse_clock(clock(s, "start_time")) < hi or parse_clock(clock(s, "end_time")) >= lo))]
        return {"count": len(events) + len(alerts), "event_count": len(events), "alert_count": len(alerts),
                "window": {"from": format_clock(lo), "to": format_clock(hi)},
                "patrol_windows": windows, "events": events[:MAX_ROWS], "alerts": alerts,
                "zone_label": self._zone_label(zone)}

    def get_frame(self, frame_number: int) -> dict[str, Any]:
        try:
            number = int(frame_number)
        except (TypeError, ValueError) as exc:
            raise ValidationError("frame_number must be an integer") from exc
        rows = self._query("SELECT * FROM frames WHERE frame_number = ?", (number,))
        if not rows:
            return {"count": 0}
        f = rows[0]
        obs = self._query("SELECT * FROM observations WHERE frame_number = ?", (number,))
        t = self._query("SELECT * FROM telemetry WHERE frame_number = ?", (number,))[0]
        alerts = self._query("SELECT * FROM alerts WHERE scenario_id = ? AND timestamp <= ? AND cleared_at >= ?",
                             (f["scenario_id"], f["timestamp"], f["timestamp"]))
        return {"count": 1, "frame_number": number, "scenario_id": f["scenario_id"], "time": f["timestamp"][11:19],
                "zone": self.model.zone_name(f["zone_id"]), "description": f["frame_description"],
                "observations": [{"entity_id": o["entity_id"], "simulated_track_id": o["simulated_track_id"],
                                  "zone": self.model.zone_name(o["zone_id"]), "activity": o["activity"],
                                  "event_type": o["event_type"], "severity": o["severity"]} for o in obs],
                "telemetry": {k: t[k] for k in ("drone_id", "flight_status", "battery_percent", "altitude_m",
                                                "speed_mps", "link_quality", "gps_satellites")},
                "alerts": [self._alert(a) for a in alerts]}

    def get_telemetry(self, start: str | None = None, end: str | None = None) -> dict[str, Any]:
        where, params = self._time(start, end)
        agg = self._select(
            "SELECT COUNT(*) AS samples, MIN(battery_percent) AS min_battery_percent, "
            "MAX(battery_percent) AS max_battery_percent, MIN(link_quality) AS min_link_quality, "
            "MIN(gps_satellites) AS min_gps_satellites, MAX(altitude_m) AS max_altitude_m, "
            "MAX(speed_mps) AS max_speed_mps FROM telemetry", where, params)[0]
        alerts = self.list_alerts(rule_group="telemetry", start=start, end=end)["alerts"]
        return {"count": agg["samples"], "drone_id": self.model.drone["drone_id"], **agg, "alerts": alerts}

    def zone_activity(self, zone: str | None = None) -> dict[str, Any]:
        ids = self._zones(zone) or list(self.model.zones)
        out = []
        for z in ids:
            cfg = self.model.zone(z)
            stats = self._query(
                "SELECT COUNT(DISTINCT o.entity_id) AS entities, COUNT(DISTINCT o.simulated_track_id) AS visits, "
                "COUNT(DISTINCT CASE WHEN n.category='vehicle' THEN o.entity_id END) AS vehicles, "
                "COUNT(DISTINCT CASE WHEN n.category='person' THEN o.entity_id END) AS people "
                "FROM observations o JOIN entities n USING (entity_id) WHERE o.zone_id = ?", (z,))[0]
            alerts = self._query("SELECT severity FROM alerts WHERE zone_id = ? ORDER BY severity_rank DESC", (z,))
            out.append({"zone_id": z, "zone": cfg["name"], "zone_group": cfg["zone_group"],
                        "purpose": cfg["purpose"], **stats, "alert_count": len(alerts),
                        "max_severity": alerts[0]["severity"] if alerts else None,
                        "allowed_classes": cfg["allowed_classes"], "rules": cfg["rules"]})
        return {"count": len(out), "zones": out}
