"""Streaming rule engine for simulated apartment frames.

Frames are consumed one at a time in chronological order. The engine resolves
persistent entity identities, logs events and computes alerts from the
observations and the configured rules. It has no access to expected outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

from backend.apartment.generator import describe
from backend.apartment.property_model import PropertyModel
from backend.apartment.schema import (
    ROLES,
    ValidationError,
    category_of,
    format_clock,
    in_window,
    parse_timestamp,
    second_of_day,
    severity_rank,
    simulated,
    validate_frame,
)

TRACK_SCOPED = ("UNVERIFIED_VEHICLE", "SUSPICIOUS_MOVEMENT", "REPEAT_ENTRY")


def _minutes(seconds: float) -> str:
    value = round(seconds / 60, 1)
    return f"{value:g}"


@dataclass
class Stay:
    zone_id: str
    start: datetime
    frames: list[int] = field(default_factory=list)
    breach: bool = False
    stopped_since: datetime | None = None
    activity: str = ""


@dataclass
class Track:
    track_id: str
    entity_id: str
    scenario_id: str
    stay: Stay
    route: list[tuple[str, datetime, int]] = field(default_factory=list)
    frames: list[int] = field(default_factory=list)
    last_seen: datetime | None = None
    closed: bool = False


class EntityRegistry:
    """Maps per-visit tracks to identities that persist across the day.

    Vehicles are matched on their fictional registration label together with
    class. Without a label, an explicit appearance token is used. If neither
    exists the track gets its own identity, so look-alike vehicles never merge.
    """

    def __init__(self, model: PropertyModel) -> None:
        self.model = model
        self.entities: dict[str, dict[str, Any]] = {}
        self._by_key: dict[tuple, str] = {}
        self._counters = {"vehicle": 0, "person": 0}

    @staticmethod
    def identity_key(obs: dict[str, Any]) -> tuple:
        attrs = obs.get("attributes") or {}
        cls = obs["object_class"]
        if category_of(cls) == "vehicle" and attrs.get("registration"):
            return ("registration", attrs["registration"], cls)
        if attrs.get("appearance_token"):
            return ("appearance", attrs["appearance_token"], cls)
        return ("track", obs["simulated_track_id"])

    def resolve(self, obs: dict[str, Any], timestamp: str) -> dict[str, Any]:
        key = self.identity_key(obs)
        if key in self._by_key:
            return self.entities[self._by_key[key]]
        cls = obs["object_class"]
        category = category_of(cls)
        attrs = obs.get("attributes") or {}
        self._counters[category] += 1
        prefix = "VEH" if category == "vehicle" else "PER"
        entity_id = f"SIM-{prefix}-{self._counters[category]:03d}"
        if category == "vehicle":
            role, holder = self.model.vehicle_role(attrs.get("registration"))
        else:
            access = attrs.get("access_pass")
            role, holder = (access if access in ROLES else "unverified"), None
        entity = simulated({
            "entity_id": entity_id,
            "category": category,
            "object_class": cls,
            "description": describe(cls, attrs),
            "color": attrs.get("color"),
            "make": attrs.get("make"),
            "model": attrs.get("model"),
            "registration": attrs.get("registration"),
            "access_role": role,
            "registry_holder": holder,
            "identity_basis": key[0],
            "first_seen": timestamp,
            "last_seen": timestamp,
            "entry_count": 0,
            "exit_count": 0,
            "visit_count": 0,
        })
        self.entities[entity_id] = entity
        self._by_key[key] = entity_id
        return entity


class RuleEngine:
    def __init__(self, model: PropertyModel) -> None:
        self.model = model
        self.registry = EntityRegistry(model)
        self.events: list[dict[str, Any]] = []
        self.alerts: list[dict[str, Any]] = []
        self.tracks: dict[str, Track] = {}
        self._active: dict[tuple, dict[str, Any]] = {}
        self._entries: dict[str, list[dict[str, Any]]] = {}
        self._last_time: datetime | None = None
        self._last_frame = 0
        self._scenario: str | None = None
        self._last_stamp = ""

    @property
    def entities(self) -> dict[str, dict[str, Any]]:
        return self.registry.entities

    def run(self, frames: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        results = [self.process_frame(f) for f in frames]
        self.finish()
        return results

    def finish(self) -> None:
        """Close anything still open at the end of a patrol window."""
        for track in self.tracks.values():
            track.closed = True
        for key in list(self._active):
            self._clear(key, self._last_stamp)

    # ------------------------------------------------------------------ stream
    def process_frame(self, frame: dict[str, Any]) -> dict[str, Any]:
        validate_frame(frame, set(self.model.zones))
        now = parse_timestamp(frame["timestamp"])
        if self._last_time is not None and now <= self._last_time:
            raise ValidationError("Frames must arrive in strictly increasing time order")
        if frame["frame_number"] <= self._last_frame:
            raise ValidationError("frame_number must strictly increase")
        if self._last_time is not None and now.date() != self._last_time.date():
            raise ValidationError("All frames must belong to one simulated day")
        for obs in frame["observations"]:
            track = self.tracks.get(obs["simulated_track_id"])
            if track and (track.closed or track.scenario_id != frame["scenario_id"]):
                raise ValidationError(f"Track {track.track_id} has already ended")
            if track and self.entities[track.entity_id]["object_class"] != obs["object_class"]:
                raise ValidationError(f"Track {track.track_id} changed class")
        if self._scenario is not None and frame["scenario_id"] != self._scenario:
            self.finish()
        self._scenario = frame["scenario_id"]
        self._last_time, self._last_frame, self._last_stamp = now, frame["frame_number"], frame["timestamp"]
        self._now, self._frame = now, frame
        self._new_events: list[dict[str, Any]] = []
        self._changes: list[dict[str, Any]] = []

        annotated = [self._observe(obs) for obs in frame["observations"]]
        self._check_telemetry()
        drone_alerts = [a for k, a in self._active.items() if k[1] == "drone"]
        return {
            "frame_number": frame["frame_number"],
            "observations": annotated,
            "events": self._new_events,
            "alert_changes": self._changes,
            "drone_alert": self._top(drone_alerts),
        }

    @staticmethod
    def _top(alerts: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not alerts:
            return None
        top = max(alerts, key=lambda a: severity_rank(a["severity"]))
        return {"alert_id": top["alert_id"], "event_type": top["event_type"], "severity": top["severity"]}

    def _observe(self, obs: dict[str, Any]) -> dict[str, Any]:
        number, stamp = self._frame["frame_number"], self._frame["timestamp"]
        zone_id, track_id = obs["zone_id"], obs["simulated_track_id"]
        zone_name = self.model.zone_name(zone_id)
        activity = obs.get("activity") or "present"
        track = self.tracks.get(track_id)
        event = None
        if track is None:
            entity = self.registry.resolve(obs, stamp)
            entity["visit_count"] += 1
            entered = obs.get("crossing") == "entry"
            breach = entered and zone_id != "main_gate"
            track = Track(track_id, entity["entity_id"], self._scenario, Stay(zone_id, self._now, breach=breach))
            track.route.append((zone_id, self._now, number))
            self.tracks[track_id] = track
            if entered:
                entity["entry_count"] += 1
                count = entity["entry_count"]
                where = "through the Main Gate" if not breach else f"over the {zone_name}"
                again = f" (entry {count} today)" if count > 1 else ""
                event = self._event("ENTRY", track, zone_id, None, f"{self._label(entity)} entered {where}{again}.")
                self._entries.setdefault(entity["entity_id"], []).append(event)
                self._check_repeat(track, entity)
            else:
                event = self._event("FIRST_SEEN", track, zone_id, None,
                                    f"{self._label(entity)} came into view at {zone_name}.")
            self._check_movement(track, entity)
        else:
            entity = self.entities[track.entity_id]
            if track.stay.zone_id != zone_id:
                previous = track.stay
                self._check_duration(track, entity)
                self._clear_stay(track)
                track.stay = Stay(zone_id, self._now)
                track.route.append((zone_id, self._now, number))
                event = self._event(
                    "ZONE_TRANSITION", track, zone_id, previous.zone_id,
                    f"{self._label(entity)} moved from {self.model.zone_name(previous.zone_id)} to {zone_name}.",
                )
                self._check_movement(track, entity)
        entity["last_seen"] = stamp
        track.last_seen = self._now
        track.frames.append(number)
        track.stay.frames.append(number)
        track.stay.activity = activity

        self._check_presence(track, entity)
        self._check_duration(track, entity)
        dwell = (self._now - track.stay.start).total_seconds()
        active = self._top([a for k, a in self._active.items() if k[1] == track_id])

        if obs.get("crossing") == "exit":
            entity["exit_count"] += 1
            where = "through the Main Gate" if zone_id == "main_gate" else f"over the {zone_name}"
            event = self._event("EXIT", track, zone_id, None, f"{self._label(entity)} exited {where}.")
        elif obs.get("track_end"):
            event = self._event("LEFT_VIEW", track, zone_id, None,
                                f"{self._label(entity)} left the observed area at {zone_name}.")
        if obs.get("crossing") == "exit" or obs.get("track_end"):
            track.closed = True
            for key in [k for k in self._active if k[1] == track_id]:
                self._clear(key, stamp)

        if event:
            text = event["description"]
        else:
            text = f"{self._label(entity)}: {activity} at {zone_name} for {_minutes(dwell)} min."
        return {
            **obs,
            "entity_id": entity["entity_id"],
            "event_id": event["event_id"] if event else None,
            "alert_id": active["alert_id"] if active else None,
            "event_type": active["event_type"] if active else (event["event_type"] if event else "PRESENCE"),
            "severity": active["severity"] if active else "INFO",
            "event_description": text,
            "dwell_seconds": int(dwell),
        }

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _label(entity: dict[str, Any]) -> str:
        text = entity["description"]
        text = text[0].upper() + text[1:]
        return f"{text} ({entity['registration']})" if entity.get("registration") else text

    def _event(self, kind: str, track: Track, zone_id: str, from_zone: str | None, text: str) -> dict[str, Any]:
        entity = self.entities[track.entity_id]
        event = simulated({
            "event_id": f"SIM-EVT-{len(self.events) + 1:04d}",
            "scenario_id": self._scenario,
            "event_type": kind,
            "timestamp": self._frame["timestamp"],
            "second_of_day": second_of_day(self._now),
            "frame_number": self._frame["frame_number"],
            "entity_id": track.entity_id,
            "simulated_track_id": track.track_id,
            "object_class": entity["object_class"],
            "category": entity["category"],
            "zone_id": zone_id,
            "from_zone_id": from_zone,
            "description": text,
        })
        self.events.append(event)
        self._new_events.append(event)
        return event

    @staticmethod
    def _evidence(frames: list[int]) -> list[int]:
        if not frames:
            return []
        return sorted({frames[0], frames[len(frames) // 2], frames[-1]})

    def _raise(self, rule_name: str, scope: tuple, severity: str, zone_id: str, entity_id: str,
               label: str, category: str, track_id: str | None, frames: list[int],
               explanation: str, started: datetime | None = None) -> None:
        key = (rule_name, *scope)
        rule = self.model.rules[rule_name]
        zone_name = self.model.zone_name(zone_id)
        action = rule["recommendation"].format(zone=zone_name, entity=label)
        evidence = self._evidence(frames) or [self._frame["frame_number"]]
        current = self._active.get(key)
        if current is not None:
            if severity_rank(severity) > severity_rank(current["severity"]):
                current.update(
                    severity=severity, zone_id=zone_id, zone_name=zone_name, explanation=explanation,
                    recommended_action=action, escalated_at=self._frame["timestamp"],
                    evidence_frames=sorted(set(current["evidence_frames"]) | set(evidence)),
                )
                self._changes.append({"change": "escalated", **current})
            return
        alert = simulated({
            "alert_id": f"SIM-ALR-{len(self.alerts) + 1:03d}",
            "scenario_id": self._scenario,
            "event_type": rule_name,
            "rule_group": rule["group"],
            "severity": severity,
            "initial_severity": severity,
            "timestamp": self._frame["timestamp"],
            "second_of_day": second_of_day(self._now),
            "started_at": (started or self._now).isoformat(),
            "escalated_at": None,
            "cleared_at": None,
            "status": "ACTIVE",
            "frame_number": self._frame["frame_number"],
            "zone_id": zone_id,
            "zone_name": zone_name,
            "entity_id": entity_id,
            "entity_label": label,
            "category": category,
            "simulated_track_id": track_id,
            "evidence_frames": evidence,
            "explanation": explanation,
            "recommended_action": action,
        })
        self.alerts.append(alert)
        self._active[key] = alert
        self._changes.append({"change": "raised", **alert})

    def _raise_for(self, rule_name: str, track: Track, entity: dict[str, Any], severity: str,
                   explanation: str, frames: list[int] | None = None, started: datetime | None = None) -> None:
        scope = (track.track_id,) if rule_name in TRACK_SCOPED else (track.track_id, len(track.route))
        self._raise(rule_name, scope, severity, track.stay.zone_id, entity["entity_id"], self._label(entity),
                    entity["category"], track.track_id, frames if frames is not None else track.stay.frames,
                    explanation, started or track.stay.start)

    def _clear(self, key: tuple, stamp: str) -> None:
        alert = self._active.pop(key, None)
        if alert:
            alert["cleared_at"], alert["status"] = stamp, "CLEARED"

    def _clear_stay(self, track: Track) -> None:
        for key in [k for k in self._active if k[1] == track.track_id and k[0] not in TRACK_SCOPED]:
            self._clear(key, self._frame["timestamp"])

    def _period(self) -> str:
        return "night" if self.model.is_night(second_of_day(self._now)) else "day"

    # ------------------------------------------------------------------- rules
    def _check_repeat(self, track: Track, entity: dict[str, Any]) -> None:
        rule = self.model.rule("REPEAT_ENTRY")
        if not rule or entity["category"] != "vehicle" or entity["access_role"] in rule.get("exempt_roles", []):
            return
        entries = self._entries[entity["entity_id"]]
        if len(entries) >= rule["min_entries"]:
            times = ", ".join(format_clock(e["second_of_day"]) for e in entries)
            self._raise_for("REPEAT_ENTRY", track, entity, rule["severity"]["base"],
                            f"{self._label(entity)} entered the property {'twice' if len(entries) == 2 else f'{len(entries)} times'} today ({times}).",
                            [e["frame_number"] for e in entries], self._now)

    def _check_movement(self, track: Track, entity: dict[str, Any]) -> None:
        rule = self.model.rule("SUSPICIOUS_MOVEMENT")
        if not rule or entity["category"] != "person" or entity["access_role"] in rule.get("exempt_roles", []):
            return
        severity = rule["severity"][self._period()]
        label = self._label(entity)
        if len(track.route) >= 2:
            pair = [track.route[-2][0], track.route[-1][0]]
            if pair in rule.get("flagged_routes", []):
                self._raise_for("SUSPICIOUS_MOVEMENT", track, entity, severity,
                                f"{label} took a flagged route from {self.model.zone_name(pair[0])} "
                                f"to {self.model.zone_name(pair[1])}.",
                                [r[2] for r in track.route[-2:]], track.route[-2][1])
                return
        window = rule["window_minutes"] * 60
        recent = [r for r in track.route
                  if (self._now - r[1]).total_seconds() <= window and r[0] not in rule.get("ignored_zones", [])]
        distinct = len({r[0] for r in recent})
        revisits = len(recent) - distinct
        if distinct >= rule["min_distinct_zones"] and revisits >= rule["min_revisits"]:
            path = " > ".join(self.model.zone_name(r[0]) for r in recent)
            self._raise_for("SUSPICIOUS_MOVEMENT", track, entity, severity,
                            f"{label} revisited {revisits} zones across {distinct} monitored zones within "
                            f"{rule['window_minutes']} min: {path}.",
                            [r[2] for r in recent], recent[0][1])

    def _check_presence(self, track: Track, entity: dict[str, Any]) -> None:
        zone = self.model.zone(track.stay.zone_id)
        second = second_of_day(self._now)
        label, role, cls = self._label(entity), entity["access_role"], entity["object_class"]
        name = zone["name"]
        if entity["category"] == "vehicle":
            rule = self.model.rule("VEHICLE_RESTRICTED_ZONE")
            if rule:
                reason = None
                hours = zone.get("class_hours", {}).get(cls)
                if cls not in zone["allowed_classes"]:
                    reason = f"{cls} access is not permitted in {name}"
                elif role not in zone.get("allowed_vehicle_roles", ROLES):
                    reason = f"{role} vehicles are not permitted in {name}"
                elif hours and not in_window(second, hours):
                    reason = f"{cls} access to {name} is limited to {hours[0]}-{hours[1]}"
                if reason:
                    self._raise_for("VEHICLE_RESTRICTED_ZONE", track, entity, rule["severity"]["base"],
                                    f"{label} entered a restricted zone: {reason}.")
            rule = self.model.rule("UNVERIFIED_VEHICLE")
            if rule and role == "unverified":
                elevated = zone["zone_id"] in rule.get("high_zones", []) or self._period() == "night"
                severity = rule["severity"]["elevated" if elevated else "base"]
                self._raise_for("UNVERIFIED_VEHICLE", track, entity, severity,
                                f"{label} has no match in the simulated gate registry and was observed in {name}.",
                                track.frames, track.route[0][1])
            return
        rule = self.model.rule("PERSON_RESTRICTED_ZONE")
        if rule:
            restricted = zone["rules"].get("person_restricted")
            if track.stay.breach:
                self._raise_for("PERSON_RESTRICTED_ZONE", track, entity, rule["severity"]["breach"],
                                f"{label} entered the property over the {name}, bypassing the Main Gate.")
            elif "person" not in zone["allowed_classes"]:
                self._raise_for("PERSON_RESTRICTED_ZONE", track, entity, rule["severity"]["base"],
                                f"{label} was observed in {name}, where people are not permitted.")
            elif restricted and in_window(second, restricted["hours"]):
                h = restricted["hours"]
                self._raise_for("PERSON_RESTRICTED_ZONE", track, entity, rule["severity"]["base"],
                                f"{label} was observed in {name} during restricted hours ({h[0]}-{h[1]}).")
        rule = self.model.rule("AFTER_HOURS_PRESENCE")
        after = zone["rules"].get("after_hours")
        if rule and after and not in_window(second, after["open_hours"]):
            h = after["open_hours"]
            severity = rule["severity"]["resident" if role == "resident" else "other"]
            self._raise_for("AFTER_HOURS_PRESENCE", track, entity, severity,
                            f"{label} ({role}) was in {name} outside opening hours ({h[0]}-{h[1]}).")

    def _check_duration(self, track: Track, entity: dict[str, Any]) -> None:
        stay = track.stay
        zone = self.model.zone(stay.zone_id)
        dwell = (self._now - stay.start).total_seconds()
        label, name, rules = self._label(entity), zone["name"], zone["rules"]
        period = self._period()
        if entity["category"] == "person":
            rule, cfg = self.model.rule("LOITERING"), rules.get("loitering")
            if rule and cfg and entity["access_role"] not in rule.get("exempt_roles", []):
                limit = cfg[f"{period}_minutes"]
                if dwell > limit * 60:
                    self._raise_for("LOITERING", track, entity, rule["severity"][period],
                                    f"{label} ({entity['access_role']}) stayed at {name} for {_minutes(dwell)} min, "
                                    f"beyond the {period} loitering limit of {limit} min.")
            return
        rule, cfg = self.model.rule("PARKING_OVERSTAY"), rules.get("parking_overstay")
        if rule and cfg and dwell > cfg["minutes"] * 60:
            escalated = dwell > cfg["minutes"] * 60 * rule.get("escalate_factor", 2.0)
            self._raise_for("PARKING_OVERSTAY", track, entity, rule["severity"]["escalated" if escalated else "base"],
                            f"{label} remained in {name} for {_minutes(dwell)} min, "
                            f"beyond the {cfg['minutes']} min parking limit.")
        rule, cfg = self.model.rule("GATE_OBSTRUCTION"), rules.get("gate_obstruction")
        if rule and cfg:
            if stay.activity in rule.get("blocking_activities", []):
                stay.stopped_since = stay.stopped_since or self._now
                stopped = (self._now - stay.stopped_since).total_seconds()
                if stopped > cfg["minutes"] * 60:
                    self._raise_for("GATE_OBSTRUCTION", track, entity, rule["severity"][period],
                                    f"{label} has been stationary in the {name} lane for {_minutes(stopped)} min, "
                                    f"beyond the {cfg['minutes']} min limit, obstructing access.",
                                    started=stay.stopped_since)
            else:
                stay.stopped_since = None
                self._clear(("GATE_OBSTRUCTION", track.track_id, len(track.route)), self._frame["timestamp"])

    def _check_telemetry(self) -> None:
        t = self._frame["telemetry"]
        drone, zone_id = t["drone_id"], self._frame["zone_id"]
        stamp = self._frame["timestamp"]
        flying = t["flight_status"] != "DOCKED"

        def emit(name: str, severity: str, text: str) -> None:
            self._raise(name, ("drone",), severity, zone_id, drone, drone, "drone", None,
                        [self._frame["frame_number"]], text)

        rule = self.model.rule("LOW_BATTERY")
        if rule:
            battery = t["battery_percent"]
            if flying and battery < rule["critical_percent"]:
                emit("LOW_BATTERY", rule["severity"]["critical"],
                     f"{drone} battery is at {battery}%, below the critical level of {rule['critical_percent']}%.")
            elif flying and battery < rule["low_percent"]:
                emit("LOW_BATTERY", rule["severity"]["base"],
                     f"{drone} battery is at {battery}%, below the warning level of {rule['low_percent']}%.")
            else:
                self._clear(("LOW_BATTERY", "drone"), stamp)
        rule = self.model.rule("TELEMETRY_WARNING")
        if rule:
            issues = []
            if flying:
                if t["link_quality"] < rule["min_link_quality"]:
                    issues.append(f"link quality {t['link_quality']}% (minimum {rule['min_link_quality']}%)")
                if t["gps_satellites"] < rule["min_gps_satellites"]:
                    issues.append(f"{t['gps_satellites']} GPS satellites (minimum {rule['min_gps_satellites']})")
                if t["flight_status"] in ("PATROL", "HOVER") and not (
                        rule["min_altitude_m"] <= t["altitude_m"] <= rule["max_altitude_m"]):
                    issues.append(f"altitude {t['altitude_m']} m outside "
                                  f"{rule['min_altitude_m']}-{rule['max_altitude_m']} m")
                if t["speed_mps"] > rule["max_speed_mps"]:
                    issues.append(f"speed {t['speed_mps']} m/s (maximum {rule['max_speed_mps']} m/s)")
            if issues:
                level = "elevated" if t["link_quality"] < rule["critical_link_quality"] else "base"
                emit("TELEMETRY_WARNING", rule["severity"][level],
                     f"{drone} telemetry outside safe limits: {'; '.join(issues)}.")
            else:
                self._clear(("TELEMETRY_WARNING", "drone"), stamp)


def simulate_live_input(model: PropertyModel, *, object_class: str, zone_id: str, start: str,
                        minutes: int, activity: str = "present", registration: str | None = None,
                        access_pass: str = "none", entry: bool = False,
                        battery_percent: float = 90.0, link_quality: int = 95) -> dict[str, Any]:
    """Run an ad-hoc observation stream through a fresh engine without storing it."""
    from backend.apartment.generator import iso_timestamp
    from backend.apartment.schema import parse_clock

    begin = parse_clock(start)
    if not 1 <= minutes <= 600 or begin + minutes * 60 >= 86400:
        raise ValidationError("Duration must be 1-600 minutes and end on the same day")
    attrs: dict[str, Any] = ({"description": "ad-hoc person", "access_pass": access_pass}
                             if object_class == "person" else {"model": f"ad-hoc {object_class}"})
    if registration and object_class != "person":
        attrs["registration"] = registration
    step = max(15, minutes * 60 // 120)
    offsets = sorted(set(range(0, minutes * 60, step)) | {minutes * 60})
    engine = RuleEngine(model)
    for i, offset in enumerate(offsets, 1):
        engine.process_frame({
            "scenario_id": "LIVE", "frame_number": i, "timestamp": iso_timestamp(model, begin + offset),
            "zone_id": zone_id,
            "telemetry": {"drone_id": model.drone["drone_id"], "flight_status": "HOVER",
                          "battery_percent": battery_percent, "altitude_m": 30, "speed_mps": 0.5,
                          "link_quality": link_quality, "gps_satellites": 14},
            "observations": [{"simulated_track_id": "SIM-TRK-LIVE", "object_class": object_class,
                              "zone_id": zone_id, "activity": activity, "attributes": attrs,
                              "crossing": "entry" if entry and i == 1 else None,
                              "track_end": i == len(offsets)}],
        })
    engine.finish()
    return simulated({"frames": len(offsets), "events": engine.events, "alerts": engine.alerts})
