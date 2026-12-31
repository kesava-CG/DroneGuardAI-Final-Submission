"""Loading and validation of the simulated fixtures."""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.kios_sim import geometry
from backend.kios_sim.schema import (CONFIG_DIR, EVENT_TYPES, ID_PATTERNS, SEVERITIES, SOURCE_TYPE,
                                     StaleAssignmentError, ValidationError, sha256_obj, simulated)

FILES = ("zones", "resident_vehicles", "visitor_authorizations", "policies", "telemetry", "scenario_assignments")
STAY_KEYS = ("confirm_frames", "max_gap_frames", "exit_tolerance_frames", "min_outside_frames", "max_transition_gap_frames")
RULE_KEYS = {
    "PERSON_ZONE_INTRUSION": (), "VEHICLE_ZONE_INTRUSION": (), "ZONE_OCCUPANCY_OBSERVED": (),
    "SIMULATED_UNVERIFIED_VEHICLE": ("min_observed_frames",),
    "POTENTIAL_PERSON_LOITERING": ("min_observed_frames",),
    "TRACKING_CONTINUITY_LOST": ("min_track_observations", "missing_frames"),
    "RESTRICTED_AREA_OCCUPANCY": ("min_tracks", "min_consecutive_frames", "cooldown_frames"),
}
RULE_CLASS = {"PERSON_ZONE_INTRUSION": "person", "VEHICLE_ZONE_INTRUSION": "car"}


def _need(cond, msg):
    if not cond:
        raise ValidationError(msg)


def _int(v, name, low=1):
    _need(isinstance(v, int) and not isinstance(v, bool) and v >= low, f"{name} must be an integer >= {low}")


def _id(kind, v):
    _need(isinstance(v, str) and ID_PATTERNS[kind].match(v), f"Invalid fictional {kind} id: {v!r}")


def _sim(rec, name):
    _need(isinstance(rec, dict) and rec.get("source_type") == SOURCE_TYPE, f"{name}: source_type must be SIMULATED")


@dataclass
class Fixtures:
    raw: dict[str, Any]
    zones: dict[str, dict] = field(default_factory=dict)
    polygons: dict[str, list] = field(default_factory=dict)
    grants: dict[str, dict] = field(default_factory=dict)
    assignments: dict[int, str] = field(default_factory=dict)

    @property
    def policies(self):
        return self.raw["policies"]

    @property
    def checksum(self):
        return sha256_obj(self.raw)

    def zone_classes(self, zone_id) -> set[str]:
        rules = self.policies["rules"]
        return {c for t, c in RULE_CLASS.items() if zone_id in rules[t]["zones"]}

    def check_pin(self, sequence_id: str, checksum: str, car_tracks: set[int]):
        a = self.raw["scenario_assignments"]
        if a["sequence_id"] != sequence_id or a["prediction_sha256"] != checksum:
            raise StaleAssignmentError(
                f"Stale scenario assignments: written for {a['prediction_sha256'][:12]}, predictions are {checksum[:12]}")
        for t in self.assignments:
            _need(t in car_tracks, f"Assignment refers to P-{t}, which is not a predicted car track")

    def authorize(self, track: int, zone_id: str, frame: int) -> dict[str, Any]:
        """Simulated authorization lookup. Only fixture records are consulted."""
        ref = self.assignments.get(track)
        g = self.grants.get(ref)
        if g is None:
            status = "SIMULATED_NO_ASSIGNMENT"
        elif g.get("valid_from_frame") is not None and frame < g["valid_from_frame"]:
            status = "SIMULATED_NOT_YET_VALID"
        elif g.get("valid_to_frame") is not None and frame > g["valid_to_frame"]:
            status = "SIMULATED_EXPIRED"
        elif zone_id not in g["permitted_zones"]:
            status = "SIMULATED_ZONE_NOT_PERMITTED"
        else:
            status = "SIMULATED_AUTHORIZED"
        return simulated({"status": status, "authorization_ref": ref, "sim_vehicle_id": g["vehicle_id"] if g else None,
                          "grant_type": g["grant_type"] if g else None, "zone_id": zone_id, "checked_frame": frame})

    def telemetry(self, frames: int) -> list[dict[str, Any]]:
        t = self.raw["telemetry"]
        rng = random.Random(t["seed"])
        j = lambda k: round(t[k]["base"] + rng.uniform(-t[k]["jitter"], t[k]["jitter"]), 1)
        b = t["battery_percent"]
        return [simulated({"frame_number": f, "drone_id": t["drone_id"], "flight_status": t["flight_status"],
                           "altitude_m": j("altitude_m"),
                           "battery_percent": round(b["start"] + (b["end"] - b["start"]) * (f - 1) / max(frames - 1, 1), 2),
                           "link_quality_percent": min(100.0, j("link_quality_percent")),
                           "gps_satellites": int(round(j("gps_satellites")))}) for f in range(1, frames + 1)]


def load_raw(config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    return {n: json.loads((Path(config_dir) / f"{n}.json").read_text(encoding="utf-8")) for n in FILES}


def load_fixtures(config_dir: Path = CONFIG_DIR) -> Fixtures:
    return parse_fixtures(load_raw(config_dir))


def parse_fixtures(raw: dict[str, Any]) -> Fixtures:
    try:
        return _parse(raw)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValidationError(f"Malformed fixture: {exc!r}") from exc


def _parse(raw) -> Fixtures:
    fx = Fixtures(raw)
    for n in FILES:
        _sim(raw[n], n)
        _need(raw[n].get("fixture_version"), f"{n}: fixture_version missing")
    w, h = raw["zones"]["image_size"]
    for z in raw["zones"]["zones"]:
        _sim(z, "zone"); _id("zone", z["zone_id"])
        _need(z["zone_id"] not in fx.zones, f"Duplicate zone {z['zone_id']}")
        fx.zones[z["zone_id"]] = z
        fx.polygons[z["zone_id"]] = geometry.validate_polygon(z["polygon"], w, h, z["zone_id"])
    for a, b in itertools.combinations(fx.polygons, 2):
        _need(not geometry.overlaps(fx.polygons[a], fx.polygons[b]), f"Zones {a} and {b} overlap")

    def zones_ok(ids, name):
        _need(isinstance(ids, list) and all(i in fx.zones for i in ids), f"{name}: unknown zone in {ids}")

    for v in raw["resident_vehicles"]["vehicles"]:
        _sim(v, "vehicle"); _id("vehicle", v["vehicle_id"]); _id("registration", v["registration"]); _id("unit", v["unit"])
        zones_ok(v["permitted_zones"], v["vehicle_id"])
        _need(v["vehicle_id"] not in fx.grants, f"Duplicate {v['vehicle_id']}")
        fx.grants[v["vehicle_id"]] = {**v, "grant_type": "SIMULATED_RESIDENT"}
    for p in raw["visitor_authorizations"]["authorizations"]:
        _sim(p, "pass"); _id("pass", p["pass_id"]); _id("vehicle", p["vehicle_id"])
        _id("registration", p["registration"]); _id("unit", p["host_unit"])
        zones_ok(p["permitted_zones"], p["pass_id"])
        _int(p["valid_from_frame"], "valid_from_frame"); _int(p["valid_to_frame"], "valid_to_frame", p["valid_from_frame"])
        _need(p["pass_id"] not in fx.grants, f"Duplicate {p['pass_id']}")
        fx.grants[p["pass_id"]] = {**p, "grant_type": "SIMULATED_VISITOR"}

    pol = raw["policies"]
    _need(pol.get("policy_version") and pol.get("time_unit") == "frames", "Policies need a version and time_unit 'frames'")
    _sim(pol["stay"], "stay")
    for k in STAY_KEYS:
        _int(pol["stay"][k], k, 0 if k in ("max_gap_frames", "exit_tolerance_frames") else 1)
    _need(0 <= pol["stay"]["min_mean_confidence"] <= 1, "min_mean_confidence out of range")
    _need(set(pol["rules"]) == set(EVENT_TYPES), "Policies must define exactly the supported event types")
    for t, r in pol["rules"].items():
        _sim(r, t); _id("rule", r["rule_id"])
        _need(r.get("version") and isinstance(r["enabled"], bool) and r["severity"] in SEVERITIES, f"{t}: invalid rule header")
        zones_ok(r["zones"], t)
        for k in RULE_KEYS[t]:
            _int(r[k], f"{t}.{k}", 0 if k == "cooldown_frames" else 2 if k == "min_tracks" else 1)
        if t in RULE_CLASS or t in ("ZONE_OCCUPANCY_OBSERVED", "RESTRICTED_AREA_OCCUPANCY"):
            _need(all(fx.zones[z]["kind"] == "restricted" for z in r["zones"]), f"{t} applies only to restricted zones")
    radius = pol["rules"]["POTENTIAL_PERSON_LOITERING"]["max_radius_px"]
    _need(isinstance(radius, (int, float)) and radius > 0, "max_radius_px must be positive")

    tel = raw["telemetry"]
    _id("drone", tel["drone_id"]); _int(tel["seed"], "seed", 0)

    a = raw["scenario_assignments"]
    _need(isinstance(a["prediction_sha256"], str) and len(a["prediction_sha256"]) == 64, "prediction_sha256 missing")
    for link in a["assignments"]:
        _sim(link, "assignment"); _int(link["pred_track_id"], "pred_track_id", 0)
        _need(link["authorization_ref"] in fx.grants, f"Unknown authorization {link['authorization_ref']}")
        _need(link["pred_track_id"] not in fx.assignments, "Duplicate assignment")
        fx.assignments[link["pred_track_id"]] = link["authorization_ref"]
    return fx
