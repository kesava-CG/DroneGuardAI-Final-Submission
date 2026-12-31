"""Deterministic frame generation and event generation for the Synthetic Drone Demo."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.synthetic_demo import reuse
from backend.synthetic_demo.schema import (CLASS_LABELS, CLASSES, EVENT_LABELS, EVENT_TYPES, FLIGHT_STATUSES,
                                           MONITORING_STATUSES, ORIGIN, PROVENANCE, REQUIRED_EVENT_FIELDS,
                                           SCENARIO_PATH, SOURCE_TYPE, Obs, Predictions, ValidationError, event_ref,
                                           sha256_obj, simulated, track_ref)

VERSION = "1.0"
CONF_STEPS = (0.0, 0.02, -0.01, 0.01, -0.02)


def _need(cond, msg):
    if not cond:
        raise ValidationError(msg)


def load_scenario(path: Path = SCENARIO_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _observations(sc) -> list[Obs]:
    w, h = sc["image_size"]
    n, out, seen = len(sc["frames"]), [], set()
    for t in sc["tracks"]:
        tid, cls = t["track"], t["class"]
        _need(isinstance(tid, int) and tid > 0 and tid not in seen, f"Invalid or duplicate track {tid!r}")
        seen.add(tid)
        _need(cls in CLASSES, f"Unknown class {cls!r}")
        _need(t["path"] and 1 <= t["start"] and t["start"] + len(t["path"]) - 1 <= n, f"Track {tid} is outside the sequence")
        _need(0 < t["confidence"] <= 1, f"Track {tid} has invalid confidence")
        bw, bh = sc["box_sizes"][cls]
        for i, (x, y) in enumerate(t["path"]):
            f = t["start"] + i
            box = (float(x - bw / 2), float(y - bh / 2), float(x + bw / 2), float(y + bh / 2))
            _need(0 <= box[0] and 0 <= box[1] and box[2] <= w and box[3] <= h, f"Track {tid} leaves the frame at {f}")
            conf = round(min(0.99, t["confidence"] + CONF_STEPS[(f + tid) % len(CONF_STEPS)]), 2)
            out.append(Obs(f"SIM-OBS-{f:02d}-{tid:02d}", f, tid, cls, conf, *box))
    return sorted(out, key=lambda o: (o.frame, o.track))


def _fixtures(sc, checksum):
    head = simulated({"fixture_version": VERSION})
    zones = []
    for z in sc["zones"]:
        x1, y1, x2, y2 = z["rect"]
        zones.append(simulated({**{k: v for k, v in z.items() if k != "rect"},
                                "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]}))
    vehicles = sc["authorized_vehicles"]
    return reuse.fixtures.parse_fixtures({
        "zones": {**head, "image_size": sc["image_size"], "zones": zones},
        "resident_vehicles": {**head, "vehicles": [simulated({k: v for k, v in a.items() if k != "track"}) for a in vehicles]},
        "visitor_authorizations": {**head, "authorizations": []},
        "policies": {**head, "policy_version": VERSION, "time_unit": "frames", "stay": simulated(sc["stay"]),
                     "rules": {k: simulated({"version": VERSION, "enabled": True, **r}) for k, r in sc["rules"].items()}},
        "telemetry": {**head, "flight_status": "PATROL", **sc["telemetry"]},
        "scenario_assignments": {**head, "scenario_id": sc["scenario_id"], "sequence_id": sc["sequence_id"],
                                 "prediction_sha256": checksum,
                                 "assignments": [simulated({"pred_track_id": a["track"], "authorization_ref": a["vehicle_id"]})
                                                 for a in vehicles]},
    })


def _zone_at(fx, point):
    return next((z for z, poly in fx.polygons.items() if reuse.geometry.contains(poly, point)), None)


def _frames(sc, fx, obs) -> list[dict[str, Any]]:
    base = fx.telemetry(len(sc["frames"]))
    frames = []
    for f, (spec, tel) in enumerate(zip(sc["frames"], base), 1):
        _need(spec["flight"] in FLIGHT_STATUSES and spec["status"] in MONITORING_STATUSES, f"Frame {f}: unknown status")
        _need(spec["focus"] in fx.zones and spec["text"].strip(), f"Frame {f}: invalid focus zone or description")
        tel = simulated({**tel, "flight_status": spec["flight"], "monitoring_status": spec["status"],
                         "focus_zone_id": spec["focus"],
                         "altitude_m": round(tel["altitude_m"] + spec.get("altitude_offset", 0), 1)})
        objects = [simulated({"obs_id": o.obs_id, "frame_number": f, "pred_track_id": o.track,
                              "track_id": track_ref(o.track), "class_name": o.cls,
                              "object_type": CLASS_LABELS[o.cls], "confidence": o.conf,
                              "bbox": [o.x1, o.y1, o.x2, o.y2], "center": list(o.center),
                              "zone_id": _zone_at(fx, o.center), "origin": SOURCE_TYPE})
                   for o in obs if o.frame == f]
        zones = [simulated({"zone_id": z, "name": v["name"], "kind": v["kind"],
                            "track_ids": [o["track_id"] for o in objects if o["zone_id"] == z]})
                 for z, v in fx.zones.items()]
        frames.append(simulated({"frame_number": f, "title": spec["title"],
                                 "description": f"[SIMULATED] {spec['text']}", "focus_zone_id": spec["focus"],
                                 "objects": objects, "zones": zones, "telemetry": tel}))
    return frames


def _explain(e, fx) -> str:
    ref, zone, m = track_ref(e["pred_track_id"]), fx.zones[e["zone_id"]]["name"].lower(), e["measured"]
    where = f"{zone} ({e['zone_id']})"
    kind = e["event_type"]
    if kind == "PERSON_ZONE_INTRUSION":
        return f"{ref} was observed crossing from outside into the {where} at frame {e['start_frame']}."
    if kind == "VEHICLE_ZONE_INTRUSION":
        return (f"{ref} was observed crossing from outside into the {where} at frame {e['start_frame']} "
                "with no valid simulated permit.")
    if kind == "ZONE_OCCUPANCY_OBSERVED":
        return f"{ref} was observed inside the {where} at frame {e['start_frame']} without an observed crossing."
    if kind == "SIMULATED_UNVERIFIED_VEHICLE":
        return (f"{ref} was observed in the {where} from frame {e['start_frame']} and has no valid simulated "
                "authorization.")
    if kind == "POTENTIAL_PERSON_LOITERING":
        return (f"{ref} stayed within {e['thresholds']['max_radius_px']:g} px of one point on the {where} "
                f"for {m['observed_frames']} observed frames.")
    if kind == "TRACKING_CONTINUITY_LOST":
        return (f"Tracker diagnostic: {ref} was last reported at frame {m['last_seen_frame']} in the {where} and had "
                f"no observation for the next {m['frames_without_observation']} frames.")
    members = ", ".join(map(track_ref, e["related_track_ids"]))
    return (f"{m['distinct_tracks']} demo person tracks ({members}) were inside the {where} together for "
            f"{m['consecutive_frames']} consecutive frames.")


def _event(i, e, fx, frames) -> dict[str, Any]:
    evidence = []
    for j, v in enumerate(e["evidence"], 1):
        evidence.append(simulated({**v, "evidence_id": f"SIM-EVD-{i:04d}-{j}", "track_id": track_ref(v["pred_track_id"]),
                                   "origin": SOURCE_TYPE,
                                   "frame_description": frames[v["frame_number"] - 1]["description"]}))
    p = e["provenance"]
    out = simulated({
        **e, "event_id": event_ref(i), "label": EVENT_LABELS[e["event_type"]], "frame_number": e["trigger_frame"],
        "track_id": track_ref(e["pred_track_id"]), "object_type": CLASS_LABELS[e["class_name"]],
        "zone_name": fx.zones[e["zone_id"]]["name"], "explanation": _explain(e, fx),
        "rule": simulated({"rule_id": e["rule_id"], "version": e["rule_version"],
                           "description": EVENT_TYPES[e["event_type"]][1]}),
        "evidence": evidence, "evidence_ids": [v["evidence_id"] for v in evidence],
        "provenance": {**PROVENANCE, "origin": ORIGIN, "real_footage_used": False,
                       "scenario_id": p["scenario_id"], "sequence_id": p["sequence_id"],
                       "observations_sha256": p["prediction_sha256"]},
    })
    _need(all(out.get(k) not in (None, "", [], {}) for k in REQUIRED_EVENT_FIELDS), "Incomplete event record")
    return out


@dataclass(frozen=True)
class Demo:
    scenario: dict
    fixtures: Any
    frames: list
    events: list
    tracks: list
    stays: list
    checks: list
    checksum: str


def build(scenario: dict[str, Any] | None = None) -> Demo:
    sc = copy.deepcopy(scenario if scenario is not None else load_scenario())
    try:
        _need(sc.get("source_type") == SOURCE_TYPE, "Scenario source_type must be SIMULATED")
        _need(str(sc["sequence_id"]).startswith("SIM-") and str(sc["scenario_id"]).startswith("SIM-"),
              "Scenario identifiers must start with SIM-")
        _need(sc["frames"], "Scenario has no frames")
        obs = _observations(sc)
        checksum = sha256_obj([asdict(o) for o in obs])
        fx = _fixtures(sc, checksum)
        frames = _frames(sc, fx, obs)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValidationError(f"Malformed scenario: {exc!r}") from exc
    w, h = sc["image_size"]
    res = reuse.engine.generate(Predictions(sc["sequence_id"], len(frames), w, h, checksum, obs), fx)
    events = [_event(i, e, fx, frames) for i, e in enumerate(res["events"], 1)]
    tracks = [simulated({**t, "track_id": track_ref(t["pred_track_id"]), "origin": SOURCE_TYPE}) for t in res["tracks"]]
    checks = sorted(res["auth_checks"], key=lambda c: (c["checked_frame"], c["pred_track_id"], c["zone_id"]))
    stays = sorted(res["stays"], key=lambda s: (s["start_frame"], s["pred_track_id"], s["zone_id"]))
    return Demo(sc, fx, frames, events, tracks, stays, checks, checksum)


@lru_cache(maxsize=1)
def default_demo() -> Demo:
    return build()
