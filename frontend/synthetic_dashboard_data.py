"""View model for the Synthetic Drone Demo operations dashboard.

Everything here is derived from the existing synthetic tools. No event or observation is created.
"""

from __future__ import annotations

import re
from collections import Counter

from backend.synthetic_demo import navigation as nav
from backend.synthetic_demo.schema import (CLASS_LABELS, DISCLAIMER, EVENT_LABELS, EVENT_TYPES, SCENE_NOTE,
                                           SEVERITIES, SOURCE_TYPE, TIME_NOTE, TRACK_NOTE, track_ref)

BANNER = "SYNTHETIC DEMONSTRATION — NO REAL DRONE FOOTAGE"
CATEGORIES = {"simulated_security": "Security rule", "simulated_observation": "Observation",
              "tracking_diagnostic": "Tracker diagnostic"}
OUTSIDE = "Outside zones"
# Dashboard palette per zone kind; the stored zone colours are left untouched.
ZONE_COLORS = {"restricted": "#f472b6", "pedestrian": "#34d399", "entry_exit": "#fbbf24",
               "monitored": "#22d3ee", "parking": "#818cf8"}


def tracks_of(e) -> list[str]:
    return [track_ref(t) for t in (e["related_track_ids"] or [e["pred_track_id"]])]


def kpis(t) -> list[dict]:
    s = t.summarize_activity()
    c = s["predicted_tracks_by_class"]
    zones = t.list_zones()
    restricted = sum(z["kind"] == "restricted" for z in zones["zones"])
    obs = Counter(o["class_name"] for f in t.frames for o in f["objects"])
    return [
        {"id": "events", "label": "Simulated Security Events", "value": s["total_events"],
         "note": f"Across {s['frames_monitored']} frames", "action": "Show all events"},
        {"id": "person", "label": "Person Tracks", "value": c["person"],
         "note": f"{obs['person']} simulated observations", "action": "Filter to person tracks"},
        {"id": "vehicle", "label": "Vehicle Tracks", "value": c["car"],
         "note": f"{obs['car']} simulated observations", "action": "Filter to vehicle tracks"},
        {"id": "zones", "label": "Monitored Security Zones", "value": zones["count"],
         "note": f"{restricted} restricted", "action": "Go to site activity map"},
        {"id": "high", "label": "HIGH-Severity Alerts", "value": s["by_severity"]["HIGH"],
         "note": f"Of {s['total_events']} simulated events", "action": "Filter to HIGH alerts"},
    ]


def _zone_spread(t, cls) -> list[dict]:
    seen = {}
    for f in t.frames:
        for o in f["objects"]:
            if o["class_name"] == cls:
                seen.setdefault(o["zone_id"], set()).add(o["pred_track_id"])
    rows = [{"key": z, "label": v["name"], "value": len(seen[z])} for z, v in t.zones.items() if z in seen]
    if None in seen:
        rows.append({"key": "", "label": OUTSIDE, "value": len(seen[None])})
    return rows


def charts(t) -> dict:
    s = t.summarize_activity()
    per_frame = [Counter(o["class_name"] for o in f["objects"]) for f in t.frames]
    return {
        "person": {"zones": _zone_spread(t, "person"), "series": [c["person"] for c in per_frame]},
        "vehicle": {"zones": _zone_spread(t, "car"), "series": [c["car"] for c in per_frame]},
        "category": [{"key": k, "label": CATEGORIES.get(k, k), "value": n} for k, n in s["by_category"].items()],
        "severity": [{"key": k, "label": k, "value": s["by_severity"][k]} for k in reversed(SEVERITIES)],
    }


def _of(t, *types):
    return [e for e in t.events if e["event_type"] in types]


def _card(cid, title, value, unit, rows, events, empty="No simulated events of this kind."):
    return {"id": cid, "title": title, "value": value, "unit": unit, "rows": rows,
            "events": [e["event_id"] for e in events], "empty": empty}


def metric_cards(t) -> list[dict]:
    rules = t.meta["policies"]["rules"]
    pzi = _of(t, "PERSON_ZONE_INTRUSION")
    zoo = _of(t, "ZONE_OCCUPANCY_OBSERVED")
    veh = _of(t, "SIMULATED_UNVERIFIED_VEHICLE", "VEHICLE_ZONE_INTRUSION")
    occ = _of(t, "RESTRICTED_AREA_OCCUPANCY")
    loi = _of(t, "POTENTIAL_PERSON_LOITERING")
    ok = {c["pred_track_id"] for c in t.checks if c["status"] == "SIMULATED_AUTHORIZED"}
    bad = {c["pred_track_id"] for c in t.checks if c["status"] != "SIMULATED_AUTHORIZED"}
    peak = max((e["measured"]["peak_tracks"] for e in occ), default=0)
    rao, ppl = rules["RESTRICTED_AREA_OCCUPANCY"], rules["POTENTIAL_PERSON_LOITERING"]
    return [
        _card("intrusion", "Person Intrusion Monitoring", len(pzi), "simulated crossing" + ("" if len(pzi) == 1 else "s"),
              [["Observed inside, no crossing", sum(e["class_name"] == "person" for e in zoo)],
               ["Confirming frames", t.meta["policies"]["stay"]["confirm_frames"]]], pzi),
        _card("vehicle", "Vehicle Security Monitoring", len(veh), "simulated vehicle event" + ("" if len(veh) == 1 else "s"),
              [["Tracks with simulated permit", len(ok)], ["Tracks without valid permit", len(bad)]], veh),
        _card("occupancy", "Restricted-Zone Occupancy", peak, "peak tracks in an event",
              [["Occupancy events", len(occ)],
               ["Threshold", f"{rao['min_tracks']} tracks · {rao['min_consecutive_frames']} frames"]], occ),
        _card("loitering", "Potential Loitering", len(loi), "simulated event" + ("" if len(loi) == 1 else "s"),
              [["Threshold", f"{ppl['min_observed_frames']} frames · {ppl['max_radius_px']:g} px"],
               ["Measured radius", f"{loi[0]['measured']['max_radius_px']:g} px" if loi else "—"]], loi),
    ]


def short(e) -> str:
    return re.sub(r" \(SIM-ZONE-[A-Z0-9-]+\)", "", e["explanation"])


def _event(e) -> dict:
    anchor = next(v for v in e["evidence"] if v["role"] in ("trigger", "last_seen"))
    keep = ("event_id", "event_type", "label", "category", "severity", "object_type", "zone_id", "zone_name",
            "start_frame", "trigger_frame", "end_frame", "evidence_frame", "rule_id", "rule_version",
            "policy_version", "thresholds", "measured", "explanation", "meaning", "authorization", "evidence",
            "provenance", "source_type")
    return {**{k: e[k] for k in keep}, "tracks": tracks_of(e), "short": short(e), "anchor": anchor["anchor"],
            "category_label": CATEGORIES.get(e["category"], e["category"]), "record": e}


FEED_DISCLAIMER = "SIMULATED VIDEO FEED — NO REAL DRONE OR CCTV FOOTAGE."
FEED_CAMERA = "CAMERA-01"
SURFACES = {"pedestrian": "walkway", "entry_exit": "gate", "monitored": "yard", "parking": "parking"}


def scene(t) -> dict:
    """Scenery for the simulated camera view, derived from the zones and scripted paths.

    This is decoration only. It adds no observations, events or telemetry.
    """
    paths = {}
    for f in t.frames:
        for o in f["objects"]:
            paths.setdefault(o["track_id"], []).append(o)
    areas = []
    for zid, z in t.zones.items():
        users = {o["class_name"] for p in paths.values() for o in p if o["zone_id"] == zid}
        kind = SURFACES.get(z["kind"]) or ("depot" if "car" in users else "entrance")
        areas.append({"zone_id": zid, "name": z["name"], "kind": kind, "rect": list(nav._rect(z))})
    routes = []
    for p in paths.values():
        pts = [list(p[0]["center"])]
        for o in p[1:]:
            if abs(o["center"][0] - pts[-1][0]) + abs(o["center"][1] - pts[-1][1]) >= 30:
                pts.append(list(o["center"]))
        if len(pts) > 1:
            routes.append({"kind": "road" if p[0]["class_name"] == "car" else "path", "points": pts})
    return {"camera": FEED_CAMERA, "disclaimer": FEED_DISCLAIMER, "source_type": SOURCE_TYPE,
            "areas": areas, "routes": routes,
            "occupied": sorted({tuple(o["center"]) for p in paths.values() for o in p})}


def payload(t) -> dict:
    sc = t.demo.scenario
    pol = t.meta["policies"]
    skip = {"rule_id", "version", "enabled", "severity", "zones", "source_type"}
    gate = t.zones.get("SIM-ZONE-GATE")
    road = None
    if gate:
        x1, _, x2, y2 = nav._rect(gate)
        road = [x1 + 20, y2, x2 - 20, t.meta["height"] - 40]
    return {
        "banner": BANNER, "disclaimer": DISCLAIMER, "source_type": SOURCE_TYPE,
        "notes": [SCENE_NOTE, TIME_NOTE, TRACK_NOTE],
        "scenario": {"id": t.meta["scenario_id"], "title": sc["title"], "property": sc["property_name"]},
        "width": t.meta["width"], "height": t.meta["height"], "road": road, "scene": scene(t),
        "frames": t.frames, "events": [_event(e) for e in t.events],
        "zones": [{**z, "color": ZONE_COLORS.get(z["kind"], z["color"])} for z in t.list_zones()["zones"]],
        "tracks": [{**tr, "object_type": CLASS_LABELS[tr["class_name"]]} for tr in t.tracks.values()],
        "severities": list(reversed(SEVERITIES)), "labels": EVENT_LABELS,
        "kpis": kpis(t), "charts": charts(t), "cards": metric_cards(t),
        "stay": {k: v for k, v in pol["stay"].items() if k != "source_type"},
        "rules": [{"rule_id": r["rule_id"], "event_type": k, "severity": r["severity"], "zones": r["zones"],
                   "thresholds": {a: v for a, v in r.items() if a not in skip}, "meaning": EVENT_TYPES[k][1]}
                  for k, r in pol["rules"].items()],
        "checks": [{**c, "track_id": track_ref(c["pred_track_id"])} for c in t.checks],
    }


def answer(r, t) -> dict:
    """Compact, display-only form of one analyst result."""
    tracks, frames = [], []
    for res in r.get("results", []):
        if res["tool"] == "get_frame":
            frames.append(res["frame_number"])
        if res["tool"] == "get_sim_telemetry" and "frame_number" in res["telemetry"]:
            frames.append(res["telemetry"]["frame_number"])
        if res["tool"] == "get_track_history":
            tracks.append(res["track"]["track_id"])
            frames.append(res["track"]["first_frame"])
    events = [t.by_id[i] for i in r["event_ids"]]
    for e in events:
        tracks += tracks_of(e)
        frames.append(e["trigger_frame"])
    return {"question": r["question"], "explanation": r["explanation"], "facts": r["facts"],
            "disclaimer": r["disclaimer"], "fallback": r["used_fallback"], "reason": r["fallback_reason"],
            "latency_ms": r["latency_ms"], "planner": r["planner"], "notice": r.get("limit_notice"),
            "plan": "; ".join(f"{c['tool']}({', '.join(f'{k}={v}' for k, v in c['args'].items())})"
                              for c in r["calls"]) or "no tool",
            "events": [{"id": e["event_id"], "severity": e["severity"], "label": e["label"]} for e in events],
            "frames": list(dict.fromkeys(frames)), "tracks": list(dict.fromkeys(tracks)),
            "evidence": [v for e in events for v in e["evidence_ids"]]}
