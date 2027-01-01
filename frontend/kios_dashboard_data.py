"""KIOS recorded-feed view model for the existing operations dashboard."""

from __future__ import annotations

from collections import Counter, defaultdict

from backend.kios_sim.geometry import contains
from backend.kios_sim.schema import EVENT_TYPES, SEVERITIES, track_ref


def _label(value: str) -> str:
    return " ".join(word.capitalize() for word in value.lower().split("_"))


def _event(record: dict, zones: dict) -> dict:
    pred_tracks = sorted({record["pred_track_id"], *record["related_track_ids"]})
    evidence = [{
        "evidence_id": item["evidence_id"],
        "role": item["role"],
        "frame_number": item["frame_number"],
        "track_id": track_ref(item["pred_track_id"]),
        "pred_track_id": item["pred_track_id"],
        "obs_id": item["obs_id"],
        "bbox": item["bbox"],
        "confidence": float(item["confidence"]),
    } for item in record["evidence"]]
    return {
        **record,
        "label": _label(record["event_type"]),
        "zone_name": zones[record["zone_id"]]["name"],
        "object_type": "vehicle" if record["class_name"] == "car" else "person",
        "tracks": [track_ref(track) for track in pred_tracks],
        "evidence": evidence,
        "short": record["explanation"],
        "anchor": evidence[-1]["bbox"][:2] if evidence else [0, 0],
        "category_label": _label(record["category"]),
        "record": record,
    }


def payload(t, video_url: str = "") -> dict:
    """Adapt saved KIOS predictions/events to the existing dashboard component schema.

    Observations are packed into flat per-track arrays ([frame, x1, y1, x2, y2, conf, zone_idx, ...])
    to keep the Streamlit component payload compact while preserving every saved observation.
    """
    n = int(t.meta["frames"])
    width, height = int(t.meta["width"]), int(t.meta["height"])
    sequence_id = str(t.meta["sequence_id"])
    zones = {z["zone_id"]: z for z in t.list_zones()["zones"]}
    zone_ids = list(zones.keys())
    zone_index = {zid: idx for idx, zid in enumerate(zone_ids)}

    events = [_event(e, zones) for e in t.events]
    events_at = defaultdict(list)
    for e in events:
        events_at[e["trigger_frame"]].append(e)

    rows = t._q(
        "SELECT o.frame_number, o.obs_id, o.pred_track_id, o.confidence, o.x1, o.y1, o.x2, o.y2, "
        "tr.class_name FROM observations AS o JOIN tracks AS tr USING (pred_track_id) "
        "ORDER BY o.pred_track_id, o.frame_number"
    )
    packed_map: dict[int, list] = defaultdict(list)
    track_cls: dict[int, int] = {}
    class_series = {"person": [0] * n, "vehicle": [0] * n}
    zone_tracks = {"person": defaultdict(set), "vehicle": defaultdict(set)}
    obs_id_exceptions: dict[str, str] = {}
    for row in rows:
        frame_number = int(row["frame_number"])
        pred_track_id = int(row["pred_track_id"])
        x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
        conf = float(row["confidence"])
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        zone_id = next((zid for zid, zone in zones.items() if contains(zone["polygon"], (cx, cy))), None)
        z_idx = zone_index[zone_id] if zone_id is not None else -1
        object_type = "vehicle" if row["class_name"] == "car" else "person"
        track_cls[pred_track_id] = 1 if object_type == "vehicle" else 0
        packed_map[pred_track_id].extend([
            frame_number,
            round(x1, 1),
            round(y1, 1),
            round(x2, 1),
            round(y2, 1),
            round(conf, 4),
            z_idx,
        ])
        expected_obs_id = f"{sequence_id}:{frame_number}:{pred_track_id}"
        if row["obs_id"] != expected_obs_id:
            obs_id_exceptions[f"{frame_number}:{pred_track_id}"] = row["obs_id"]
        class_series[object_type][frame_number - 1] += 1
        if zone_id is not None:
            zone_tracks[object_type][zone_id].add(track_ref(pred_track_id))

    packed_tracks = [[tid, track_cls[tid], pts] for tid, pts in packed_map.items()]

    telemetry_rows = t._q("SELECT * FROM sim_telemetry ORDER BY frame_number")
    telemetry_compact = [
        [float(r["altitude_m"]), float(r["battery_percent"]), float(r["link_quality_percent"]), int(r["gps_satellites"])]
        for r in telemetry_rows
    ]
    drone_ids = {r["drone_id"] for r in telemetry_rows}
    flight_statuses = {r["flight_status"] for r in telemetry_rows}
    telemetry_meta = {
        "drone_id": next(iter(drone_ids)) if len(drone_ids) == 1 else None,
        "flight_status": next(iter(flight_statuses)) if len(flight_statuses) == 1 else None,
        "monitoring_status": "SIMULATED MONITORING",
    }
    if telemetry_meta["drone_id"] is None or telemetry_meta["flight_status"] is None:
        telemetry_meta["per_frame"] = [[r["drone_id"], r["flight_status"]] for r in telemetry_rows]

    focus_zones = [
        zone_index[events_at[frame_number][0]["zone_id"]] if events_at[frame_number] else 0
        for frame_number in range(1, n + 1)
    ]

    zones_list = [
        {**zone, "event_count": sum(e["zone_id"] == zone["zone_id"] for e in events)}
        for zone in zones.values()
    ]
    summary = t.summarize_activity()
    zone_rows = lambda kind: [
        {"key": zone["zone_id"], "label": zone["name"], "value": len(zone_tracks[kind].get(zone["zone_id"], set()))}
        for zone in zones_list if zone_tracks[kind].get(zone["zone_id"])
    ]
    category_labels = {
        "simulated_security": "Security rule",
        "simulated_observation": "Observation",
        "tracking_diagnostic": "Tracker diagnostic",
    }
    category_counts = Counter(e["category"] for e in events)
    event_labels = {event_type: _label(event_type) for event_type in EVENT_TYPES}
    kpis = [
        {"id": "events", "label": "Simulated Security Events", "value": len(events), "note": f"Across {n} recorded frames", "action": "Show all events"},
        {"id": "person", "label": "Predicted Person Tracks", "value": summary["predicted_tracks_by_class"]["person"], "note": "Saved ByteTrack labels", "action": "Filter to person tracks"},
        {"id": "vehicle", "label": "Predicted Vehicle Tracks", "value": summary["predicted_tracks_by_class"]["car"], "note": "Saved ByteTrack labels", "action": "Filter to vehicle tracks"},
        {"id": "zones", "label": "Fictional Security Zones", "value": len(zones_list), "note": "SIMULATED zones", "action": "Go to site activity map"},
        {"id": "high", "label": "HIGH-Severity Simulated Alerts", "value": summary["by_severity"]["HIGH"], "note": f"Of {len(events)} simulated events", "action": "Filter to HIGH alerts"},
    ]

    policies = t.meta["policies"]
    skip = {"rule_id", "version", "enabled", "severity", "zones", "source_type"}
    rules = [{
        "rule_id": rule["rule_id"], "event_type": event_type, "severity": rule["severity"],
        "zones": rule["zones"],
        "thresholds": {key: value for key, value in rule.items() if key not in skip},
        "meaning": EVENT_TYPES[event_type][1],
    } for event_type, rule in policies["rules"].items()]
    event_groups = {
        "intrusion": [e for e in events if e["event_type"] in ("PERSON_ZONE_INTRUSION",)],
        "vehicle": [e for e in events if e["event_type"] in ("SIMULATED_UNVERIFIED_VEHICLE", "VEHICLE_ZONE_INTRUSION")],
        "occupancy": [e for e in events if e["event_type"] in ("RESTRICTED_AREA_OCCUPANCY", "ZONE_OCCUPANCY_OBSERVED")],
        "loitering": [e for e in events if e["event_type"] == "POTENTIAL_PERSON_LOITERING"],
    }
    card_titles = {"intrusion": "Person Intrusion Monitoring", "vehicle": "Vehicle Security Monitoring",
                   "occupancy": "Restricted-Zone Occupancy", "loitering": "Potential Loitering"}
    cards = [{
        "id": key, "title": card_titles[key], "value": len(group),
        "unit": "simulated event" + ("s" if len(group) != 1 else ""),
        "rows": [["Event category", category_labels.get(group[0]["category"], group[0]["category"]) if group else "—"],
                 ["Frames", str(n)]],
        "events": [e["event_id"] for e in group], "empty": "No simulated events of this kind.",
    } for key, group in event_groups.items()]

    disclaimer = (
        "RECORDED KIOS DRONE FOOTAGE. Saved YOLO and ByteTrack labels are model predictions; "
        "all 14 security events, zones, rules, authorizations, and telemetry are SIMULATED."
    )
    out = {
        "recorded": True,
        "video": video_url,
        "fps": float(t.meta["assumed_playback_fps"]),
        "frame_count": n,
        "frames": [],
        "sequence_id": sequence_id,
        "zone_ids": zone_ids,
        "focus_zones": focus_zones,
        "packed_tracks": packed_tracks,
        "obs_id_exceptions": obs_id_exceptions,
        "telemetry": telemetry_compact,
        "telemetry_meta": telemetry_meta,
        "observation_count": len(rows),
        "track_count": len(packed_tracks),
        "width": width,
        "height": height,
        "banner": "RECORDED DRONE FEED — KIOS DATASET · SECURITY EVENTS AND TELEMETRY SIMULATED",
        "disclaimer": disclaimer,
        "notes": [
            "24 FPS PLAYBACK RATE IS ASSUMED; ORIGINAL CAPTURE RATE UNKNOWN. Frame = floor(media_time × 24) + 1.",
            "The footage shows a parking area, not an apartment complex. Saved person and vehicle detections, ByteTrack predicted IDs, confidence values, and movement trails are model-prediction evidence. Track IDs are not identities.",
            "The 14 security events, zones, rules, authorizations, and telemetry are simulated and are not verified real incidents.",
        ],
        "scenario": {"id": sequence_id, "title": "Recorded KIOS drone footage", "property": "KIOS dataset"},
        "scene": {"camera": "KIOS DATASET", "disclaimer": "RECORDED DRONE FEED — KIOS DATASET · 24 FPS ASSUMED"},
        "zones": zones_list,
        "events": events,
        "labels": event_labels,
        "severities": list(reversed(SEVERITIES)),
        "kpis": kpis,
        "charts": {
            "person": {"zones": zone_rows("person"), "series": class_series["person"]},
            "vehicle": {"zones": zone_rows("vehicle"), "series": class_series["vehicle"]},
            "category": [{"key": key, "label": category_labels.get(key, _label(key)), "value": category_counts.get(key, 0)}
                          for key in category_labels if category_counts.get(key, 0)],
            "severity": [{"key": key, "label": key, "value": summary["by_severity"][key]} for key in reversed(SEVERITIES)],
        },
        "cards": cards,
        "stay": {key: value for key, value in policies["stay"].items() if key != "source_type"},
        "rules": rules,
        "checks": [{**check, "track_id": track_ref(check["pred_track_id"])} for check in t.checks],
    }
    return out


def answer(result: dict, t) -> dict:
    """Compact KIOS analyst response shape used by the existing dashboard chat."""
    frames, tracks = [], []
    for call in result.get("results", []):
        if call["tool"] == "get_frame":
            frames.append(call["frame_number"])
        if call["tool"] == "get_sim_telemetry" and "frame_number" in call["telemetry"]:
            frames.append(call["telemetry"]["frame_number"])
        if call["tool"] == "get_track_history":
            tracks.append(track_ref(call["track"]["pred_track_id"]))
            frames.append(call["track"]["first_frame"])
    events = [t.by_id[event_id] for event_id in result.get("event_ids", []) if event_id in t.by_id]
    for event in events:
        tracks.extend(track_ref(track) for track in {event["pred_track_id"], *event["related_track_ids"]})
        frames.append(event["trigger_frame"])
    return {
        "question": result["question"], "explanation": result["explanation"], "facts": result["facts"],
        "technical_evidence": result.get("technical_evidence", ""),
        "disclaimer": result["disclaimer"], "fallback": result["used_fallback"],
        "reason": result["fallback_reason"], "latency_ms": result["latency_ms"],
        "plan": "; ".join(f"{call['tool']}({', '.join(f'{key}={value}' for key, value in call['args'].items())})"
                           for call in result["calls"]) or "no tool",
        "events": [{"id": event["event_id"], "severity": event["severity"], "label": _label(event["event_type"])} for event in events],
        "frames": list(dict.fromkeys(frames)), "tracks": list(dict.fromkeys(tracks)),
        "evidence": [evidence_id for event in events for evidence_id in event["evidence_ids"]],
        "notice": result.get("limit_notice"),
    }
