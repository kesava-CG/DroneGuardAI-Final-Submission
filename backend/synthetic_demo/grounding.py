"""Grounding for the Synthetic Drone Demo: the existing checks plus demo-specific rules."""

from __future__ import annotations

import copy
import re

from backend.synthetic_demo import reuse
from backend.synthetic_demo.schema import FLIGHT_STATUSES, MONITORING_STATUSES

G = reuse.grounding
_base_facts = G.build_facts

G.ZONE_WORDS = {
    "SIM-ZONE-GATE": r"\bgate\b",
    "SIM-ZONE-PED": r"\bwalkway\b|pedestrian (?:region|zone|area)",
    "SIM-ZONE-PARK": r"parking (?:area|zone|region|lot)|(?:fictional|simulated) parking",
    "SIM-ZONE-YARD": r"\byard\b",
    "SIM-ZONE-RESTR-P": r"\bentrance\b",
    "SIM-ZONE-RESTR-V": r"\bdepot\b",
}
G.ALLOWED_CAPS = {"ID", "IDs", "GPS", "DroneGuard", "INFO", "LOW", "MEDIUM", "HIGH"}

SIM_RE = re.compile(r"\b(?:simulat\w*|fictional|synthetic|demo)\b", re.I)
REAL_RE = re.compile(r"\b(?:kios|visdrone|yolo\w*|bytetrack|zenodo|dji|mavic|benchmark\w*|dataset|"
                     r"(?:real|actual|live|recorded|genuine)(?:[- ]world)? (?:footage|video|camera|recording|data|drone|feed)|"
                     r"camera footage|cctv|surveillance footage|not simulated|non-simulated|unsimulated)\b", re.I)
FOREIGN_ID_RE = re.compile(r"\b(?:P-\d+|SIM-KEVT-\d+|EVD-\d+-\d+)\b", re.I)
TRK_RE = re.compile(r"\bSIM-TRK-(\d+)\b", re.I)
EVT_RE = re.compile(r"\bSIM-EVT-(\d+)\b", re.I)
EVD_RE = re.compile(r"\bSIM-EVD-(\d+-\d+)\b", re.I)
INVENTED_RE = re.compile(r"\b(?:armed|gun|knife|package|backpack|bag|climbed|climbing|forced|broke|broken|"
                         r"motorcycle|bicycle|bus|pickup|lorry|animal|cat|flood|smoke|landed|landing|"
                         r"low battery|battery (?:warning|alert|critical)|signal loss|lost signal|malfunction\w*|"
                         r"latitude|longitude|coordinates of)\b", re.I)
STATUS_WORDS = {"TAKEOFF": r"\b(?:take[- ]?off|took off|takes off|taking off)\b",
                "PATROL": r"\b(?:patrolled|patrolling)\b",
                "HOVER": r"\bhover\w*\b",
                "RETURN": r"\breturn(?:ed|ing|s)? (?:to|toward|towards)\b"}


def _to_internal(text: str) -> str:
    text = TRK_RE.sub(lambda m: f"P-{int(m.group(1))}", text)
    text = EVT_RE.sub(r"SIM-KEVT-\1", text)
    return EVD_RE.sub(r"EVD-\1", text)


def _to_public(text: str) -> str:
    text = re.sub(r"\bP-(\d+)\b", lambda m: f"SIM-TRK-{int(m.group(1)):02d}", text)
    return text.replace("SIM-KEVT-", "SIM-EVT-").replace("EVD-", "SIM-EVD-")


def _map_ids(o):
    if isinstance(o, str):
        return _to_internal(o) if o.startswith(("SIM-EVT-", "SIM-EVD-")) else o
    if isinstance(o, list):
        return [_map_ids(v) for v in o]
    if isinstance(o, dict):
        return {k: _map_ids(v) for k, v in o.items()}
    return o


def _build_facts(results):
    facts = _base_facts(results)
    for r in results:
        if r["tool"] == "get_sim_telemetry" and r["telemetry"].get("focus_zone_id"):
            for f in facts:
                if f.kind == "telemetry":
                    f.zones.add(r["telemetry"]["focus_zone_id"])
        if r["tool"] == "get_frame":
            for o in r["observations"]:
                if "pred_track_id" in r["args"]:
                    break
                f = G.Fact("frame", ids={o["obs_id"]}, tracks={o["pred_track_id"]}, classes={o["class_name"]},
                           zones={o["zone_id"]} if o["zone_id"] else set())
                f.frames["other"].add(r["frame_number"])
                f.nums["confidence"].add(float(o["confidence"]))
                f.nums["tracks"].add(1.0)
                facts.append(f)
            # Let the whole-frame record carry the telemetry shown with it.
            tel = _base_facts([{"tool": "get_sim_telemetry", "telemetry": r["telemetry"]}])[0]
            for f in facts:
                if f.kind == "frame" and "class:person" in f.nums:
                    f.ids.add(r["telemetry"]["drone_id"])
                    f.nums.update(tel.nums)
            facts.append(tel)
        elif r["tool"] == "summarize_activity":
            tel = _base_facts([{"tool": "get_sim_telemetry", "telemetry": r["telemetry"]}])[0]
            for f in facts:
                if f.kind == "aggregate" and "class:person" in f.nums:
                    f.ids.add(r["telemetry"]["drone_id"])
                    f.nums.update(tel.nums)
                    f.nums["zones"].add(float(len(r["zones_monitored"])))
            facts.append(tel)
    return facts


G.build_facts = _build_facts


def _statuses(results) -> set[str]:
    out = set()
    for r in results:
        t = r.get("telemetry")
        for p in ([t, *t.get("phases", [])] if t else []):
            out |= {p[k] for k in ("flight_status", "monitoring_status") if p.get(k) and "," not in p[k]}
    return out


WHEN_CROSSED_RE = re.compile(r"\bframe (\d+),?\s+(?:when|as|where)\b[^.;]*?\b(?:cross(?:ed|es|ing)|enter(?:ed|s|ing))\b", re.I)


def _crossing_frame_problems(text, results):
    """'triggered at frame 5 when X crossed' wrongly dates the crossing to the trigger frame."""
    events = [e for r in results for e in r.get("events", []) if e["event_type"].endswith("INTRUSION")]
    out = []
    for m in WHEN_CROSSED_RE.finditer(text):
        named = [e for e in events if e["event_id"] in text.upper()] or \
            [e for e in events if e["track_id"] in text.upper()] or events
        if named and int(m.group(1)) not in {e["start_frame"] for e in named}:
            out.append(f"frame_mismatch:{m.group(1)}")
    return out


def grounding_problems(text: str, results: list[dict]) -> list[str]:
    if not text or not text.strip():
        return ["empty"]
    problems = []
    if not SIM_RE.search(text):
        problems.append("not_marked_simulated")
    if REAL_RE.search(text):
        problems.append("real_footage_claim")
    if INVENTED_RE.search(text):
        problems.append("unsupported_claim")
    problems += [f"unknown_id:{m.group(0).upper()}" for m in FOREIGN_ID_RE.finditer(text)]
    # Only the canonical spelling of demo IDs is accepted.
    for rx, width in ((TRK_RE, 2), (EVT_RE, 4)):
        problems += [f"unknown_id:{m.group(0)}" for m in rx.finditer(text) if len(m.group(1)) != width]

    problems += _crossing_frame_problems(text, results)
    seen = _statuses(results)
    for status, pat in STATUS_WORDS.items():
        if re.search(pat, text, re.I) and status not in seen:
            problems.append(f"unsupported_status:{status}")
    checked = text
    for status in (*FLIGHT_STATUSES, *MONITORING_STATUSES):
        if re.search(rf"\b{status}\b", text):
            if status in seen:
                checked = re.sub(rf"\b{status}\b", status.lower(), checked)
            else:
                problems.append(f"unsupported_status:{status}")

    checked = re.sub(r"\b(\d+)\s+(?:simulated|fictional|synthetic|demo|monitored)\s+(frames?|observations?)\b",
                     r"\1 \2", checked, flags=re.I)
    mapped = _map_ids(copy.deepcopy(results))
    problems += [_to_public(p) for p in G.grounding_problems(_to_internal(checked), mapped)]
    return list(dict.fromkeys(problems))
