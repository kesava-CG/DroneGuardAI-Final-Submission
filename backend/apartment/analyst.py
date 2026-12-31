"""Grounded natural-language analyst for the apartment simulation.

Flow: plan (Gemini or keyword router) -> allowlisted read-only tools ->
deterministic answer -> optional Gemini phrasing -> grounding check.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from backend.agent.analyst import LLM_TIMEOUT_SECONDS, UNSUPPORTED_TERMS, OptionalLLMClient
from backend.apartment.schema import ANSWER_LABEL, DB_PATH, ValidationError, format_clock
from backend.apartment.tools import ALLOWED_TOOLS, ApartmentTools

LOGGER = logging.getLogger("droneguard.apartment")

SAMPLE_QUESTIONS = (
    "Which vehicles entered the apartment today?",
    "Which vehicles remained in visitor parking beyond the threshold?",
    "Were there any restricted-zone intrusions?",
    "Which people were observed near the main gate?",
    "Show all high-severity apartment alerts.",
    "What happened between 8 AM and 9 AM?",
    "Which vehicles moved from the main gate to resident parking?",
)

TOOL_SPECS = {
    "daily_summary": "One-sentence summary and totals for the day. Args: none.",
    "list_entries": "Entities that entered the property, grouped per entity with entry count. "
                    "Args: category, object_class, role, start, end, min_entries (2 for repeat entries).",
    "list_exits": "Entities that exited. Args: category, object_class, role, start, end.",
    "list_alerts": "Security alerts with recommendations. Args: rule, rule_group, zone, severity "
                   "(LOW|MEDIUM|CRITICAL), min_severity (use HIGH for high-severity), category "
                   "(person|vehicle|drone), entity_id, start, end.",
    "explain_alert": "Details, evidence and recommendation for one alert. Args: alert_id.",
    "find_entities": "Entities observed, optionally in a zone or time window. "
                     "Args: category, object_class, zone, role, query, start, end.",
    "find_transitions": "Movements between zones. Args: from_zone, to_zone, category, object_class, start, end.",
    "entity_history": "Full visit history, route and alerts of one entity. Args: entity_id or query, category.",
    "timeline": "What happened in a time window. Args: start, end, zone, category.",
    "get_frame": "One sampled frame. Args: frame_number.",
    "get_telemetry": "Drone battery, link and GPS summary. Args: start, end.",
    "zone_activity": "Per-zone activity, purpose and rules. Args: zone.",
}

CLASS_WORDS = {
    "car": "car", "cars": "car", "sedan": "car", "suv": "car", "hatchback": "car",
    "truck": "truck", "trucks": "truck", "pickup": "truck", "lorry": "truck",
    "bus": "bus", "buses": "bus", "motorcycle": "motorcycle", "motorcycles": "motorcycle",
    "motorbike": "motorcycle", "motorbikes": "motorcycle", "scooter": "motorcycle",
    "bicycle": "bicycle", "bicycles": "bicycle", "bike": "bicycle", "bikes": "bicycle",
    "cyclist": "bicycle", "cyclists": "bicycle",
    "person": "person", "people": "person", "persons": "person", "pedestrian": "person",
    "pedestrians": "person", "someone": "person", "anyone": "person",
}
RULE_WORDS = (
    (r"overstay|over-stay|over stay|beyond (the )?(allowed |permitted |configured )?(threshold|limit|time)|"
     r"(exceed|over|past) (the )?(\w+ )?(threshold|limit)|too long|longer than", {"rule": "PARKING_OVERSTAY"}),
    (r"loiter|linger", {"rule": "LOITERING"}),
    (r"intru|trespass|restricted|breach|unauthori[sz]ed (entry|access)", {"rule_group": "intrusion"}),
    (r"unverified|unregistered|unknown vehicle|unauthori[sz]ed vehicle", {"rule": "UNVERIFIED_VEHICLE"}),
    (r"suspicious|circling", {"rule": "SUSPICIOUS_MOVEMENT"}),
    (r"after[- ]hours|outside (its )?opening", {"rule": "AFTER_HOURS_PRESENCE"}),
    (r"obstruct|block|emergency", {"rule": "GATE_OBSTRUCTION"}),
    (r"low battery|battery (alert|warning)", {"rule": "LOW_BATTERY"}),
    (r"telemetry (alert|warning)", {"rule_group": "telemetry"}),
    (r"repeat[- ]entry alert", {"rule": "REPEAT_ENTRY"}),
)
OUT_OF_SCOPE = UNSUPPORTED_TERMS + ("theft", "robbery", "burglar", "fight", "accident", "flood", "dog", "helicopter")
FOLLOWUP_RE = re.compile(
    r"\b(it|its|that|this|those|these|them|they|their|he|she|him|her|same|former|latter|next|then|"
    r"what about|how about|and the|only|just the|why|again|come back|came back|return(ed)?|"
    r"the (first|second|third|last|latest)( one)?|which one|of those|recommend\w*|should (i|we|the operator)|"
    r"what to do|explain|more detail|tell me more)\b")
ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": -1, "latest": -1}


# ------------------------------------------------------------------ time parsing
_T = r"(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?"


def _to_seconds(h: str, m: str | None, mer: str | None) -> int | None:
    hour, minute = int(h), int(m or 0)
    if minute > 59:
        return None
    if mer:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if mer.startswith("p") else 0)
    elif hour > 24 or (hour == 24 and minute):
        return None
    return hour * 3600 + minute * 60


def parse_time_window(text: str) -> tuple[str, str] | None:
    t = text.lower().replace("midnight", "00:00").replace("noon", "12:00")
    t = re.sub(r"sim-[a-z]+-\d+|frame\s*#?\s*\d+", " ", t)
    t = re.sub(r"(\d)\s*o'?clock", r"\1:00", t)
    rng = re.search(rf"(?:between|from)?\s*\b{_T}\s*(?:and|to|-|–|until|till)\s*{_T}(?![\w:])", t)
    if rng:
        h1, m1, a1, h2, m2, a2 = rng.groups()
        if a1 or a2 or m1 or m2 or re.search(r"between|from", rng.group(0)):
            if a2 and not a1:
                a1 = a2 if int(h1) % 12 <= int(h2) % 12 else ("am" if a2.startswith("p") else "pm")
            if a1 and not a2:
                a2 = a1
            s, e = _to_seconds(h1, m1, a1), _to_seconds(h2, m2, a2)
            if s is not None and e is not None:
                if e == 0:
                    e = 86400
                if s != e:
                    return format_clock(s), format_clock(e)
    for word, before in (("after|since", False), ("before|until|prior to", True)):
        m = re.search(rf"\b(?:{word})\s+{_T}", t)
        if m and (m[2] or m[3]):
            s = _to_seconds(*m.groups())
            if s is not None:
                return ("00:00", format_clock(s)) if before else (format_clock(s), "24:00")
    m = re.search(rf"\b(?:at|around)\s+{_T}", t)
    if m and (m[2] or m[3]):
        s = _to_seconds(*m.groups())
        if s is not None:
            return format_clock(max(0, s - 900)), format_clock(min(86400, s + 900))
    for word, window in (("morning", ("06:00", "12:00")), ("afternoon", ("12:00", "17:00")),
                         ("evening", ("17:00", "21:00"))):
        if re.search(rf"\b{word}\b", t):
            return window
    return None


# ------------------------------------------------------------------------ memory
@dataclass
class Memory:
    calls: list[dict[str, Any]] = field(default_factory=list)
    entity_ids: list[str] = field(default_factory=list)
    alert_ids: list[str] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)

    def snapshot(self) -> dict[str, Any]:
        return {"previous_calls": self.calls, "entities_in_context": self.entity_ids[:15],
                "alerts_in_context": self.alert_ids[:15], "recent_turns": self.history[-2:]}


def _severity_args(t: str) -> dict[str, str]:
    if re.search(r"\bhigh\b|\bsevere\b|\bserious\b|\burgent\b", t):
        return {"min_severity": "HIGH"}
    if re.search(r"\bcritical\b", t):
        return {"severity": "CRITICAL"}
    if re.search(r"\bmedium\b|\bmoderate\b", t):
        return {"min_severity": "MEDIUM"} if re.search(r"(or|and) (above|higher)", t) else {"severity": "MEDIUM"}
    if re.search(r"\blow\b(?![- ]battery)", t):
        return {"severity": "LOW"}
    return {}


class Router:
    """Deterministic keyword planner."""

    def __init__(self, tools: ApartmentTools) -> None:
        self.tools = tools
        self.colors = {e["color"] for e in tools.entities.values() if e["color"]}
        self.distinct = {"pickup", "school bus", "delivery truck", "courier", "hooded", "backpack",
                         "stroller", "kurta", "tracksuit", "grey cap", "checked shirt", "navy jacket",
                         "beige shirt", "laptop bag"}

    def _named_entity(self, t: str) -> str | None:
        m = re.search(r"sim-(veh|per|reg)-\d+", t)
        if m:
            return m.group(0).upper()
        color = next((c for c in sorted(self.colors, key=len, reverse=True)
                      if re.search(rf"\b{c}\b", t)), None)
        has_class = any(re.search(rf"\b{w}\b", t) for w in CLASS_WORDS)
        if color and (has_class or re.search(r"\b(vehicle|one)\b", t)):
            return t
        if any(w in t for w in self.distinct) and not re.search(r"\b(which|all|how many|list)\b", t):
            return t
        return None

    def _pick(self, t: str, ids: list[str]) -> str | None:
        if not ids:
            return None
        for word, idx in ORDINALS.items():
            if re.search(rf"\b{word}\b", t) and idx < len(ids):
                return ids[idx]
        return ids[0] if len(ids) == 1 else None

    def plan(self, question: str, memory: Memory) -> list[dict[str, Any]] | None:
        """Return tool calls, [] for unsupported, or None if not understood."""
        t = " " + question.lower().strip() + " "
        if any(re.search(rf"\b{w}", t) for w in OUT_OF_SCOPE):
            return []
        window = parse_time_window(t)
        if not window and re.search(r"\b(at night|during the night|overnight|night[- ]?time|tonight)\b", t):
            window = tuple(self.tools.model.config["night_hours"])
        tw = {"start": window[0], "end": window[1]} if window else {}
        zones = [z for _, z in self.tools.model.find_zones(t)]
        zone = zones[0] if zones else None
        cls = next((c for w, c in CLASS_WORDS.items() if re.search(rf"\b{w}\b", t)), None)
        category = "person" if cls == "person" else ("vehicle" if cls or re.search(r"\bvehicles?\b", t) else None)
        if re.search(r"\bwho\b", t) and not category:
            category = "person"
        cls_arg = {"object_class": cls} if cls and cls != "person" else {}
        role = next((r for r in ("resident", "visitor", "service", "unverified")
                     if re.search(rf"\b{r}s?'?s? (vehicles?|cars?|trucks?)\b", t)), None)
        sev = _severity_args(t)
        rule = next((dict(r) for pat, r in RULE_WORDS if re.search(pat, t)), {})
        asks_alerts = bool(re.search(r"\b(alerts?|incidents?|alarms?|warnings?|violations?)\b", t))
        asks_action = bool(re.search(r"recommend|should (i|we|the operator|security)|what (action|to do)|"
                                     r"action|respond|next step", t))
        asks_why = bool(re.search(r"\bwhy\b|explain|detail|tell me more|evidence", t))

        def one(tool: str, **args: Any) -> list[dict[str, Any]]:
            return [{"tool": tool, "args": {k: v for k, v in args.items() if v is not None}}]

        m = re.search(r"sim-alr-\d+", t)
        if m:
            return one("explain_alert", alert_id=m.group(0).upper())
        m = re.search(r"\bframe\s*#?\s*(\d+)", t)
        if m:
            return one("get_frame", frame_number=int(m.group(1)))

        named = self._named_entity(t)
        if named:
            if named.startswith("SIM-VEH") or named.startswith("SIM-PER"):
                return one("list_alerts", entity_id=named, **sev) if asks_alerts else one("entity_history", entity_id=named)
            ids = self.tools.match_entities(named, category)
            if len(ids) == 1:
                return one("list_alerts", entity_id=ids[0], **sev) if asks_alerts else one("entity_history", entity_id=ids[0])
            return one("entity_history", query=question, category=category)

        # Follow-ups that depend on the previous turn.
        prev = memory.calls[0] if memory.calls else None
        if prev and (FOLLOWUP_RE.search(t) or re.match(r"\s*(and|also|but)\b", t)):
            standalone = bool(rule) or (len(zones) >= 2)
            if (asks_action or asks_why) and not standalone:
                if memory.alert_ids:
                    pick = self._pick(t, memory.alert_ids)
                    if pick:
                        return one("explain_alert", alert_id=pick)
                    if prev["tool"] == "list_alerts":
                        return [prev]
                    return [{"tool": "explain_alert", "args": {"alert_id": a}} for a in memory.alert_ids[:3]]
                if len(memory.entity_ids) == 1:
                    return one("entity_history", entity_id=memory.entity_ids[0])
            refers = re.search(r"\b(it|its|that|this|he|she|him|her|same|the (first|second|third|fourth|last|latest)|"
                               r"come back|came back|return(ed)?|go next|went next|again)\b", t)
            if refers and not standalone and not re.search(r"\b(which|what) (vehicles|people)\b", t):
                candidates = memory.entity_ids
                if cls:
                    candidates = [e for e in candidates if self.tools.entities[e]["object_class"] == cls] or candidates
                pick = self._pick(t, candidates)
                if pick:
                    if asks_alerts:
                        return one("list_alerts", entity_id=pick, **sev)
                    return one("entity_history", entity_id=pick)
                if cls and cls != "person":
                    return one("entity_history", query=cls, category="vehicle")
            if not standalone and (sev or zone or tw or category or role) and re.search(
                    r"what about|how about|\bonly\b|just the|\bthose\b|\bthem\b|\bthese\b|^\s*(and|also|but)\b|which of", t):
                return [self._refine(prev, sev, zone, tw, category, cls_arg, role)]

        if len(zones) >= 2 and re.search(r"\b(from|to|into|towards?|moved?|went|go|drove|travel)", t):
            return one("find_transitions", from_zone=zones[0], to_zone=zones[1],
                       category=category or "vehicle", **cls_arg, **tw)
        if rule:
            args = dict(rule)
            if args.get("rule_group") == "intrusion" and category:
                args = {"rule": "VEHICLE_RESTRICTED_ZONE" if category == "vehicle" else "PERSON_RESTRICTED_ZONE"}
            return one("list_alerts", zone=zone, **args, **sev, **tw)
        if asks_alerts or sev or asks_action:
            return one("list_alerts", zone=zone, category=category, **sev, **tw)
        if re.search(r"\b(twice|two times|more than once|multiple times|repeat\w*|re-?enter\w*)\b", t):
            return one("list_entries", category=category or "vehicle", min_entries=2, **cls_arg, **tw)
        if re.search(r"battery|telemetry|\bgps\b|link quality|signal|altitude|drone (status|health)", t):
            return one("get_telemetry", **tw)
        if re.search(r"summar|overview|one sentence|recap|status of the day|how was", t):
            return one("daily_summary")
        if re.search(r"\b(exit\w*|left|leav\w*|depart\w*)\b", t) and not re.search(r"enter", t):
            return one("list_exits", category=category or "vehicle", role=role, **cls_arg, **tw)
        if re.search(r"\b(enter\w*|entr(y|ies)|arriv\w*|came in|came into|returned|came back)\b", t) and zone in (None, "main_gate"):
            return one("list_entries", category=category or "vehicle", role=role, **cls_arg, **tw)
        if zone and category == "vehicle" and re.search(r"\b(enter\w*|went|moved|drove)\b", t):
            return one("find_transitions", to_zone=zone, category="vehicle", **cls_arg, **tw)
        if category and (zone or tw or re.search(r"\b(which|who|list|show|how many|seen|observed|spotted|all)\b", t)):
            return one("find_entities", category=category, zone=zone, role=role, **cls_arg, **tw)
        if tw:
            return one("timeline", zone=zone, **tw)
        if zone or re.search(r"\bzones?\b|busiest|activity", t):
            if zone and re.search(r"happen|going on", t):
                return one("timeline", zone=zone)
            return one("zone_activity", zone=zone)
        if re.search(r"what happened|timeline|today", t):
            return one("daily_summary")
        return None

    def _refine(self, prev, sev, zone, tw, category, cls_arg, role) -> dict[str, Any]:
        import inspect
        tool, args = prev["tool"], dict(prev["args"])
        if sev and tool != "list_alerts":
            tool = "list_alerts"
            args = {k: v for k, v in args.items() if k in ("zone", "start", "end", "category", "entity_id")}
        if tool in ("explain_alert", "entity_history", "daily_summary", "get_frame") and (zone or tw):
            tool, args = "timeline", {}
        allowed = inspect.signature(getattr(self.tools, tool)).parameters
        if sev:
            args.pop("severity", None); args.pop("min_severity", None); args.update(sev)
        if zone:
            args["to_zone" if tool == "find_transitions" else "zone"] = zone
        args.update(tw)
        if category:
            args["category"] = category
            args.pop("object_class", None)
            args.update(cls_arg)
        if role:
            args["role"] = role
        return {"tool": tool, "args": {k: v for k, v in args.items() if k in allowed}}


# ------------------------------------------------------------- deterministic text
def _ent(e: dict[str, Any]) -> str:
    reg = f", {e['registration']}" if e.get("registration") else ""
    return f"{e['description']} ({e['entity_id']}{reg}, {e['access_role']})"


def _alert_line(a: dict[str, Any], action: bool = True) -> str:
    frames = ", ".join(map(str, a["evidence_frames"]))
    extra = ""
    if a.get("escalated_at"):
        extra += f" Escalated from {a['initial_severity']} at {a['escalated_at']}."
    if a.get("total_duration_minutes"):
        extra += f" Total duration {a['total_duration_minutes']} min, cleared at {a['cleared_at']}."
    line = (f"- {a['alert_id']} [{a['severity']}] {a['event_type']} at {a['time']}, {a['zone']}, "
            f"{a['entity_id']}: {a['explanation']}{extra} Evidence frames: {frames}.")
    return line + (f" Recommended action: {a['recommended_action']}" if action else "")


def _scope(args: dict[str, Any]) -> str:
    if args.get("start") or args.get("end"):
        return f" between {args.get('start', '00:00')} and {args.get('end', '24:00')}"
    return ""


def _noun(args: dict[str, Any], n: int, default: str = "vehicle") -> str:
    word = args.get("object_class") or args.get("category") or default
    if word == "person":
        return "person" if n == 1 else "people"
    if n == 1:
        return word
    return "buses" if word == "bus" else ("entities" if word == "entity" else word + "s")


def render(result: dict[str, Any]) -> str:
    tool, args, n = result["tool"], result["args"], result.get("count", 0)
    scope = _scope(args)
    if tool == "daily_summary":
        sev = ", ".join(f"{v} {k}" for k, v in result["alerts_by_severity"].items()) or "none"
        return (f"{result['summary']}\nAlerts by severity: {sev}. Vehicle entries: {result['vehicle_entries']}. "
                f"Coverage: {result['sampled_frame_count']} sampled frames across {result['scenario_count']} patrol windows.")
    if tool == "entity_history" and result.get("ambiguous"):
        return "Several simulated entities match. Which one do you mean?\n" + "\n".join(
            f"- {_ent(c)}" for c in result["candidates"])
    if n == 0:
        return f"No matching simulated records were found{scope}."
    if tool in ("list_entries", "list_exits"):
        verb = "entered" if tool == "list_entries" else "exited"
        extra = " more than once" if int(args.get("min_entries", 1)) > 1 else ""
        total = result["total_events"]
        unit = ("entry" if total == 1 else "entries") if verb == "entered" else ("exit" if total == 1 else "exits")
        lines = [f"{n} {_noun(args, n)} {verb} the property{extra}{scope or ' today'} ({total} {unit} in total):"]
        for e in result["entities"]:
            times = "twice" if e["count"] == 2 else ("once" if e["count"] == 1 else f"{e['count']} times")
            label = "frame" if len(e["frames"]) == 1 else "frames"
            lines.append(f"- {_ent(e)} {verb} {times} at {' and '.join(e['times'])} "
                         f"({label} {', '.join(map(str, e['frames']))}).")
        return "\n".join(lines)
    if tool == "list_alerts":
        label = []
        if args.get("min_severity") == "HIGH" or str(args.get("severity", "")).upper() == "HIGH":
            label.append("high-severity (HIGH and CRITICAL)")
        elif args.get("min_severity"):
            label.append(f"{args['min_severity']} or higher")
        elif args.get("severity"):
            label.append(str(args["severity"]).upper())
        if args.get("rule"):
            label.append(args["rule"])
        if args.get("rule_group"):
            label.append(args["rule_group"].replace("_", " "))
        where = f" in {result['zone_label']}" if result.get("zone_label") else ""
        head = f"{n} {' '.join(label) + ' ' if label else ''}alert{'s' if n != 1 else ''}{where}{scope}"
        for z, lim in (result.get("parking_limit_minutes") or {}).items():
            if lim:
                head += f" (parking limit {lim} min)"
        return head + ":\n" + "\n".join(_alert_line(a) for a in result["alerts"])
    if tool == "explain_alert":
        a = result["alerts"][0]
        esc = f" Escalated from {a['initial_severity']} at {a['escalated_at']}." if a["escalated_at"] else ""
        cleared = f" Cleared at {a['cleared_at']}." if a["cleared_at"] else ""
        ev = "\n".join(f"- Frame {f['frame_number']} ({f['time']}): {f['description']}" for f in result["evidence"])
        return (f"{a['alert_id']} [{a['severity']}] {a['event_type']} at {a['time']} in {a['zone']} involving "
                f"{a['entity_id']}.{esc}{cleared}\nWhy: {a['explanation']}\nRule: {result['rule_description']}\n"
                f"Recommended action: {a['recommended_action']}\nEvidence:\n{ev}")
    if tool == "find_entities":
        where = f" at {result['zone_label']}" if result.get("zone_label") else ""
        lines = [f"{n} {_noun(args, n, 'entity')} observed{where}{scope}:"]
        for e in result["entities"]:
            s = "; ".join(f"{x['from']}-{x['to']} (frame {x['frame_number']})" for x in e["sightings"])
            lines.append(f"- {_ent(e)}: {s}")
        return "\n".join(lines)
    if tool == "find_transitions":
        src = f" from {result['from_label']}" if result["from_label"] else ""
        dst = f" to {result['to_label']}" if result["to_label"] else ""
        lines = [f"{n} movement{'s' if n != 1 else ''} by {_noun(args, 2)}{src}{dst}{scope}:"]
        lines += [f"- {x['time']}: {_ent(x)} moved from {x['from_zone']} to {x['zone']} "
                  f"({x['event_id']}, frame {x['frame_number']})." for x in result["transitions"]]
        return "\n".join(lines)
    if tool == "entity_history":
        e = result["entity"]
        c = e["entry_count"]
        times = {0: "did not enter through an access point", 1: "entered once", 2: "entered twice"}.get(
            c, f"entered {c} times")
        holder = f" Registry: {e['registry_holder']}." if e.get("registry_holder") else ""
        lines = [f"{_ent(e)} {times} today.{holder}"]
        for i, v in enumerate(result["visits"], 1):
            a = f"entered {v['entered']}" if v["entered"] else f"first seen {v['first_seen']}"
            b = f"exited {v['exited']}" if v["exited"] else f"last seen {v['last_seen']}"
            lines.append(f"- Visit {i} ({v['simulated_track_id']}): {a}, {b}. Route: {' > '.join(v['route'])}.")
        lines += [_alert_line(a) for a in result["alerts"]] or ["No alerts involve this entity."]
        return "\n".join(lines)
    if tool == "timeline":
        w = result["window"]
        where = f" at {result['zone_label']}" if result.get("zone_label") else ""
        lines = [f"Between {w['from']} and {w['to']}{where}: {result['event_count']} events and "
                 f"{result['alert_count']} alerts."]
        lines += [f"- {e['time']} {e['text']} ({e['entity_id']}, frame {e['frame_number']})" for e in result["events"][:40]]
        if result["event_count"] > 40:
            lines.append(f"(Showing the first 40 of {result['event_count']} events.)")
        lines += [_alert_line(a) for a in result["alerts"]]
        return "\n".join(lines)
    if tool == "get_frame":
        t = result["telemetry"]
        lines = [f"Frame {result['frame_number']} at {result['time']} ({result['zone']}): {result['description']}",
                 f"Drone {t['drone_id']} {t['flight_status']}, battery {t['battery_percent']}%, "
                 f"altitude {t['altitude_m']} m, link {t['link_quality']}%."]
        lines += [f"- {o['entity_id']} ({o['simulated_track_id']}) {o['activity']} at {o['zone']}"
                  for o in result["observations"]]
        return "\n".join(lines + [_alert_line(a) for a in result["alerts"]])
    if tool == "get_telemetry":
        lines = [f"{result['drone_id']}{scope}: battery ranged {result['min_battery_percent']}%-"
                 f"{result['max_battery_percent']}%, lowest link quality {result['min_link_quality']}%, "
                 f"fewest GPS satellites {result['min_gps_satellites']}, top speed {result['max_speed_mps']} m/s."]
        return "\n".join(lines + ([_alert_line(a) for a in result["alerts"]] or ["No telemetry alerts."]))
    if tool == "zone_activity":
        lines = []
        for z in result["zones"]:
            line = (f"- {z['zone']}: {z['vehicles']} vehicles, {z['people']} people, {z['visits']} visits, "
                    f"{z['alert_count']} alerts.")
            if len(result["zones"]) <= 2:
                line += f" Purpose: {z['purpose']} Allowed: {', '.join(z['allowed_classes'])}."
            lines.append(line)
        return "\n".join(lines)
    return "No matching simulated records were found."


# -------------------------------------------------------------------- grounding
ID_RE = re.compile(r"SIM-[A-Z]+-[A-Z0-9]+(?:-[A-Z0-9]+)*")
TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::\d{2})?\s*([AaPp]\.?[Mm]\b\.?)?")
NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
REAL_CLAIMS = re.compile(r"\b(real|actual|genuine|live) (video|footage|recording|camera)|captured on camera|"
                         r"\byolo\b|visdrone|cctv", re.I)
ZONE_TERMS = {
    "main_gate": r"main gate", "visitor_parking": r"visitor'?s?'? parking",
    "resident_parking": r"resident'?s?'? parking", "entrance_a": r"entrance a\b|tower a\b",
    "entrance_b": r"entrance b\b|tower b\b", "boundary": r"boundary|perimeter",
    "common_area": r"playground|common area",
}


def _times(text: str) -> set[str]:
    out = set()
    for h, m, mer in TIME_RE.findall(text):
        hour = int(h)
        if mer:
            hour = hour % 12 + (12 if mer.lower().startswith("p") else 0)
        out.add(f"{hour:02d}:{m}")
    return out


def _numbers(text: str) -> set[float]:
    text = TIME_RE.sub(" ", ID_RE.sub(" ", text))
    return {float(n) for n in NUM_RE.findall(text)}


def grounding_problems(answer: str, evidence: Any, fallback: str, question: str = "") -> list[str]:
    blob = json.dumps(evidence, default=str) + "\n" + fallback
    known = blob + "\n" + question
    problems = [f"unsupported_id:{i}" for i in sorted(set(ID_RE.findall(answer)) - set(ID_RE.findall(blob)))]
    problems += [f"unsupported_time:{t}" for t in sorted(_times(answer) - _times(known))]
    body = re.sub(r"(?m)^\s*\d+[.)]\s", "", answer)
    allowed = _numbers(known) | {float(i) for i in range(0, 4)}
    allowed |= {float(t[:2]) for t in _times(known)} | {float(int(t[:2]) % 12 or 12) for t in _times(known)}
    problems += [f"unsupported_number:{n:g}" for n in sorted(_numbers(body) - allowed)]
    low, known_low = answer.lower(), known.lower()
    for zone, pat in ZONE_TERMS.items():
        if re.search(pat, low) and not re.search(pat, known_low) and zone not in known_low:
            problems.append(f"unsupported_zone:{zone}")
    for term in OUT_OF_SCOPE:
        if re.search(rf"\b{term}", low) and not re.search(rf"\b{term}", known_low):
            problems.append(f"unsupported_claim:{term}")
    if REAL_CLAIMS.search(answer.replace("Not derived from real footage", "")):
        problems.append("real_footage_claim")
    if re.search(r"\balert(?: id)?:?\s*\(?SIM-(?:EVT|TRK|VEH|PER)", answer, re.I):
        problems.append("mislabelled_id")
    if "recommended action" in low and "recommended action" not in fallback.lower():
        problems.append("unsupported_recommendation")
    return problems


# -------------------------------------------------------------------------- LLM
class GeminiClient(OptionalLLMClient):
    """Reuses the project's Gemini credentials, model and response parsing."""

    last_error: str | None = None

    def complete(self, system: str, user: str) -> str | None:
        self.last_error = None
        if not self.available:
            return None
        payload = {"model": self.model, "temperature": 0, "reasoning_effort": "minimal",
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if self.limiter is not None:
            text, self.last_error = self.limiter.run(self.base_url, payload, self._send)
            return text
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=LLM_TIMEOUT_SECONDS,
            )
            if response.status_code == 429:
                self.last_error = "llm_rate_limited"
                return None
            response.raise_for_status()
            return self._extract_content(response.json())
        except Exception as exc:  # any provider failure falls back
            self.last_error = "llm_failed"
            LOGGER.info("Gemini unavailable (%s); using deterministic fallback", type(exc).__name__)
            return None


class ApartmentAnalyst:
    def __init__(self, db_path: Path = DB_PATH, llm: Any = None, force_fallback: bool = False,
                 tools: ApartmentTools | None = None) -> None:
        self.tools = tools or ApartmentTools(db_path)
        self.router = Router(self.tools)
        self.llm = llm if llm is not None else GeminiClient()
        self.force_fallback = force_fallback
        self.memory = Memory()

    def reset(self) -> None:
        self.memory = Memory()

    def _llm(self, system: str, payload: dict[str, Any]) -> str | None:
        try:
            return self.llm.complete(system, json.dumps(payload, default=str))
        except Exception:
            return None

    def _plan_prompt(self) -> str:
        m = self.tools.model
        return (
            "You plan read-only queries for a simulated apartment security analyst. Reply with JSON only: "
            '{"calls":[{"tool":"<name>","args":{...}}]}. Use one call unless more are truly needed (max 3). '
            'Return {"calls":[]} if the question is outside apartment security monitoring.\n'
            "Tools:\n" + "\n".join(f"- {k}: {v}" for k, v in TOOL_SPECS.items()) +
            f"\nZones: {', '.join(m.zones)}, or the group 'Building Entrances'."
            f"\nRules: {', '.join(m.rules)}."
            f"\nRule groups: {', '.join(sorted({r['group'] for r in m.rules.values()}))}."
            "\nValues: category person|vehicle; object_class person|car|motorcycle|bicycle|bus|truck; "
            "role resident|visitor|service|unverified; start/end as 24-hour HH:MM. Omit unused args."
            "\nGuidance: 'today' means the whole day, so omit start and end. High-severity means "
            'min_severity "HIGH". Restricted-zone intrusions means rule_group "intrusion". Overstays mean rule '
            "PARKING_OVERSTAY. For people seen near a zone use find_entities. For movement from one zone to "
            "another use find_transitions. For what happened in a time range use timeline. For a specific "
            "described vehicle such as 'the blue pickup' always use entity_history, never list_entries. For follow-ups resolve references from the "
            "conversation context and reuse or refine the previous call. The suggested_plan comes from a "
            "keyword router; keep it when it fits the question."
        )

    def _llm_plan(self, question: str, suggestion: list | None) -> list[dict[str, Any]] | None:
        raw = self._llm(self._plan_prompt(), {"question": question, "context": self.memory.snapshot(),
                                              "suggested_plan": suggestion})
        if not raw:
            return None
        match = re.search(r"\{.*\}", raw, re.S)
        try:
            calls = json.loads(match.group(0))["calls"] if match else None
        except (ValueError, KeyError, TypeError):
            return None
        if not isinstance(calls, list) or len(calls) > 3:
            return None
        clean = []
        for c in calls:
            if not isinstance(c, dict) or c.get("tool") not in ALLOWED_TOOLS:
                return None
            args = c.get("args") or {}
            if not isinstance(args, dict):
                return None
            args = {k: v for k, v in args.items() if v not in (None, "", [])}
            eid = args.get("entity_id")
            if isinstance(eid, str) and not re.fullmatch(r"SIM-(VEH|PER|DRONE)-\d+", eid.upper()):
                # Planners sometimes put a description or registration in entity_id.
                args.pop("entity_id")
                ids = self.tools.match_entities(eid)
                if len(ids) == 1:
                    args["entity_id"] = ids[0]
                elif c["tool"] == "entity_history":
                    args.setdefault("query", eid)
                else:
                    return None
            if c["tool"] == "entity_history" and "entity_id" in args:
                args.pop("query", None)
            if c["tool"] == "list_alerts" and _severity_args(question.lower()).get("min_severity") == "HIGH":
                args.pop("severity", None)
                args["min_severity"] = "HIGH"
            clean.append({"tool": c["tool"], "args": args})
        return clean

    def _execute(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.tools.call(c["tool"], c["args"]) for c in calls]

    def ask(self, question: str) -> dict[str, Any]:
        started = time.perf_counter()
        question = (question or "").strip()[:500]
        use_llm = not self.force_fallback and bool(getattr(self.llm, "available", False))
        fallback_reason = None if use_llm else ("forced" if self.force_fallback else "llm_unavailable")
        suggestion = self.router.plan(question, self.memory) if question else None

        calls, results, planner = suggestion, None, "router"
        if use_llm and question and suggestion != []:
            planned = self._llm_plan(question, suggestion)
            if planned is None:
                fallback_reason = getattr(self.llm, "last_error", None) or "llm_plan_failed"
                use_llm = False
            elif planned and suggestion and suggestion[0]["tool"] == "entity_history" \
                    and "entity_id" in suggestion[0]["args"] and (
                        planned[0]["tool"] in ("list_entries", "list_exits", "find_entities")
                        or (planned[0]["tool"] == "entity_history"
                            and str(planned[0]["args"].get("entity_id", "")).upper() != suggestion[0]["args"]["entity_id"])):
                fallback_reason = "llm_plan_overridden"  # a named entity needs its own history
            elif planned or not suggestion:
                try:
                    results, calls, planner = self._execute(planned), planned, "gemini"
                except (ValidationError, TypeError, ValueError, AttributeError):
                    fallback_reason = "llm_plan_invalid"
                if results and suggestion and planned != suggestion and not any(r.get("count", 1) for r in results):
                    try:
                        alternative = self._execute(suggestion)
                    except (ValidationError, TypeError, ValueError):
                        alternative = []
                    if any(r.get("count", 1) for r in alternative):
                        results, calls, planner = alternative, suggestion, "router"
                        fallback_reason = "llm_plan_overridden"
        if results is None:
            try:
                results = self._execute(calls or [])
            except (ValidationError, TypeError, ValueError):
                calls, results = [], []

        if not results:
            fallback = ("I can only answer questions about the simulated apartment records, such as vehicle "
                        "entries, alerts, zones, timelines and drone telemetry. No matching simulated records "
                        "cover that question.")
        else:
            fallback = "\n\n".join(render(r) for r in results)
        answer, used_fallback, problems = fallback, True, []
        has_data = any(r.get("count", 1) for r in results)
        if use_llm and has_data:
            evidence = [{k: v for k, v in r.items() if k not in ("simulation_disclaimer", "source_type")}
                        for r in results]
            phrased = self._llm(
                "You are a security analyst answering from simulated apartment records. Open with one plain "
                "sentence that directly answers the question, then give the supporting details in your own "
                "words. Use only the grounded answer and evidence. Keep every listed entity "
                "and alert ID, keep 24-hour HH:MM times exactly, and keep frame references. Include the "
                "recommended action when alerts are discussed, copying it from the grounded answer; otherwise "
                "give no recommendation. SIM-EVT IDs are events, SIM-TRK IDs are tracks, SIM-ALR IDs are alerts. "
                "Use '-' bullets for lists, never numbered lists. "
                "Do not compute new numbers, durations or totals. Do not add a disclaimer. Never describe the "
                "data as real footage.",
                {"question": question, "recent_turns": self.memory.history[-1:],
                 "grounded_answer": fallback, "evidence": evidence})
            if not phrased:
                fallback_reason = getattr(self.llm, "last_error", None) or fallback_reason or "llm_failed"
            else:
                problems = grounding_problems(phrased, evidence, fallback, question)
                problems += self._missing_ids(phrased, fallback, results)
                if (not problems and len(results) == 1 and results[0]["tool"] == "explain_alert"
                        and results[0]["alerts"][0]["alert_id"] not in phrased):
                    phrased = f"{phrased.strip()}\nReference: {results[0]['alerts'][0]['alert_id']}"
                if problems:
                    fallback_reason = "grounding_failed"
                else:
                    answer, used_fallback = phrased.strip(), False
        elif use_llm and not fallback_reason:
            fallback_reason = "no_data"

        refs = self._refs(results)
        if has_data:
            self.memory.calls = [{"tool": r["tool"], "args": r["args"]} for r in results]
            self.memory.entity_ids = refs["entity_ids"]
            self.memory.alert_ids = refs["alert_ids"]
            self.memory.history = (self.memory.history + [{"question": question, "answer": fallback[:800]}])[-5:]
        sep = "\n" if answer.lstrip().startswith(("-", "*")) else " "
        return {"question": question, "answer": f"{ANSWER_LABEL}{sep}{answer}", "calls": calls or [],
                "results": results, "refs": refs, "planner": planner, "used_fallback": used_fallback,
                "fallback_reason": fallback_reason, "grounding_problems": problems,
                "latency_ms": round((time.perf_counter() - started) * 1000)}

    @staticmethod
    def _missing_ids(answer: str, fallback: str, results: list[dict[str, Any]]) -> list[str]:
        """List answers must not silently drop the records they report."""
        if len(results) != 1 or results[0]["tool"] not in ("list_alerts", "list_entries", "list_exits",
                                                           "find_entities", "find_transitions"):
            return []
        pattern = r"SIM-ALR-\d+" if "alert" in results[0]["tool"] else r"SIM-(?:VEH|PER)-\d+"
        expected = set(re.findall(pattern, fallback))
        missing = expected - set(re.findall(pattern, answer))
        return [f"missing_id:{i}" for i in sorted(missing)]

    def _refs(self, results: list[dict[str, Any]]) -> dict[str, list]:
        entities, alerts, events, frames = [], [], [], []

        def walk(node: Any) -> None:
            if isinstance(node, dict):
                if node.get("entity_id") in self.tools.entities:
                    entities.append(node["entity_id"])
                if node.get("alert_id"):
                    alerts.append(node["alert_id"])
                if node.get("event_id"):
                    events.append(node["event_id"])
                events.extend(node.get("event_ids", []))
                if isinstance(node.get("frame_number"), int):
                    frames.append(node["frame_number"])
                frames.extend(node.get("frames", []))
                frames.extend(node.get("evidence_frames", []))
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)

        walk(results)
        return {"entity_ids": list(dict.fromkeys(entities)), "alert_ids": list(dict.fromkeys(alerts)),
                "event_ids": list(dict.fromkeys(events)), "frame_numbers": sorted(set(frames))}
