"""Grounding checks for the short model-written explanation.

Each clause is checked against one retrieved record at a time, so an ID, frame or
number is accepted only in the role and combination in which it was retrieved.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from backend.kios_sim.schema import EVENT_TYPES, SEVERITIES

MAX_CHARS = 450

ID_RE = re.compile(r"\b(?:SIM|EVD|GT|P|TRK|EVT|ALR|ID)(?:-[A-Za-z0-9]+)+\b|\b[A-Z]{2,}[-_]?\d{2,}[A-Z0-9-]*\b", re.I)
EVENT_ID_RE = re.compile(r"^SIM-KEVT-\d+$")
EVD_ID_RE = re.compile(r"^EVD-\d+-\d+$")
TRACK_RE = re.compile(r"^P-(\d+)$")
BARE_TRACK_RE = re.compile(r"\b(?:track|tracker)(?:\s+(?:id|number|no\.?))?\s*#?\s*(\d+)\b|\b(?:id|person|car|vehicle|pedestrian)\s*#?\s*(\d+)\b(?!\s*(?:frames?|px|pixels?))", re.I)
TOKEN_RE = re.compile(r"\b[A-Z]{2,}(?:_[A-Z]+)+\b")

TYPE_WORDS = {
    "PERSON_ZONE_INTRUSION": r"intru\w*|cross(?:ed|es|ing|ings)?\b|enter\w*|entry|entries",
    "VEHICLE_ZONE_INTRUSION": r"intru\w*|cross(?:ed|es|ing|ings)?\b|enter\w*|entry|entries",
    "ZONE_OCCUPANCY_OBSERVED": r"(?:first )?(?:appear\w*|observed|seen|spotted) inside|occupancy observed|without an? (?:observed )?crossing|no observed crossing",
    "SIMULATED_UNVERIFIED_VEHICLE": r"unverified",
    "POTENTIAL_PERSON_LOITERING": r"loiter\w*|stationary|linger\w*",
    "TRACKING_CONTINUITY_LOST": r"continuity|diagnostic|tracker (?:lost|stopped)|lost track|track(?:ing)? loss|lost (?:by the )?tracker|stopped reporting|no observation",
    "RESTRICTED_AREA_OCCUPANCY": r"occupan\w*|together|simultaneous\w*|multiple (?:predicted )?(?:person )?tracks",
}
ZONE_WORDS = {
    "SIM-ZONE-GATE": r"\bgate\b|entry[/ -]exit",
    "SIM-ZONE-PED": r"pedestrian (?:region|zone|area)",
    "SIM-ZONE-PARK": r"(?:residential|fictional|simulated) parking|parking (?:zone|region)",
    "SIM-ZONE-RESTR-P": r"restricted (?:people|person|pedestrian)|(?:people|person) restricted|restricted zone \(people\)",
    "SIM-ZONE-RESTR-V": r"restricted vehicle|vehicle restricted|restricted zone \(vehicles\)",
}
RESTRICTED = {"SIM-ZONE-RESTR-P", "SIM-ZONE-RESTR-V"}

TIME_RE = re.compile(
    r"\b\d{1,2}:\d{2}\b|\b\d+(?:\.\d+)?\s*(?:a\.?m\.?|p\.?m\.?|s|secs?|mins?|hrs?|h|ms)\b|"
    r"\b(?:milli)?seconds?\b|\b(?:minutes?|mins?|hours?|hrs?|days?|today|tonight|yesterday|tomorrow|morning|"
    r"afternoon|evening|night|noon|midnight|o'clock|timestamp\w*|duration|briefly|momentarily|instantly|"
    r"long (?:time|period)|extended (?:time|period)|prolonged|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday|january|february|march|april|june|july|august|september|october|november|december|"
    r"20\d\d-\d\d)\b", re.I)
OWNER_RE = re.compile(
    r"\b(?:own(?:s|ed|er|ers|ership|ing)?|belong\w*|registered to|resident'?s|visitor'?s|tenant'?s|"
    r"(?:his|her|their|someone'?s) (?:car|vehicle)|property of|licen[cs]e plate|number plate|plate number|"
    r"registration (?:number|plate))\b", re.I)
IDENTITY_RE = re.compile(
    r"\b(?:named|called|identified as|recogni[sz]ed as|known as|identity|mr|mrs|ms|dr|same (?:person|individual|vehicle|car)|"
    r"man|woman|men|women|boy|girl|child|children|male|female|driver|guard|officer|suspect|thief|intruder|"
    r"trespasser|criminal|employee|worker|resident|visitor|tenant|guest|staff|stranger|gt-?\d+|ground[- ]truth|"
    r"red|blue|white|black|silver|gr[ae]y|sedan|suv|truck|van|toyota|honda|bmw|tesla|wearing)\b", re.I)
LOSS_RE = re.compile(
    r"\b(?:disappear\w*|vanish\w*|fled|flee\w*|escap\w*|hid|hid(?:e|ing|den)|conceal\w*|evad\w*|evasion|"
    r"left the (?:scene|area|zone|frame|site)|exited|departed|gone|missing (?:person|individual)|"
    r"went missing|is missing|absconded|breach\w*|tamper\w*)\b", re.I)
INVENTED_RE = re.compile(
    r"\b(?:suspicious\w*|malicious|intent\w*|threat\w*|criminal|crime|theft|steal\w*|stole\w*|robbery|burglar\w*|"
    r"fight\w*|accident|collision|crash\w*|fire|weapon|vandal\w*|trespass\w*|illegal\w*|resolved|cleared|"
    r"dispatch\w*|police|arrest\w*|apprehend\w*|notified|recommend\w*|should|must|circl\w*|running|ran|"
    r"speed\w*|overstay\w*|tailgat\w*|after[- ]hours|real (?:event|alert|incident|intrusion|security|breach)|"
    r"actual (?:event|alert|incident|intrusion|security|breach|apartment)|confirmed (?:intrusion|loitering|breach)|"
    r"definitely|certainly|proves?|proof)\b", re.I)
UNAUTH_RE = re.compile(
    r"\b(?:unauthori[sz]ed|not authori[sz]ed|unpermitted|not permitted|without (?:a |any )?(?:valid )?"
    r"(?:(?:simulated|fictional) )?(?:authori[sz]ation|permit|permission|access)|no (?:valid )?"
    r"(?:(?:simulated|fictional) )?(?:authori[sz]ation|permit|permission)|lacks? (?:a |any )?(?:valid )?"
    r"(?:(?:simulated|fictional) )?(?:authori[sz]ation|permit|permission)|denied|forbidden|unregistered|"
    r"expired|invalid (?:pass|permit))\b", re.I)
AUTH_RE = re.compile(r"\b(?:authori[sz]ed|permitted|approved|verified|has (?:a )?(?:valid )?(?:(?:simulated|fictional) )?(?:permit|authori[sz]ation))\b", re.I)
SIM_RE = re.compile(r"\b(?:simulat\w*|fictional|demo)\b", re.I)

WORD_NUMS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
VAGUE_NUM_RE = re.compile(r"\b(?:thirty|forty|fifty|sixty|seventy|eighty|ninety|hundreds?|thousands?|dozens?|"
                          r"twice|thrice|once|half|double|triple|couple|majority|most)\b", re.I)
ORDINAL_RE = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.I)

# Capitalised words allowed mid-sentence.
ALLOWED_CAPS = {"KIOS", "ID", "IDs", "ByteTrack", "YOLO", "HOVER", "GPS", "DroneGuard", *SEVERITIES}


@dataclass
class Fact:
    kind: str
    ids: set = field(default_factory=set)
    tracks: set = field(default_factory=set)
    zones: set = field(default_factory=set)
    types: set = field(default_factory=set)
    classes: set = field(default_factory=set)
    severities: set = field(default_factory=set)
    frames: dict = field(default_factory=lambda: defaultdict(set))
    nums: dict = field(default_factory=lambda: defaultdict(set))
    auth: set = field(default_factory=set)
    evidence: dict = field(default_factory=dict)  # evidence id -> (frame, track, conf)

    def all_frames(self):
        return set().union(*self.frames.values()) if self.frames else set()


def _num_kind(key):
    if "confidence" in key:
        return "confidence"
    if key.endswith("_px"):
        return "pixels"
    if "tracks" in key:
        return "tracks"
    if "frame" in key or "observations" in key:
        return "frames"
    return "other"


def _auth(f, a):
    if not a:
        return
    f.auth.add(a["status"])
    f.ids |= {a[k] for k in ("authorization_ref", "sim_vehicle_id") if a.get(k)}
    if a.get("checked_frame"):
        f.frames["other"].add(a["checked_frame"])


def _event_fact(e):
    f = Fact("event", ids={e["event_id"], e["rule_id"], *e["evidence_ids"]},
             tracks={e["pred_track_id"], *e["related_track_ids"]}, zones={e["zone_id"]}, types={e["event_type"]},
             classes={e["class_name"]}, severities={e["severity"]})
    f.frames["trigger"].add(e["trigger_frame"])
    f.frames["start"].add(e["start_frame"])
    f.frames["end"].add(e["end_frame"])
    f.frames["other"].add(e["evidence_frame"])
    for group in (e["thresholds"], e["measured"]):
        for k, v in group.items():
            if v is None:
                continue
            if k.endswith("_frame"):
                f.frames["other"].add(v)
            else:
                f.nums[_num_kind(k)].add(float(v))
    f.nums["tracks"].add(float(len(f.tracks)))
    f.nums["events"].add(1.0)
    for v in e.get("evidence", []):
        f.frames["other"].add(v["frame_number"])
        f.nums["confidence"].add(float(v["confidence"]))
        f.evidence[v["evidence_id"]] = (v["frame_number"], v["pred_track_id"], float(v["confidence"]))
    _auth(f, e.get("authorization"))
    return f


def _agg(events, total=None):
    f = Fact("aggregate")
    for e in events:
        g = _event_fact(e)
        for a in ("ids", "tracks", "zones", "types", "classes", "severities", "auth"):
            getattr(f, a).update(getattr(g, a))
    f.nums["events"].add(float(len(events) if total is None else total))
    f.nums["tracks"].add(float(len(f.tracks)))
    return f


def build_facts(results) -> list[Fact]:
    facts = []
    for r in results:
        tool, evs = r["tool"], r.get("events", [])
        facts += [_event_fact(e) for e in evs]
        if tool == "list_events":
            agg = _agg(evs)
            agg.frames["other"] |= {r["args"][k] for k in ("start_frame", "end_frame") if k in r["args"]}
            facts.append(agg)
            for t in r["by_type"]:
                facts.append(_agg([e for e in evs if e["event_type"] == t]))
            for z in sorted({e["zone_id"] for e in evs}):
                facts.append(_agg([e for e in evs if e["zone_id"] == z]))
        elif tool == "get_track_history":
            t = r["track"]
            f = Fact("track", tracks={t["pred_track_id"]}, classes={t["class_name"]})
            f.frames["start"].add(t["first_frame"]); f.frames["end"].add(t["last_frame"])
            f.nums["frames"].add(float(t["observations"]))
            f.nums["gaps"].add(float(t["gap_count"]))
            f.nums["confidence"].add(float(t["mean_confidence"]))
            f.nums["pixels"].add(float(t["displacement_px"]))
            f.nums["events"].add(float(len(evs)))
            f.nums["tracks"].add(1.0)
            for p in r["sampled_path"]:
                f.frames["other"].add(p["frame_number"]); f.nums["confidence"].add(float(p["confidence"]))
            for s in r["zone_stays"]:
                f.zones.add(s["zone_id"])
                g = Fact("stay", tracks={t["pred_track_id"]}, zones={s["zone_id"]}, classes={t["class_name"]})
                g.frames["start"].add(s["start_frame"]); g.frames["end"].add(s["end_frame"])
                g.nums["frames"].add(float(s["observed_frames"]))
                if s["entry_mode"] == "OBSERVED_CROSSING":
                    g.types.add("CROSSING")
                facts.append(g)
            _auth(f, r.get("assignment"))
            for c in r.get("authorization_checks", []):
                _auth(f, c)
                g = Fact("check", tracks={t["pred_track_id"]}, zones={c["zone_id"]}, classes={"car"})
                _auth(g, c); facts.append(g)
            facts.append(f)
        elif tool == "list_zones":
            agg = Fact("aggregate", zones={z["zone_id"] for z in r["zones"]})
            agg.nums["zones"].add(float(len(r["zones"])))
            agg.nums["events"].add(float(sum(z["event_count"] for z in r["zones"])))
            for z in r["zones"]:
                f = Fact("zone", zones={z["zone_id"]}, types={x["event_type"] for x in z["rules"]},
                         ids={x["rule_id"] for x in z["rules"]})
                f.nums["events"].add(float(z["event_count"])); f.nums["zones"].add(1.0)
                for x in z["rules"]:
                    for k, v in x["thresholds"].items():
                        f.nums[_num_kind(k)].add(float(v))
                agg.types |= f.types
                facts.append(f)
            facts.append(agg)
        elif tool == "get_frame":
            f = _agg(evs)
            f.kind = "frame"
            f.frames["other"].add(r["frame_number"])
            f.zones |= set(r["tracks_by_zone"]); f.classes |= set(r["tracks_by_class"])
            f.nums["tracks"] = {float(r["total_tracks"])}
            f.nums["class:person"] = {float(r["tracks_by_class"]["person"])}
            f.nums["class:car"] = {float(r["tracks_by_class"]["car"])}
            facts.append(f)
            for z, n in r["tracks_by_zone"].items():
                g = Fact("frame", zones={z}, classes=set(f.classes))
                g.frames["other"].add(r["frame_number"]); g.nums["tracks"].add(float(n))
                facts.append(g)
            for g in facts:
                if g.kind == "event" and g.ids & {e["event_id"] for e in evs}:
                    g.frames["other"].add(r["frame_number"])
            if "pred_track_id" in r["args"]:
                g = Fact("frame", tracks={r["args"]["pred_track_id"]})
                g.frames["other"].add(r["frame_number"])
                for o in r["observations"]:
                    g.classes.add(o["class_name"]); g.nums["confidence"].add(float(o["confidence"]))
                    if o["zone_id"]:
                        g.zones.add(o["zone_id"])
                facts.append(g)
        elif tool == "summarize_activity":
            f = Fact("aggregate", ids=set(r["event_ids"]), zones=set(r["by_zone"]),
                     types={k for k, v in r["by_type"].items() if v}, classes=set(r["predicted_tracks_by_class"]),
                     severities={k for k, v in r["by_severity"].items() if v})
            f.frames["start"].add(r["start_frame"]); f.frames["end"].add(r["end_frame"])
            f.nums["events"].add(float(r["total_events"]))
            f.nums["frames"].add(float(r["end_frame"] - r["start_frame"] + 1))
            f.nums["tracks"].add(float(r["distinct_tracks_in_events"]))
            for c, n in r["predicted_tracks_by_class"].items():
                f.nums[f"class:{c}"].add(float(n))
            facts.append(f)
            for attr, key in (("types", "by_type"), ("severities", "by_severity"), ("zones", "by_zone")):
                for k, n in r[key].items():
                    if n:
                        g = Fact("aggregate", **{attr: {k}})
                        g.nums["events"].add(float(n))
                        if attr == "types":
                            g.classes = {"car"} if "VEHICLE" in k else {"person"} if k != "TRACKING_CONTINUITY_LOST" and k != "ZONE_OCCUPANCY_OBSERVED" else {"person", "car"}
                        facts.append(g)
            for k, n in r["by_category"].items():
                g = Fact("aggregate", types={t for t, (c, _) in EVENT_TYPES.items() if c == k and r["by_type"][t]})
                g.nums["events"].add(float(n)); facts.append(g)
            for c in r["authorization_checks"]:
                g = Fact("check", tracks={c["pred_track_id"]}, zones={c["zone_id"]}, classes={"car"})
                _auth(g, c); facts.append(g)
        elif tool == "get_sim_telemetry":
            t = r["telemetry"]
            f = Fact("telemetry", ids={t["drone_id"]})
            for k in ("frame_number", "start_frame", "end_frame"):
                if k in t:
                    f.frames["other"].add(t[k])
            vals = defaultdict(set)
            for k, v in t.get("ranges", {}).items():
                vals[k] |= {float(v["min"]), float(v["max"])}
            for k in ("altitude_m", "battery_percent", "link_quality_percent", "gps_satellites"):
                if k in t:
                    vals[k].add(float(t[k]))
            for k in ("battery_start", "battery_end"):
                if k in t:
                    vals["battery_percent"].add(float(t[k]))
            if "start_frame" in t:
                vals["frames"].add(float(t["end_frame"] - t["start_frame"] + 1))
            f.nums.update(vals)
            facts.append(f)
    return facts


NUM = r"\d+(?:\.\d+)?"
FRAME_RE = re.compile(rf"\bframes?\s*(?:number|no\.?|#)?\s*({NUM})(?:\s*(?:-|–|—|to|through|until|and)\s*(?:frame\s*)?({NUM})(?!\s*(?:observed\s+)?frames?))?", re.I)


def _frame_role(before):
    b = before.lower()[-40:]
    if re.search(r"trigger\w*|fired|raised|flagged|generated", b):
        return "trigger"
    if re.search(r"\b(?:cross\w*|enter\w*|began|start\w*|first (?:seen|appear\w*|observed))\b", b):
        return "start"
    if re.search(r"\b(?:ended|ends|ending|until)\b", b):
        return "end"
    return None


def _classify(before, after):
    b, a = before.lower()[-45:], after.lower()[:60]
    a = re.sub(rf"^%?\s*(?:-|–|to|and)\s*{NUM}", "", a)
    a2 = re.sub(r"^[\s-]*", "", a)
    near = " ".join(re.findall(r"[a-z_%/]+", a2)[:5])
    head = re.split(r"\b(?:in|at|on|for|with|and|of the|across|during|within|from|were|was|is|are|occurred)\b", near)[0] or near
    if re.match(r"(?:px|pixels?)\b", a2):
        return "pixels"
    if re.match(r"(?:m|meters?|metres?)\b", a2):
        return "altitude_m"
    if re.match(r"(?:gps )?satellites?", a2):
        return "gps_satellites"
    if re.match(r"(?:%|percent)", a2):
        ctx = b + " " + a
        hits = [(max(ctx.rfind(w, 0, len(b)), -1), k) for w, k in (("battery", "battery_percent"), ("link", "link_quality_percent"), ("confidence", "conf_pct"))]
        pos, k = max(hits)
        if pos < 0:
            k = next((k for w, k in (("battery", "battery_percent"), ("link", "link_quality_percent"), ("confidence", "conf_pct")) if w in a), None)
        return k
    if re.match(r"(?:(?:observed|consecutive|missing|outside|total|more|further|tracked|unobserved|confirmed|subsequent|following)\s+)*frames?\b", a2) or re.match(r"observations?\b", a2):
        return "frames"
    if re.match(r"(?:tracking |observation )?gaps?\b", a2):
        return "gaps"
    if re.search(r"\b(?:events?|alerts?|incidents?|instances?|occurrences?|cases?|intrusions?|diagnostics?|crossings?|detections? of)\b", head):
        return "events"
    if re.search(r"\b(?:zones?|regions?|areas?)\b", head) and not re.search(r"tracks?|people|persons?|cars?|vehicles?", head):
        return "zones"
    if re.search(r"\b(?:tracks?|ids?|objects?|people|persons?|pedestrians?|individuals?|cars?|vehicles?)\b", head):
        if re.search(r"\b(?:people|persons?|pedestrians?)\b", head):
            return "class:person"
        if re.search(r"\b(?:cars?|vehicles?)\b", head):
            return "class:car"
        return "tracks"
    if re.search(r"confidence(?:\s+(?:score|value|of|was|is|at|level))*\s*[:=(]?\s*$", b) or re.match(r"(?:mean |average )?confidence", a2):
        return "confidence"
    if re.search(r"radius(?:\s+(?:of|was|is))*\s*[:=]?\s*$", b):
        return "pixels"
    if re.search(r"(?:total|count)(?:\s+(?:of|was|is))*\s*[:=]?\s*$", b):
        return "events"
    return None


def _has_num(f, kind, v):
    if kind == "conf_pct":
        return any(abs(c * 100 - v) < 0.051 for c in f.nums.get("confidence", ()))
    if kind == "confidence":
        return any(abs(c - v) < 1e-9 or (v >= 0.1 and abs(round(c, 2) - v) < 1e-9) for c in f.nums.get(kind, ()))
    if kind.startswith("class:"):
        if kind in f.nums:
            return v in f.nums[kind]
        return kind[6:] in f.classes and v in f.nums.get("tracks", ())
    return v in f.nums.get(kind, ())


def _normalise(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"\bone (point|location|spot|place|area)\b", r"a \1", text, flags=re.I)
    text = re.sub(r"\b(no|any|each|every|this|that|the|which) one\b", r"\1", text, flags=re.I)
    return re.sub(r"\b(" + "|".join(WORD_NUMS) + r")\b", lambda m: str(WORD_NUMS[m.group(1).lower()]), text, flags=re.I)


def _mentions(clause):
    ids = {m.group(0).upper() for m in ID_RE.finditer(clause)}
    tracks = {int(TRACK_RE.match(i).group(1)) for i in ids if TRACK_RE.match(i)}
    tracks |= {int(a or b) for a, b in BARE_TRACK_RE.findall(clause)}
    zones = {i for i in ids if i.startswith("SIM-ZONE-")}
    other = {i for i in ids if not TRACK_RE.match(i) and i not in zones}
    return other, tracks, zones


def _strip(clause):
    s = ID_RE.sub(" ", clause)
    return BARE_TRACK_RE.sub(" ", s)


def _types(clause):
    exact = {t for t in TOKEN_RE.findall(clause) if t in EVENT_TYPES}
    low = TOKEN_RE.sub(" ", clause).lower().replace("entry/exit", " ").replace("entry-exit", " ")
    low = re.sub(r"without an? (?:observed )?(?:crossing|entry)|no (?:observed )?(?:crossing|entry)|not an? intrusion|did not (?:cross|enter)", " no observed crossing ", low)
    found = []
    for t, p in TYPE_WORDS.items():
        for m in re.finditer(rf"\b(?:{p})", low):
            found.append((m.start(), t))
    by_pos = defaultdict(set)
    for pos, t in found:
        by_pos[pos].add(t)
    groups = [frozenset(v) for v in by_pos.values()]
    if any("ZONE_OCCUPANCY_OBSERVED" in g for g in groups):
        groups = [g for g in groups if g != frozenset({"RESTRICTED_AREA_OCCUPANCY"})]
    return exact, groups


def _check(clause, f, ctx):
    """Return the problems when `clause` is read against the single record `f`."""
    ids, tracks, zones = _mentions(clause)
    p = [f"id_mismatch:{i}" for i in sorted(ids - f.ids)]
    p += [f"track_mismatch:P-{t}" for t in sorted(tracks - f.tracks)]
    body = _strip(clause)
    low = body.lower()
    zones = zones | {z for z, pat in ZONE_WORDS.items() if re.search(pat, low)}
    p += [f"zone_mismatch:{z}" for z in sorted(zones - f.zones)]
    if re.search(r"\brestricted\b", low) and not f.zones & RESTRICTED and not any("RESTRICTED" in t or "INTRUSION" in t or t == "ZONE_OCCUPANCY_OBSERVED" for t in f.types):
        p.append("zone_mismatch:restricted")

    exact, groups = _types(body)
    p += [f"type_mismatch:{t}" for t in sorted(exact - f.types)]
    for g in groups:
        if not (g & f.types) and not ("CROSSING" in f.types and "PERSON_ZONE_INTRUSION" in g):
            p.append(f"unsupported_event:{sorted(g)[0]}")

    plain = TOKEN_RE.sub(" ", low)
    if f.classes:
        if re.search(r"\b(?:person|people|persons|pedestrians?|individuals?)\b(?! (?:region|zone|area|restricted))", plain) and "person" not in f.classes and not zones & {"SIM-ZONE-RESTR-P"}:
            p.append("class_mismatch:person")
        if re.search(r"\b(?:cars?|vehicles?)\b(?! restricted)", plain) and "car" not in f.classes and "SIM-ZONE-RESTR-V" not in zones:
            p.append("class_mismatch:car")
    for s in SEVERITIES:
        if re.search(rf"\b{s}[- ]severity|severity(?: level)?(?: of| is|:)? {s}\b", plain, re.I) and s not in f.severities:
            p.append(f"severity_mismatch:{s}")

    evd = [f.evidence[i] for i in ids if i in f.evidence]
    if any(EVD_ID_RE.match(i) for i in ids) and len(evd) == 1 and tracks and evd[0][1] not in tracks:
        p.append("evidence_track_mismatch")

    def take_frame(m):
        vals = [float(v) for v in m.groups() if v]
        allowed = f.all_frames()
        if len(evd) == 1:
            allowed = {evd[0][0]}
        elif len(vals) == 1:
            role = _frame_role(body[:m.start()])
            if role and f.frames.get(role):
                allowed = f.frames[role]
        elif f.frames.get("start") and f.frames.get("end"):
            if vals[0] not in f.frames["start"] or vals[1] not in (f.frames["end"] | f.frames.get("trigger", set())):
                p.append(f"frame_range_mismatch:{vals[0]:g}-{vals[1]:g}")
        p.extend(f"frame_mismatch:{v:g}" for v in vals if v not in allowed)
        return " " * len(m.group(0))

    rest = FRAME_RE.sub(take_frame, body)
    for m in re.finditer(NUM, rest):
        v = float(m.group(0))
        kind = _classify(rest[:m.start()], rest[m.end():])
        if kind is None:
            p.append(f"unbound_number:{v:g}")
        elif len(evd) == 1 and kind == "confidence":
            if abs(evd[0][2] - v) > 1e-9 and abs(round(evd[0][2], 2) - v) > 1e-9:
                p.append(f"number_mismatch:{v:g}")
        elif kind == "confidence" and len(tracks) == 1 and len(f.tracks) > 1 and f.evidence:
            if not any(t in tracks and (abs(c - v) < 1e-9 or abs(round(c, 2) - v) < 1e-9) for _, t, c in f.evidence.values()):
                p.append(f"number_mismatch:{v:g}")
        elif not _has_num(f, kind, v):
            p.append(f"number_mismatch:{kind}={v:g}")

    if re.search(r"\bno (?:qualifying |matching |simulated )?(?:events?|alerts?)\b", plain) and f.nums.get("events") and 0.0 not in f.nums["events"]:
        p.append("false_absence")

    unauth = UNAUTH_RE.search(plain)
    if unauth:
        neg = f.auth - {"SIMULATED_AUTHORIZED", "SIMULATED_ASSIGNED"}
        if not neg:
            p.append("unsupported_authorization_claim")
        elif "expired" in unauth.group(0) and "SIMULATED_EXPIRED" not in neg:
            p.append("unsupported_authorization_claim")
        elif not SIM_RE.search(ctx):
            p.append("authorization_not_marked_simulated")
    elif AUTH_RE.search(plain) and not re.search(r"\b(?:lacks?|without|no|not|missing)\b[^.]{0,30}(?:authori|permit|verified)", plain):
        if not f.auth & {"SIMULATED_AUTHORIZED", "SIMULATED_ASSIGNED"}:
            p.append("unsupported_authorization_claim")
        elif not SIM_RE.search(ctx):
            p.append("authorization_not_marked_simulated")
    return p


def _candidates(clause, facts, prev):
    ids, tracks, zones = _mentions(clause)
    specific = [f for f in facts if f.kind != "aggregate"]
    aggs = [f for f in facts if f.kind == "aggregate"]
    if ids or tracks:
        hit = [f for f in specific if ids <= f.ids and tracks <= f.tracks]
        if not hit and not any(EVD_ID_RE.match(i) for i in ids):
            # Several records in one clause: every ID-track pairing must still exist.
            paired = not (ids and tracks) or (
                all(any(i in f.ids and f.tracks & tracks for f in specific) for i in ids)
                and all(any(t in f.tracks and f.ids & ids for f in specific) for t in tracks))
            if paired:
                hit = [f for f in aggs if ids <= f.ids and tracks <= f.tracks]
        return hit
    if prev and re.match(r"\s*(?:it|its|this|that|the (?:track|event|alert|same)|they|which)\b", clause, re.I):
        return prev
    if len(zones) == 1:
        return [f for f in facts if f.zones == zones] or facts
    events = [f for f in specific if f.kind == "event"]
    if len(events) > 1 and FRAME_RE.search(clause):
        # An unattributed frame number cannot be tied to one of several events.
        return [f for f in facts if f.kind != "event"]
    return facts


def _split(text):
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if s.strip()]


def _subclauses(s):
    """Separate statements about different events inside one sentence."""
    parts = re.split(r",\s*(?:and |while |whereas |including |such as |with )?|\s+(?:while|whereas|but|including|such as)\s+|"
                     r"\s+and\s+(?=(?:(?:in|at|for|event|alert|track)\s+)?(?:SIM-|P-\d|confidence)|an?\s)", s)
    return [x for x in parts if x and x.strip()]


def _eval(clause, facts, prev, ctx):
    cands = _candidates(clause, facts, prev)
    if not cands:
        return ["combination_mismatch"], []
    scored = [(_check(clause, f, ctx), f) for f in cands]
    ok = [f for p, f in scored if not p]
    if ok:
        return [], ok
    return min((p for p, _ in scored), key=len), cands


def grounding_problems(text: str, results: list[dict]) -> list[str]:
    if not text or not text.strip():
        return ["empty"]
    text = text.strip()
    problems = []
    if len(text) > MAX_CHARS:
        problems.append("too_long")
    facts = build_facts(results)
    known_ids = set().union(*(f.ids for f in facts)) if facts else set()
    known_tracks = set().union(*(f.tracks for f in facts)) if facts else set()
    known_zones = set().union(*(f.zones for f in facts)) if facts else set()
    statuses = set().union(*(f.auth for f in facts)) if facts else set()
    grants = {a.get("grant_type") for r in results for a in
              [r.get("assignment"), *r.get("authorization_checks", []), *(e.get("authorization") for e in r.get("events", []))] if a}

    ids, tracks, zones = _mentions(text)
    problems += [f"unknown_id:{i}" for i in sorted((ids - known_ids) | (zones - known_zones))]
    problems += [f"unknown_track:P-{t}" for t in sorted(tracks - known_tracks)]
    for tok in TOKEN_RE.findall(text):
        if tok not in EVENT_TYPES and tok not in statuses and tok not in grants and tok not in ("OBSERVED_CROSSING", "NO_OBSERVED_CROSSING"):
            problems.append(f"unknown_label:{tok}")

    plain = TOKEN_RE.sub(" ", ID_RE.sub(" ", text))
    if TIME_RE.search(plain):
        problems.append("unsupported_time")
    if OWNER_RE.search(plain):
        problems.append("ownership_claim")
    ident = plain
    for g in grants - {None}:
        ident = re.sub(rf"\b(?:simulated|fictional) {g.split('_')[1]}\b", " ", ident, flags=re.I)
    if IDENTITY_RE.search(ident):
        problems.append("identity_claim")
    if LOSS_RE.search(plain):
        problems.append("physical_disappearance_claim")
    softened = re.sub(r"(?:not|no|without|does not|doesn't|is not|isn't)\s+(?:be\s+)?(?:a\s+|any\s+)?(?:proof|evidence|indicat\w*|imply|prove|mean)\w*\s*(?:of\s+)?(?:any\s+)?(?:suspicious\s+)?intent\w*", " ", plain, flags=re.I)
    if INVENTED_RE.search(softened):
        problems.append("unsupported_claim")
    if VAGUE_NUM_RE.search(plain) or ORDINAL_RE.search(plain):
        problems.append("unsupported_quantity")
    if re.search(r"\bapartment (?:complex|building|community)\b", plain, re.I) and not re.search(r"not|fictional|simulat", plain, re.I):
        problems.append("scene_claim")
    for s in _split(plain):
        for w in re.findall(r"(?<=[a-z,] )([A-Z][a-z]+)\b", s):
            if w not in ALLOWED_CAPS:
                problems.append(f"unknown_name:{w}")

    norm = _normalise(text)
    prev = None
    for s in _split(norm):
        probs, used = _eval(s, facts, prev, s)
        if probs:
            # "P-79 at frame 638 and P-4 at frame 647" inside a longer sentence.
            s2 = re.sub(r"\s+(?:involving|with|for)\s+(?:(?:predicted\s+)?tracks?\s+)?(?=P-\d+\s+at\s+frame)", ", ", s)
            parts = _subclauses(s2)
            if len(parts) > 1:
                sub, ctx_used = [], prev
                _, first_tracks, _ = _mentions(parts[0])
                for part in parts:
                    ids_, tr_, _ = _mentions(part)
                    if not ids_ and not tr_ and len(first_tracks) == 1:
                        part = f"P-{next(iter(first_tracks))} {part}"
                        ids_, tr_, _ = _mentions(part)
                    if not ids_ and not tr_ and ctx_used and "SIM-ZONE" not in part:
                        sp = [_check(part, f, s) for f in ctx_used]
                        good = [f for q, f in zip(sp, ctx_used) if not q]
                        if not good:
                            sub += min(sp, key=len)
                        else:
                            ctx_used = good
                        continue
                    q, u = _eval(part, facts, ctx_used, s)
                    sub += q
                    ctx_used = u or ctx_used
                if not sub:
                    probs, used = [], ctx_used
        problems += probs
        i, t, _ = _mentions(s)
        if (i or t) and used:
            prev = used
    return list(dict.fromkeys(problems))
