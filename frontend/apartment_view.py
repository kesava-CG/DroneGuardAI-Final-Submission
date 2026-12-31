"""Streamlit view for the Apartment Security Demo."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from backend.apartment.analyst import SAMPLE_QUESTIONS, ApartmentAnalyst, GeminiClient
from backend.apartment.rule_engine import simulate_live_input
from backend.apartment.schema import (
    DB_PATH, OBJECT_CLASSES, SAMPLING_NOTE, SEVERITIES, SIMULATION_DISCLAIMER, SOURCE_TYPE, ValidationError,
)
from backend.apartment.tools import ApartmentTools

SECTIONS = ("Overview", "AI Analyst", "Alerts", "Zones", "Vehicle history", "Event log",
            "Timeline and frames", "Live input test")
COLORS = {"CRITICAL": "#b71c1c", "HIGH": "#ef6c00", "MEDIUM": "#f9a825", "LOW": "#1e88e5", "INFO": "#78909c"}
ALERT_LEVELS = [s for s in reversed(SEVERITIES) if s != "INFO"]
SEVERITY_FILTERS = {
    "All severities": ALERT_LEVELS,
    "High severity (HIGH + CRITICAL)": ["CRITICAL", "HIGH"],
    **{f"{s} only": [s] for s in ALERT_LEVELS},
}


@st.cache_resource
def load_tools(path: str, mtime: float) -> ApartmentTools:
    return ApartmentTools(Path(path))


@st.cache_data
def load_table(path: str, mtime: float, name: str) -> pd.DataFrame:
    return pd.DataFrame(load_tools(path, mtime).table(name))


def hhmm(series: pd.Series) -> pd.Series:
    return series.fillna("").str[11:19]


def show_table(df: pd.DataFrame, columns: list[str], height: int | str = "auto") -> None:
    if df.empty:
        st.info("No matching simulated records.")
        return
    view = df[[c for c in columns if c in df.columns]].copy()
    view["source_type"] = SOURCE_TYPE
    st.dataframe(view, hide_index=True, width="stretch", height=height)


def banner() -> None:
    st.markdown(
        "<div style='background:#fff3cd;border:2px solid #e0a800;border-radius:8px;padding:10px 14px;"
        "color:#5c4400;margin-bottom:12px'><b>SIMULATED DATA</b> &nbsp;Fictional property, people, vehicles "
        "and registration labels. Text-described sampled frames, not real or continuous video.</div>",
        unsafe_allow_html=True,
    )


def header(title: str) -> None:
    st.header(title)
    st.caption(":orange-background[**SIMULATED DATA**]")


# ------------------------------------------------------------------- schematic
def schematic(tools: ApartmentTools, activity: dict[str, dict], points: list[dict] | None = None,
              drone: dict | None = None) -> str:
    s = 8
    w, h = tools.model.config["layout"]["width"], tools.model.config["layout"]["height"]

    def y(v: float) -> float:
        return (h - v) * s

    def fill(z: str) -> str:
        sev = activity.get(z, {}).get("max_severity")
        return {"CRITICAL": "#f8d0d0", "HIGH": "#ffe0c2", "MEDIUM": "#fff3c4", "LOW": "#d6e8fa"}.get(sev, "#e3f1e4")

    def stroke(z: str) -> str:
        return COLORS.get(activity.get(z, {}).get("max_severity"), "#5b8a5e")

    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w*s} {h*s}' width='{w*s}' height='{h*s}' "
           "font-family='Segoe UI, Arial, sans-serif'>",
           f"<rect width='{w*s}' height='{h*s}' fill='#f7f8fa'/>"]
    for z, cfg in tools.model.zones.items():
        x1, y1, x2, y2 = cfg["rect"]
        a = activity.get(z, {})
        n, v = a.get("alert_count", 0), a.get("visits", 0)
        stats = (f"{v} visit{'' if v == 1 else 's'} · {n} alert{'' if n == 1 else 's'}"
                 if "visits" in a else "")
        if cfg.get("perimeter"):
            out.append(f"<rect x='12' y='12' width='{w*s-24}' height='{h*s-24}' fill='none' "
                       f"stroke='{stroke(z)}' stroke-width='14' stroke-dasharray='22 8' opacity='0.8'/>")
            out.append(f"<text x='{w*s/2}' y='44' text-anchor='middle' font-size='15' font-weight='600' "
                       f"fill='#222'>{escape(cfg['name'])} (perimeter){' · ' + stats if stats else ''}</text>")
            continue
        cx, top = (x1 + x2) / 2 * s, y(y2)
        out.append(f"<rect x='{x1*s}' y='{top}' width='{(x2-x1)*s}' height='{(y2-y1)*s}' rx='8' "
                   f"fill='{fill(z)}' stroke='{stroke(z)}' stroke-width='2.5'/>")
        out.append(f"<text x='{cx}' y='{top+24}' text-anchor='middle' font-size='15' font-weight='600' "
                   f"fill='#222'>{escape(cfg['name'])}</text>")
        if stats:
            out.append(f"<text x='{cx}' y='{top+44}' text-anchor='middle' font-size='13' fill='#444'>{stats}</text>")
    dx, dy = tools.model.drone["dock"]
    out.append(f"<rect x='{dx*s-9}' y='{y(dy)-9}' width='18' height='18' fill='#37474f'/>"
               f"<text x='{dx*s}' y='{y(dy)+5}' text-anchor='middle' font-size='12' fill='white'>H</text>")
    for p in points or []:
        color = COLORS.get(p["severity"], "#37474f") if p["severity"] != "INFO" else "#263238"
        px, py = p["x"] * s, y(p["y"])
        shape = (f"<circle cx='{px}' cy='{py}' r='8' fill='{color}'/>" if p["object_class"] == "person"
                 else f"<rect x='{px-10}' y='{py-7}' width='20' height='14' rx='3' fill='{color}'/>")
        out.append(shape + f"<text x='{px}' y='{py+22}' text-anchor='middle' font-size='12' "
                           f"fill='#111'>{escape(p['entity_id'])}</text>")
    if drone:
        px, py = drone["x"] * s, y(drone["y"])
        out.append(f"<path d='M{px-11} {py-11}L{px+11} {py+11}M{px+11} {py-11}L{px-11} {py+11}' "
                   "stroke='#6a1b9a' stroke-width='5'/>")
    out.append(f"<text x='{w*s-30}' y='{h*s-30}' text-anchor='end' font-size='14' font-weight='700' "
               "fill='#8a6d00'>SIMULATED DATA</text></svg>")
    return "".join(out)


def alert_card(a: dict, expanded: bool = False) -> None:
    frames = a["evidence_frames"]
    frames = json.loads(frames) if isinstance(frames, str) else frames
    with st.expander(f"{a['severity']} · {a['timestamp'][11:16]} · {a['event_type']} · {a['zone_name']} · "
                     f"{a['alert_id']}", expanded=expanded):
        st.markdown(f"**{a['explanation']}**")
        if a["event_type"] in ("LOITERING", "PARKING_OVERSTAY", "GATE_OBSTRUCTION") and a.get("cleared_at"):
            total = (pd.Timestamp(a["cleared_at"]) - pd.Timestamp(a["started_at"])).total_seconds() / 60
            st.caption(f"The explanation reflects the moment the alert fired. Total duration: {total:.0f} min.")
        st.success(f"Recommended action: {a['recommended_action']}")
        c = st.columns(3)
        c[0].markdown(f"**Alert ID:** {a['alert_id']}  \n**Event type:** {a['event_type']}  \n"
                      f"**Severity:** {a['severity']}")
        c[1].markdown(f"**Raised:** {a['timestamp']}  \n**Zone:** {a['zone_name']}  \n"
                      f"**Cleared:** {(a.get('cleared_at') or '')[11:19] or 'active'}")
        track = a.get("simulated_track_id")
        track = track if isinstance(track, str) else "n/a (drone)"
        c[2].markdown(f"**Entity:** {a['entity_id']}  \n**Track:** {track}  \n"
                      f"**Evidence frames:** {', '.join(map(str, frames))}")
        if isinstance(a.get("escalated_at"), str):
            st.caption(f"Escalated from {a['initial_severity']} to {a['severity']} at {a['escalated_at'][11:19]}.")
        st.caption(a["simulation_disclaimer"])


# -------------------------------------------------------------------- sections
def overview(tools, t):
    header(f"{tools.model.name} overview")
    d = tools.daily_summary()
    st.info(d["summary"])
    c = st.columns(5)
    c[0].metric("Scenarios", d["scenario_count"])
    c[1].metric("Frames", d["sampled_frame_count"], help=SAMPLING_NOTE)
    c[2].metric("Vehicles", d["vehicle_count"])
    c[3].metric("Entries", d["vehicle_entries"], help="Vehicle entries into the property")
    c[4].metric("Alerts", d["alert_count"])
    activity = {z["zone_id"]: z for z in tools.zone_activity()["zones"]}
    st.subheader("Property schematic")
    st.image(schematic(tools, activity), width=900)
    st.caption("Colour shows the highest alert severity in each zone. H marks the drone dock. "
               "Schematic layout only, with no real coordinates.")
    st.subheader("Alerts by severity")
    cols = st.columns(4)
    for col, s in zip(cols, ALERT_LEVELS):
        col.metric(s, d["alerts_by_severity"].get(s, 0))
    st.subheader("Most severe alerts")
    alerts = t("alerts").sort_values(["severity_rank", "second_of_day"], ascending=[False, True])
    for a in alerts.head(4).to_dict("records"):
        alert_card(a)
    st.subheader("Scenarios in the simulated day")
    sc = t("scenarios").assign(start=lambda x: hhmm(x.start_time), end=lambda x: hhmm(x.end_time))
    show_table(sc, ["scenario_id", "start", "end", "title", "category", "sample_seconds", "frame_count",
                    "alert_count", "summary"])
    st.caption(SAMPLING_NOTE)


def analyst_section(tools, t):
    from frontend import llm_guard
    header("AI Analyst")
    client = llm_guard.guard(GeminiClient())
    forced = st.session_state.get("apt_force_fallback", False)
    st.caption(f"{client.model} plans queries over read-only tools and phrases answers. "
               "If it is unavailable or an answer fails the grounding check, a deterministic answer is shown.")
    if "apt_analyst" not in st.session_state:
        st.session_state.apt_analyst = ApartmentAnalyst(tools=tools)
        st.session_state.apt_messages = []
    analyst: ApartmentAnalyst = st.session_state.apt_analyst
    analyst.force_fallback, analyst.llm = forced, client

    pending = None
    with st.expander("Sample questions", expanded=not st.session_state.apt_messages):
        cols = st.columns(2)
        samples = list(SAMPLE_QUESTIONS) + ["Did the blue pickup come twice today?"]
        for i, q in enumerate(samples):
            if cols[i % 2].button(q, key=f"apt_q{i}", width="stretch"):
                pending = q
    question = st.chat_input("Ask about the simulated day, e.g. Where did that truck go next?", key="apt_chat",
                             max_chars=client.limiter.limits.max_input_chars)
    question = question or pending
    if question and llm_guard.accepted(client, question):
        with st.spinner("Checking simulated records..."):
            r = analyst.ask(question)
        r["limit_notice"] = llm_guard.notice(client)
        st.session_state.apt_messages.append(r)
        st.rerun()
    for r in st.session_state.apt_messages:
        with st.chat_message("user"):
            st.write(r["question"])
        with st.chat_message("assistant"):
            st.markdown("\n\n".join(line for line in r["answer"].splitlines() if line.strip()))
            if r.get("limit_notice"):
                st.caption(r["limit_notice"])
            source = f"deterministic fallback ({r['fallback_reason']})" if r["used_fallback"] else "Gemini"
            plan = "; ".join(f"{c['tool']}({', '.join(f'{k}={v}' for k, v in c['args'].items())})"
                             for c in r["calls"]) or "no tool"
            st.caption(f"Plan by {r['planner']}: {plan} | Answer: {source} | {r['latency_ms']} ms")
            if any(r["refs"].values()):
                with st.expander("Evidence references"):
                    st.json(r["refs"])
    if st.session_state.apt_messages and st.button("Clear conversation", key="apt_clear"):
        analyst.reset()
        st.session_state.apt_messages = []
        st.rerun()


def alerts_section(tools, t):
    header("Security alerts")
    df = t("alerts")
    c = st.columns(3)
    level = c[0].selectbox("Severity", list(SEVERITY_FILTERS), key="apt_sev")
    kinds = c[1].multiselect("Event type", sorted(df.event_type.unique()), key="apt_kind")
    zones = c[2].multiselect("Zone", sorted(df.zone_name.unique()), key="apt_azone")
    view = df[df.severity.isin(SEVERITY_FILTERS[level])]
    if kinds:
        view = view[view.event_type.isin(kinds)]
    if zones:
        view = view[view.zone_name.isin(zones)]
    st.metric("Matching alerts", len(view))
    show_table(view.assign(time=hhmm(view.timestamp)),
               ["alert_id", "time", "severity", "event_type", "zone_name", "entity_id", "entity_label",
                "recommended_action"])
    for a in view.to_dict("records"):
        alert_card(a, expanded=len(view) <= 2)


def zones_section(tools, t):
    header("Zone activity")
    rows = tools.zone_activity()["zones"]
    df = pd.DataFrame(rows)
    names = {"vehicles": "Vehicles", "people": "People", "alert_count": "Alerts"}
    long = df.rename(columns=names).melt(id_vars="zone", value_vars=list(names.values()), var_name="measure")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        y=alt.Y("zone:N", title=None, sort=list(df.zone), axis=alt.Axis(labelLimit=220)),
        yOffset=alt.YOffset("measure:N", sort=list(names.values())),
        x=alt.X("value:Q", title="Count", scale=alt.Scale(nice=True)),
        color=alt.Color("measure:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(names.values()), range=["#1f4e79", "#66a3d2", "#d84315"])),
        tooltip=["zone", "measure", "value"]).properties(height=380), width="stretch")
    show_table(df, ["zone", "zone_group", "vehicles", "people", "visits", "alert_count", "max_severity", "purpose"])
    zid = st.selectbox("Inspect zone", list(tools.model.zones), format_func=tools.model.zone_name, key="apt_zone")
    cfg = tools.model.zone(zid)
    st.markdown(f"**Purpose:** {cfg['purpose']}")
    st.markdown(f"**Allowed classes:** {', '.join(cfg['allowed_classes'])}  \n"
                f"**Allowed vehicle roles:** {', '.join(cfg['allowed_vehicle_roles']) or 'none'}")
    if cfg.get("class_hours"):
        st.markdown("**Time limits:** " + ", ".join(f"{k} {a}-{b}" for k, (a, b) in cfg["class_hours"].items()))
    st.markdown("**Configured rules:** " + "; ".join(
        f"{k.replace('_', ' ')} ({', '.join(f'{a}={b}' for a, b in v.items())})" for k, v in cfg["rules"].items()))
    seen = tools.find_entities(zone=zid)["entities"]
    st.subheader(f"Entities seen at {cfg['name']}")
    show_table(pd.DataFrame([{"entity_id": e["entity_id"], "description": e["description"],
                              "access_role": e["access_role"], "track": s["simulated_track_id"],
                              "from": s["from"], "to": s["to"], "frame": s["frame_number"]}
                             for e in seen for s in e["sightings"]]),
               ["entity_id", "description", "access_role", "track", "from", "to", "frame"])
    for a in t("alerts").query("zone_id == @zid").to_dict("records"):
        alert_card(a)


def vehicles_section(tools, t):
    header("Vehicle history")
    st.caption("entity_id identifies one simulated vehicle for the whole day. Each visit gets a new "
               "simulated_track_id. Registration labels are fictional.")
    ents = t("entities")
    veh = ents[ents.category == "vehicle"].copy()
    events = t("events")
    for kind, col in (("ENTRY", "entries"), ("EXIT", "exits")):
        times = events[events.event_type == kind].groupby("entity_id").timestamp.apply(
            lambda s: ", ".join(s.str[11:16]))
        veh[col] = veh.entity_id.map(times).fillna("")
    if st.checkbox("Only vehicles that entered more than once", key="apt_repeat"):
        veh = veh[veh.entry_count > 1]
    show_table(veh, ["entity_id", "description", "object_class", "registration", "access_role",
                     "entry_count", "entries", "exits", "registry_holder"])
    if veh.empty:
        return
    labels = dict(zip(veh.entity_id, veh.entity_id + " · " + veh.description + " (" + veh.registration + ")"))
    ids = list(labels)
    default = next((i for i, e in enumerate(ids) if tools.entities[e]["entry_count"] > 1), 0)
    eid = st.selectbox("Vehicle", ids, index=default, format_func=labels.get, key="apt_vehicle")
    hist = tools.entity_history(entity_id=eid)
    e = hist["entity"]
    c = st.columns(4)
    c[0].metric("Entries today", e["entry_count"])
    c[1].metric("Exits today", e["exit_count"])
    c[2].metric("Visits observed", e["visit_count"])
    c[3].metric("Access role", e["access_role"])
    for i, v in enumerate(hist["visits"], 1):
        with st.container(border=True):
            st.markdown(f"**Visit {i}** · track `{v['simulated_track_id']}` · "
                        f"entered {v['entered'] or 'before observation'} · exited {v['exited'] or 'not observed'}")
            st.write(" → ".join(v["route"]))
            show_table(pd.DataFrame(v["events"]), ["event_id", "time", "event_type", "zone", "frame_number", "text"])
    for a in t("alerts").query("entity_id == @eid").to_dict("records"):
        alert_card(a, expanded=True)


def events_section(tools, t):
    header("Event log")
    df = t("events").copy()
    df["time"] = hhmm(df.timestamp)
    df["zone"] = df.zone_id.map(tools.model.zone_name)
    df["from_zone"] = df.from_zone_id.map(lambda z: tools.model.zone_name(z) if isinstance(z, str) else "")
    c = st.columns(3)
    kinds = c[0].multiselect("Event type", sorted(df.event_type.unique()), key="apt_ekind")
    zones = c[1].multiselect("Zone", sorted(df.zone.unique()), key="apt_ezone")
    text = c[2].text_input("Search", key="apt_esearch", placeholder="e.g. blue or SIM-VEH-006")
    if kinds:
        df = df[df.event_type.isin(kinds)]
    if zones:
        df = df[df.zone.isin(zones)]
    if text:
        hay = (df.description + " " + df.entity_id + " " + df.event_id + " " + df.simulated_track_id).str.lower()
        df = df[hay.str.contains(text.lower(), regex=False)]
    cols = ["event_id", "time", "event_type", "entity_id", "simulated_track_id", "object_class", "from_zone",
            "zone", "frame_number", "description"]
    for tab, cat in zip(st.tabs(["Vehicles", "People"]), ("vehicle", "person")):
        with tab:
            part = df[df.category == cat]
            st.caption(f"{len(part)} simulated events")
            show_table(part, cols, height=450)


def timeline_section(tools, t):
    header("Daily timeline")
    st.caption(SAMPLING_NOTE)
    sc, ev, al = t("scenarios").copy(), t("events").copy(), t("alerts").copy()
    for df, cols in ((sc, ("start_time", "end_time")), (ev, ("timestamp",)), (al, ("timestamp",))):
        for col in cols:
            df[col + "_dt"] = pd.to_datetime(df[col].str[:19])
    day = tools.model.date
    scale = alt.Scale(domain=[f"{day}T00:00:00", f"{day}T23:59:59"])
    axis = alt.Axis(format="%H:%M", title="Simulated time")
    ev["zone"] = ev.zone_id.map(tools.model.zone_name)
    order = [z["name"] for z in tools.model.zones.values()]
    event_colors = {"ENTRY": "#2e7d32", "EXIT": "#6a1b9a", "ZONE_TRANSITION": "#80cbc4",
                    "FIRST_SEEN": "#b0bec5", "LEFT_VIEW": "#cfd8dc"}
    palette = alt.Scale(domain=list(event_colors) + ALERT_LEVELS,
                        range=list(event_colors.values()) + [COLORS[s] for s in ALERT_LEVELS])
    yaxis = alt.Axis(labelLimit=220)
    points = alt.Chart(ev).mark_circle(size=70, opacity=0.8).encode(
        x=alt.X("timestamp_dt:T", scale=scale, axis=axis),
        y=alt.Y("zone:N", sort=order, title=None, axis=yaxis),
        color=alt.Color("event_type:N", scale=palette, title=None,
                        legend=alt.Legend(orient="bottom", columns=2, labelLimit=200)),
        tooltip=["event_id", alt.Tooltip("timestamp_dt:T", format="%H:%M:%S"), "description", "frame_number"])
    marks = alt.Chart(al).mark_point(shape="diamond", size=260, filled=True, opacity=1,
                                     stroke="black", strokeWidth=1).encode(
        x=alt.X("timestamp_dt:T", scale=scale), y=alt.Y("zone_name:N", sort=order),
        color=alt.Color("severity:N", scale=palette),
        tooltip=["alert_id", "severity", "event_type", "explanation"])
    st.altair_chart(alt.layer(points, marks).properties(height=480), width="stretch")
    st.caption("Dots are events and diamonds are alerts.")

    st.subheader("Replay a patrol window")
    titles = {r.scenario_id: f"{r.scenario_id} · {r.start_time[11:16]} · {r.title}" for r in sc.itertuples()}
    sid = st.selectbox("Scenario", list(titles), format_func=titles.get, key="apt_scn")
    row = sc[sc.scenario_id == sid].iloc[0]
    st.write(row.summary)
    frames = t("frames").query("scenario_id == @sid")
    number = st.slider("Sampled frame", int(row.first_frame), int(row.last_frame),
                       int(row.first_frame), key=f"apt_frame_{sid}")
    frame = tools.get_frame(number)
    obs = tools.table("observations", "frame_number = ?", (number,))
    tele = tools.table("telemetry", "frame_number = ?", (number,))[0]
    left, right = st.columns([3, 2])
    with left:
        active = {}
        for a in al[(al.scenario_id == sid) & (al.frame_number <= number)].sort_values("severity_rank").itertuples():
            active[a.zone_id] = {"max_severity": a.severity}
        st.image(schematic(tools, active, obs, tele), width="stretch")
        st.caption("Circles are people, rectangles are vehicles, the purple cross is the drone.")
    with right:
        st.markdown(f"**Frame {number} · {frame['time']}**")
        st.write(frame["description"])
        m = st.columns(2)
        m[0].metric("Battery", f"{tele['battery_percent']}%")
        m[1].metric("Link", f"{tele['link_quality']}%")
        st.caption(f"{tele['drone_id']} · {tele['flight_status']} · {tele['altitude_m']} m · "
                   f"{tele['speed_mps']} m/s · {tele['gps_satellites']} GPS satellites")
        raised = al[(al.scenario_id == sid) & (al.frame_number <= number)]
        st.markdown(f"**Alerts raised so far: {len(raised)}**")
        for a in raised.to_dict("records"):
            if isinstance(a["escalated_at"], str) and tele["timestamp"] < a["escalated_at"]:
                st.warning(f"{a['alert_id']} raised as {a['initial_severity']} {a['event_type']} "
                           f"at {a['timestamp'][11:19]}.")
            else:
                alert_card(a)
    if obs:
        show_table(pd.DataFrame(obs), ["entity_id", "simulated_track_id", "object_class", "zone_id", "activity",
                                       "event_id", "event_type", "severity", "event_description"])
    st.subheader("Frame descriptions")
    show_table(frames.assign(time=hhmm(frames.timestamp)),
               ["frame_number", "time", "zone_id", "object_count", "frame_description"], height=300)
    with st.expander("Look up any frame number"):
        n = st.number_input("Frame number", 1, int(t("frames").frame_number.max()), 1, key="apt_lookup")
        st.json(tools.call("get_frame", {"frame_number": int(n)}))


def live_section(tools, t):
    header("Live input test")
    st.caption("Send an ad-hoc observation through the same rule engine. Results are not saved.")
    with st.form("apt_live"):
        c = st.columns(3)
        cls = c[0].selectbox("Object class", OBJECT_CLASSES, index=2)
        zone = c[1].selectbox("Zone", list(tools.model.zones), format_func=tools.model.zone_name)
        start = c[2].text_input("Start time (HH:MM)", "23:00")
        c = st.columns(3)
        minutes = c[0].number_input("Minutes observed", 1, 300, 10)
        activity = c[1].selectbox("Activity", ["present", "parked", "waiting", "stopped", "blocking"])
        entry = c[2].checkbox("Entering the property here", value=True)
        c = st.columns(4)
        reg = c[0].selectbox("Registration (vehicles)", ["(unregistered)"] + list(tools.model.registry))
        access = c[1].selectbox("Access pass (people)", ["none", "visitor", "service", "resident"])
        battery = c[2].slider("Battery %", 5, 100, 90)
        link = c[3].slider("Link quality %", 5, 100, 95)
        go = st.form_submit_button("Run through rule engine")
    if go:
        try:
            res = simulate_live_input(
                tools.model, object_class=cls, zone_id=zone, start=start, minutes=int(minutes),
                activity=activity, registration=None if reg.startswith("(") else reg, access_pass=access,
                entry=entry, battery_percent=battery, link_quality=link)
        except ValidationError as exc:
            st.error(str(exc))
            return
        n = len(res["alerts"])
        st.write(f"Processed {res['frames']} sampled frames and raised {n} alert{'' if n == 1 else 's'}.")
        for a in res["alerts"]:
            alert_card(a, expanded=True)
        if not res["alerts"]:
            st.info("No rule was triggered by this input.")


VIEWS = dict(zip(SECTIONS, (overview, analyst_section, alerts_section, zones_section, vehicles_section,
                            events_section, timeline_section, live_section)))


def render_apartment_view(db_path: Path = DB_PATH) -> None:
    banner()
    if not Path(db_path).is_file():
        st.error("The apartment simulation database is missing. Build it with "
                 "`python -m backend.apartment.build_dataset`.")
        return
    path, mtime = str(db_path), Path(db_path).stat().st_mtime
    tools = load_tools(path, mtime)
    with st.sidebar:
        st.subheader("Apartment Security Demo")
        section = st.radio("Apartment section", SECTIONS, key="apt_section", label_visibility="collapsed")
        st.checkbox("Force deterministic fallback", key="apt_force_fallback")
        client = GeminiClient()
        st.write("Gemini available" if client.available else "Fallback only")
        st.caption(f"Model: {client.model}")
        st.warning("SIMULATED DATA")
        st.caption(f"{tools.model.name} · simulated day {tools.model.date} · seed {tools.meta['seed']}")
    VIEWS[section](tools, lambda name: load_table(path, mtime, name))
    st.divider()
    st.caption(SIMULATION_DISCLAIMER)
