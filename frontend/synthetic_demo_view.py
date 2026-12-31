"""Streamlit view for the Synthetic Drone Demo."""

from __future__ import annotations

from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from backend.apartment.analyst import GeminiClient
from backend.synthetic_demo import navigation as nav
from backend.synthetic_demo.analyst import SAMPLE_QUESTIONS, SyntheticAnalyst
from backend.synthetic_demo.schema import (DISCLAIMER, EVENT_LABELS, EVENT_TYPES, SCENE_NOTE, SEVERITIES, SOURCE_TYPE,
                                           TIME_NOTE, TRACK_NOTE, track_ref)
from backend.synthetic_demo.tools import SyntheticTools
from frontend import llm_guard

SECTIONS = ("Monitor", "AI analyst", "Frame sequence and rules")
S = st.session_state


@st.cache_resource
def load_tools() -> SyntheticTools:
    return SyntheticTools()


def badge(text: str = "") -> str:
    return ('<span style="background:#fdecc8;color:#7a4b00;padding:2px 8px;border-radius:4px;font-size:12px;'
            f'font-weight:700;margin-right:6px">SIMULATED{escape(" · " + text) if text else ""}</span>')


def heading(title: str, tag: str = "") -> None:
    st.markdown(f"#### {title} {badge(tag)}", unsafe_allow_html=True)


def table(rows, **kw) -> None:
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("No simulated records.")
        return
    df["Source"] = SOURCE_TYPE
    st.dataframe(df, hide_index=True, width="stretch", **kw)


def kv(d) -> str:
    return ", ".join(f"{k} = {v}" for k, v in d.items() if v is not None) or "none"


def tracks_of(e) -> str:
    return ", ".join(map(track_ref, e["related_track_ids"] or [e["pred_track_id"]]))


def event_label(e) -> str:
    return f"{e['event_id']} · {e['severity']} · {e['label']} · frame {e['frame_number']}"


# ------------------------------------------------------------------ state
def _total() -> int:
    return load_tools().meta["frames"]


def go(frame) -> None:
    S["syn_frame"] = S["syn_slider"] = nav.clamp(frame, _total())


def move(delta: int) -> None:
    go(nav.step(S["syn_frame"], delta, _total()))


def select(event_id: str, jump: bool = True) -> None:
    e = load_tools().by_id[event_id]
    S["syn_event"] = S["syn_pick"] = S["syn_pick2"] = event_id
    if "syn_analyst" in S:
        S["syn_analyst"].select(event_id)
    if jump:
        go(e["evidence_frame"])
        S["syn_section"] = SECTIONS[0]


def skip_to_alert() -> None:
    e = nav.next_alert(load_tools().events, S["syn_frame"])
    if e:
        select(e["event_id"])


def _init(t) -> None:
    S.setdefault("syn_section", SECTIONS[0])
    S.setdefault("syn_frame", 1)
    S.setdefault("syn_event", next((e["event_id"] for e in t.events if e["severity"] == "HIGH"), t.events[0]["event_id"]))
    S.setdefault("syn_msgs", [])
    S["syn_slider"] = S["syn_frame"]
    S["syn_pick"] = S["syn_pick2"] = S["syn_event"]


# ---------------------------------------------------------------- monitor
def timeline(t, frame) -> None:
    heading("Alert timeline")
    df = pd.DataFrame([{"Event": e["event_id"], "Alert": f"{e['event_id']} {e['label']}", "Severity": e["severity"],
                        "Start": e["start_frame"], "End": e["end_frame"], "Frame": e["trigger_frame"],
                        "Track": tracks_of(e), "Zone": e["zone_name"]} for e in t.events])
    x = alt.Scale(domain=[0.5, t.meta["frames"] + 0.5], nice=False)
    axis = alt.Axis(values=list(range(1, t.meta["frames"] + 1)), title="Simulated frame", format="d")
    y = alt.Y("Alert:N", sort=list(df.Alert), title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False))
    color = alt.Color("Severity:N", scale=alt.Scale(domain=list(SEVERITIES), range=[nav.SEVERITY_COLORS[s] for s in SEVERITIES]),
                      legend=alt.Legend(orient="top", title=None))
    tip = ["Event", "Alert", "Severity", "Frame", "Track", "Zone"]
    span = alt.Chart(df).mark_rule(strokeWidth=6, opacity=0.35).encode(
        x=alt.X("Start:Q", scale=x, axis=axis), x2="End:Q", y=y, color=color, tooltip=tip)
    mark = alt.Chart(df).mark_point(shape="diamond", size=220, filled=True, opacity=1).encode(
        x=alt.X("Frame:Q", scale=x, axis=axis), y=y, color=color, tooltip=tip)
    now = alt.Chart(pd.DataFrame({"f": [frame]})).mark_rule(color="#6a1b9a", strokeDash=[5, 4], strokeWidth=2).encode(
        x=alt.X("f:Q", scale=x, axis=axis))
    st.altair_chart(alt.layer(span, mark, now).properties(height=340), width="stretch")
    st.caption("Diamonds mark the frame where each alert fired. Bars show the frames the event spans. "
               "The dashed line is the current frame.")


def evidence_panel(t) -> None:
    heading("Evidence panel")
    st.selectbox("Alert", list(t.by_id), key="syn_pick", format_func=lambda i: event_label(t.by_id[i]),
                 on_change=lambda: select(S["syn_pick"]))
    e = t.get_event_evidence(S["syn_event"])["events"][0]
    with st.container(border=True):
        st.markdown(f"**{e['event_id']} · {e['severity']} · {e['label']}**")
        st.write(e["explanation"])
        c = st.columns(3)
        c[0].markdown(f"**Event ID:** {e['event_id']}  \n**Event type:** {e['event_type']}  \n**Severity:** {e['severity']}")
        c[1].markdown(f"**Frame:** {e['frame_number']} (span {e['start_frame']}–{e['end_frame']})  \n"
                      f"**Demo track ID:** {tracks_of(e)}  \n**Zone ID:** {e['zone_id']} ({e['zone_name']})")
        c[2].markdown(f"**Rule:** {e['rule_id']} v{e['rule_version']}  \n**Thresholds:** {kv(e['thresholds'])}  \n"
                      f"**Measured:** {kv(e['measured'])}")
        st.caption(f"Rule meaning: {e['meaning']}")
        if e.get("authorization"):
            a = e["authorization"]
            st.caption(f"Simulated authorization at frame {a['checked_frame']}: {a['status']}")
        table([{"Evidence ID": v["evidence_id"], "Role": v["role"], "Frame": v["frame_number"], "Track": v["track_id"],
                "Observation": v["obs_id"], "Box": ", ".join(f"{n:g}" for n in v["bbox"]), "Confidence": v["confidence"]}
               for v in e["evidence"]])
        with st.container(horizontal=True):
            for v in e["evidence"]:
                st.button(f"Show frame {v['frame_number']} ({v['role']})", key=f"syn_ev_{v['evidence_id']}",
                          on_click=go, args=(v["frame_number"],))
        p = e["provenance"]
        st.caption(f"Provenance: frames {p['footage']}, evidence {p['evidence']}, zone {p['zone']}, event {p['event']}. "
                   f"Origin {p['origin']}, scenario {p['scenario_id']}.")
        with st.expander("Full event record"):
            st.json(e, expanded=False)


def monitor(t) -> None:
    total, frame = t.meta["frames"], S["syn_frame"]
    f = t.get_frame(frame)
    with st.container(horizontal=True):
        st.button("⏮ First", key="syn_first", on_click=go, args=(1,), disabled=frame == 1)
        st.button("◀ Prev", key="syn_prev", on_click=move, args=(-1,), disabled=frame == 1)
        st.button("Next ▶", key="syn_next", on_click=move, args=(1,), disabled=frame == total, type="primary")
        st.button("Last ⏭", key="syn_last", on_click=go, args=(total,), disabled=frame == total)
        st.button("Jump to next alert", key="syn_skip", on_click=skip_to_alert,
                  disabled=nav.next_alert(t.events, frame) is None)
    st.slider("Simulated frame", 1, total, key="syn_slider", on_change=lambda: go(S["syn_slider"]))

    left, right = st.columns([3, 2])
    with left:
        st.image(nav.schematic(t, frame), width="stretch")
        st.caption("Boxes are simulated detections with demo track IDs. Dotted lines show each track's path. "
                   "The purple drone marks the zone in focus. Dashed borders mark restricted zones.")
    with right:
        st.markdown(f"#### Frame {frame} of {total}: {f['title']}")
        st.markdown(badge("text-described frame"), unsafe_allow_html=True)
        st.write(f["description"])
        for e in f["events"]:
            if e["event_id"] in f["triggered_event_ids"]:
                (st.warning if e["severity"] in ("HIGH", "MEDIUM") else st.info)(
                    f"**{e['severity']} · {e['event_id']}** {e['explanation']}")
                st.button(f"Inspect {e['event_id']}", key=f"syn_now_{e['event_id']}", on_click=select, args=(e["event_id"],))
        st.caption(("" if f["triggered_event_ids"] else "No alert fired in this frame. ")
                   + f"{len(nav.raised_by(t.events, frame))} of {len(t.events)} simulated alerts raised so far.")
        tel = f["telemetry"]
        with st.container(border=True):
            st.markdown(badge("telemetry") + f"**{tel['drone_id']}**", unsafe_allow_html=True)
            st.markdown(f"**Status:** {tel['monitoring_status']} · **Flight:** {tel['flight_status']}  \n"
                        f"**Focus:** {t.zones[tel['focus_zone_id']]['name']}")
            m = st.columns(2)
            m[0].metric("Battery", f"{tel['battery_percent']:g}%")
            m[1].metric("Altitude", f"{tel['altitude_m']:g} m")
            m = st.columns(2)
            m[0].metric("Link quality", f"{tel['link_quality_percent']:g}%")
            m[1].metric("GPS satellites", tel["gps_satellites"])

    with st.expander(f"Simulated detections in frame {frame} ({len(f['observations'])})", expanded=True):
        table([{"Track ID": o["track_id"], "Object": o["object_type"],
                "Zone": t.zones[o["zone_id"]]["name"] if o["zone_id"] else "Outside zones",
                "Box [x1, y1, x2, y2]": ", ".join(f"{n:g}" for n in o["bbox"]), "Confidence": o["confidence"],
                "Observation": o["obs_id"]} for o in f["observations"]])
    timeline(t, frame)
    evidence_panel(t)


# ---------------------------------------------------------------- analyst
def _md(text: str) -> str:
    return "\n".join(("\n" + ln if not ln.startswith("- ") else ln) for ln in text.splitlines()).replace("_", "\\_")


def analyst_section(t) -> None:
    heading("AI analyst")
    client = llm_guard.guard(GeminiClient())
    if "syn_analyst" not in S:
        S["syn_analyst"] = SyntheticAnalyst(llm=client, tools=t, selected=S["syn_event"])
    a = S["syn_analyst"]
    a.llm, a.force_fallback = client, bool(S.get("syn_forced", False))
    st.caption(f"Facts come from read-only tools over the simulated records. {client.model} may add one sentence, "
               "which is shown only if it passes grounding checks." + ("" if client.available else " Gemini is not configured."))
    st.selectbox("Alert meant by “this alert”", list(t.by_id), key="syn_pick2",
                 format_func=lambda i: event_label(t.by_id[i]), on_change=lambda: select(S["syn_pick2"], False))
    pending = None
    with st.expander("Sample questions", expanded=not S["syn_msgs"]):
        cols = st.columns(2)
        for i, q in enumerate(SAMPLE_QUESTIONS):
            if cols[i % 2].button(q, key=f"syn_q{i}", width="stretch"):
                pending = q
    q = st.chat_input("Ask about the simulated patrol, e.g. What happened in frame 8?", key="syn_chat",
                      max_chars=client.limiter.limits.max_input_chars) or pending
    if q and llm_guard.accepted(client, q):
        with st.spinner("Checking simulated records..."):
            r = a.ask(q)
        r.pop("results")
        r.pop("rejected_explanation")
        r["limit_notice"] = llm_guard.notice(client)
        S["syn_msgs"].append(r)
        S["syn_event"] = a.memory.get("focus", S["syn_event"])
        st.rerun()
    for i, r in enumerate(S["syn_msgs"]):
        with st.chat_message("user"):
            st.text(r["question"])
        with st.chat_message("assistant"):
            st.markdown(badge("answer") + escape(r["disclaimer"]), unsafe_allow_html=True)
            if r["explanation"]:
                st.markdown(badge("Gemini explanation"), unsafe_allow_html=True)
                st.text(r["explanation"])
            st.markdown(_md(r["facts"]))
            if r.get("limit_notice"):
                st.caption(r["limit_notice"])
            src = f"deterministic only ({r['fallback_reason']})" if r["used_fallback"] else "grounded Gemini explanation"
            plan = "; ".join(f"{c['tool']}({', '.join(f'{k}={v}' for k, v in c['args'].items())})" for c in r["calls"]) or "no tool"
            st.caption(f"{plan} | {src} | {r['latency_ms']} ms")
            if r["event_ids"]:
                with st.container(horizontal=True):
                    for e in r["event_ids"]:
                        st.button(f"View {e}", key=f"syn_j{i}_{e}", on_click=select, args=(e,))
    if S["syn_msgs"] and st.button("Clear conversation", key="syn_clear"):
        a.selected = S["syn_event"]
        a.reset()
        S["syn_msgs"] = []
        st.rerun()


# --------------------------------------------------------------- sequence
def sequence(t) -> None:
    heading("Simulated frame sequence")
    fired = {}
    for e in t.events:
        fired.setdefault(e["trigger_frame"], []).append(e["event_id"])
    table([{"Frame": f["frame_number"], "Title": f["title"], "Alerts": ", ".join(fired.get(f["frame_number"], [])),
            "Flight": f["telemetry"]["flight_status"], "Status": f["telemetry"]["monitoring_status"],
            "Focus": t.zones[f["focus_zone_id"]]["name"], "Battery %": f["telemetry"]["battery_percent"],
            "Description": f["description"], "Tracks": ", ".join(o["track_id"] for o in f["objects"])}
           for f in t.frames], height=530)
    with st.expander("Inspect a full frame record"):
        n = st.number_input("Frame number", 1, t.meta["frames"], S["syn_frame"], key="syn_lookup")
        st.json(t.frames[int(n) - 1], expanded=False)
    heading("Fictional zones")
    table([{"Zone ID": z["zone_id"], "Name": z["name"], "Kind": z["kind"], "Alerts": z["event_count"],
            "Rules": ", ".join(EVENT_LABELS[r["event_type"]] for r in z["rules"]) or "none"} for z in t.list_zones()["zones"]])
    heading("Rules and thresholds")
    pol = t.meta["policies"]
    st.write("Zone stay detection: " + kv({k: v for k, v in pol["stay"].items() if k != "source_type"}))
    skip = {"rule_id", "version", "enabled", "severity", "zones", "source_type"}
    table([{"Rule": r["rule_id"], "Event type": k, "Severity": r["severity"], "Zones": ", ".join(r["zones"]),
            "Thresholds": kv({a: v for a, v in r.items() if a not in skip}) if set(r) - skip else "stay settings",
            "Meaning": EVENT_TYPES[k][1]} for k, r in pol["rules"].items()])
    heading("Authorization checks")
    table([{"Track": track_ref(c["pred_track_id"]), "Zone": c["zone_id"], "Frame": c["checked_frame"],
            "Status": c["status"], "Fictional record": c["authorization_ref"] or "none"} for c in t.checks])


def _render_kios_dashboard() -> None:
    """Render the operations dashboard with real KIOS footage and saved predictions."""
    import logging

    from backend import release_gate
    from backend.kios_sim import assets
    from backend.kios_sim.schema import DB_NAME, VIDEO_NAME
    from frontend import kios_sim_view, synthetic_dashboard

    kios_sim_view._settings_from_secrets()
    message = kios_sim_view.gate_message()
    if message:
        st.header("Synthetic Drone Demo")
        st.info(message)
        st.caption(kios_sim_view.ATTRIBUTION_MD)
        return
    try:
        with st.spinner("Preparing KIOS demo assets..."):
            res = kios_sim_view.resolve_assets()
    except assets.GatedError:
        st.info(release_gate.KIOS_PENDING)
        st.caption(kios_sim_view.ATTRIBUTION_MD)
        return
    except assets.AssetError as exc:
        logging.getLogger("droneguard.kios_sim").warning("KIOS assets unavailable: %s", exc)
        st.error(f"The KIOS video assets are unavailable. {exc}")
        st.button("Try again", key="syn_kios_retry", on_click=lambda: kios_sim_view._failures().clear())
        st.caption(kios_sim_view.ATTRIBUTION_MD)
        return
    folder = res.folder
    for w in res.warnings:
        logging.getLogger("droneguard.kios_sim").warning(w)
    db, video = folder / DB_NAME, folder / VIDEO_NAME
    t = kios_sim_view.load_tools(str(db), db.stat().st_mtime)
    video_url = kios_sim_view._media(kios_sim_view._video(str(video), video.stat().st_mtime), "video/mp4", "video")
    synthetic_dashboard.render_kios(t, video_url)
    st.caption(kios_sim_view.ATTRIBUTION_MD)


def render_synthetic_demo_view() -> None:
    if "syn_layout" not in S:
        S["syn_layout"] = "classic" if st.query_params.get("layout") == "classic" else "dashboard"
    if S["syn_layout"] != "classic":
        _render_kios_dashboard()
        return
    t = load_tools()
    _init(t)
    with st.sidebar:
        st.subheader("Synthetic Drone Demo")
        st.checkbox("Force deterministic fallback", key="syn_forced")
        client = GeminiClient()
        st.write("Gemini available" if client.available else "Fallback only")
        st.caption(f"Model: {client.model}")
        st.warning("SIMULATED DATA")
        st.caption(f"Scenario {t.meta['scenario_id']} · {t.meta['frames']} frames")
    st.header("Synthetic Drone Demo")
    st.button("Open operations dashboard", key="syn_to_dash", on_click=lambda: S.update(syn_layout="dashboard"))
    st.markdown(f'<div style="background:#7a4b00;color:#fff;padding:10px 14px;border-radius:6px;font-weight:700">'
                f'{escape(DISCLAIMER)}</div>', unsafe_allow_html=True)
    st.caption(f"{SCENE_NOTE} This demonstration follows the assignment's simulated-frame approach and is separate "
               "from any benchmark on real footage.")
    sec = st.radio("Section", SECTIONS, key="syn_section", horizontal=True, label_visibility="collapsed")
    dict(zip(SECTIONS, (monitor, analyst_section, sequence)))[sec](t)
    st.divider()
    st.caption(f"{TIME_NOTE} {TRACK_NOTE}")
