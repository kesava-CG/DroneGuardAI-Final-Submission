"""KIOS security view: simulated events over real drone footage."""

from __future__ import annotations

import logging
import shutil
import threading
import time
import os
import uuid
from collections import defaultdict
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from backend import release_gate
from backend.kios_sim import assets
from backend.kios_sim.analyst import SAMPLE_QUESTIONS, KiosSimAnalyst
from backend.kios_sim.schema import (ATTRIBUTION, CLASSES, DB_NAME, DISCLAIMER, EVENT_TYPES,
                                     OUTPUT_DIR, PROJECT_ROOT, SCENE_NOTE, TRACK_NOTE, VIDEO_NAME, track_ref)
from backend.kios_sim.tools import KiosSimTools
from frontend import llm_guard

PLAYER_DIR = Path(__file__).parent / "kios_player"
BADGES = {"real": ("#dcefe0", "#1d5e2c", "RECORDED DRONE FEED — KIOS DATASET"), "pred": ("#dbe8f7", "#1f4e79", "MODEL PREDICTION"),
          "sim": ("#fdecc8", "#7a4b00", "SIMULATED")}
SECTIONS = ("Monitor", "Authorization", "Analyst")


def asset_dir() -> Path:
    return Path(os.environ.get("KIOS_SIM_ASSETS") or OUTPUT_DIR)


def missing_assets(folder: Path) -> list[str]:
    return [n for n in (DB_NAME, VIDEO_NAME) if not (folder / n).is_file()]


ATTRIBUTION_MD = (
    f'Footage and annotations: "{ATTRIBUTION["title"]}" by {", ".join(ATTRIBUTION["creators"])} '
    f'({ATTRIBUTION["affiliation"]}), published on [{ATTRIBUTION["publisher"]}]({ATTRIBUTION["url"]}) '
    f'(doi:{ATTRIBUTION["doi"]}), licensed under [{ATTRIBUTION["license"]}]({ATTRIBUTION["license_url"]}). '
    f'**Modifications:** {assets.MODIFICATIONS} The material is provided as-is without warranties, and the '
    "creators do not endorse this project.")
RETRY_AFTER_S = 60


def _settings_from_secrets() -> None:
    for key in ("KIOS_SIM_ASSETS", "KIOS_SIM_MODE"):
        if os.environ.get(key):
            continue
        try:
            if key in st.secrets:
                os.environ[key] = str(st.secrets[key])
        except Exception:  # no secrets configured
            return


@st.cache_resource
def _failures() -> dict:
    return {}


def gate_message() -> str | None:
    """Return why the KIOS demo is closed, or None when it may be shown. Fails closed."""
    try:
        manifest = assets.load_manifest(assets.MANIFEST_PATH)
    except assets.AssetError:
        return release_gate.KIOS_PENDING
    if assets.access(manifest) != "closed":
        return None
    approved = manifest.release.get("privacy_review") == "approved"
    return release_gate.KIOS_UNRELEASED if approved else release_gate.KIOS_PENDING


def _require_open() -> None:
    message = gate_message()
    if message:
        raise assets.GatedError(message)


def resolve_assets() -> assets.Resolved:
    """Resolve verified assets, remembering failures briefly so each rerun does not retry."""
    _require_open()
    failed = _failures()
    if failed and time.monotonic() - failed["at"] < RETRY_AFTER_S:
        raise assets.AssetError(failed["msg"])
    try:
        res = assets.resolve()
    except assets.AssetError as exc:
        failed.update(at=time.monotonic(), msg=str(exc))
        raise
    failed.clear()
    return res


def badge(kind: str, extra: str = "") -> str:
    bg, fg, text = BADGES[kind]
    return (f'<span style="background:{bg};color:{fg};padding:2px 8px;border-radius:4px;font-size:12px;'
            f'font-weight:700;margin-right:6px">{escape(text + extra)}</span>')


def heading(title: str, *kinds: str) -> None:
    st.markdown(f"#### {title}")
    st.markdown("".join(badge(k) for k in kinds), unsafe_allow_html=True)


def _pack(rows) -> list:
    out = defaultdict(list)
    cls = {}
    for f, t, c, x1, y1, x2, y2, conf in rows:
        cls[t] = CLASSES.index(c)
        out[t] += [int(f), round(float(x1), 2), round(float(y1), 2), round(float(x2), 2),
                   round(float(y2), 2), round(float(conf), 4)]
    return [[t, cls[t], a] for t, a in out.items()]


@st.cache_resource
def load_tools(path: str, mtime: float) -> KiosSimTools:
    return KiosSimTools(Path(path))


@st.cache_resource
def _component():
    read = lambda n: (PLAYER_DIR / n).read_text(encoding="utf-8")
    return st.components.v2.component("kios_sim_player", html=read("player.html"), css=read("player.css"),
                                      js=read("player.js"))


@st.cache_resource
def _video(path: str, mtime: float) -> bytes:
    return Path(path).read_bytes()


@st.cache_data(show_spinner=False)
def payload(path: str, mtime: float) -> dict:
    t = load_tools(path, mtime)
    base = {"frames": t.meta["frames"], "width": t.meta["width"], "height": t.meta["height"],
            "fps": t.meta["assumed_playback_fps"], "disclaimer": DISCLAIMER,
            "tracks": _pack((r["frame_number"], r["pred_track_id"], t.tracks[r["pred_track_id"]]["class_name"],
                             r["x1"], r["y1"], r["x2"], r["y2"], r["confidence"])
                            for r in t._q("SELECT * FROM observations ORDER BY pred_track_id, frame_number"))}
    base.update(zones=list(t.zones.values()), events=t.events, types=list(EVENT_TYPES),
                telemetry=[[r["altitude_m"], r["battery_percent"], r["link_quality_percent"]]
                           for r in t._q("SELECT * FROM sim_telemetry ORDER BY frame_number")])
    return base


def _media(blob: bytes, mime: str, name: str) -> str:
    from streamlit.runtime import Runtime
    return Runtime.instance().media_file_mgr.add(blob, mime, f"kios_sim.{name}")


STATIC_DIR = PROJECT_ROOT / "static"
STATIC_VIDEO_URL = f"/app/static/{VIDEO_NAME}"
_STATIC_LOCK = threading.Lock()


def ensure_static_video(source: Path) -> str:
    """Copy only the approved KIOS MP4 into Streamlit's static directory and return its URL."""
    src = Path(source).resolve()
    if src.name != VIDEO_NAME:
        raise ValueError(f"Refusing to expose non-approved asset through static serving: {src.name}")
    src_stat = src.stat()
    target = STATIC_DIR / VIDEO_NAME
    with _STATIC_LOCK:
        STATIC_DIR.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            tgt_stat = target.stat()
            if tgt_stat.st_size == src_stat.st_size and tgt_stat.st_mtime_ns >= src_stat.st_mtime_ns:
                return STATIC_VIDEO_URL
        tmp = STATIC_DIR / f".{VIDEO_NAME}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            shutil.copy2(src, tmp)
            os.replace(tmp, target)
        except OSError:
            tmp.unlink(missing_ok=True)
            if target.is_file() and target.stat().st_size == src_stat.st_size:
                return STATIC_VIDEO_URL
            raise
    return STATIC_VIDEO_URL


def player(folder: Path, mode: str) -> None:
    _require_open()
    db, vid = folder / DB_NAME, folder / VIDEO_NAME
    data = {"mode": mode, "video": ensure_static_video(vid),
            "payload": payload(str(db), db.stat().st_mtime)}
    if mode == "security" and "kios_jump" in st.session_state:
        data["jump"], data["nonce"] = st.session_state["kios_jump"]
    _component()(key=f"kios_player_{mode}", data=data)


def _jump(event_id: str) -> None:
    st.session_state["kios_jump"] = (event_id, uuid.uuid4().hex)
    st.session_state["kios_section"] = SECTIONS[0]


def monitor(t: KiosSimTools, folder: Path) -> None:
    _require_open()
    s = t.summarize_activity()
    cols = st.columns(4)
    cols[0].metric("Simulated events", s["total_events"])
    cols[1].metric("High severity", s["by_severity"]["HIGH"])
    cols[2].metric("Tracker diagnostics", s["by_category"]["tracking_diagnostic"])
    cols[3].metric("Predicted tracks in events", s["distinct_tracks_in_events"])
    player(folder, "security")
    st.caption(f"24 FPS PLAYBACK RATE IS ASSUMED; ORIGINAL CAPTURE RATE UNKNOWN. {TRACK_NOTE} "
               "Click a box to highlight it; use the arrow keys to step frames.")
    with st.expander("Rules and thresholds (simulated)"):
        st.markdown(badge("sim", f" · policy v{t.meta['policy_version']}"), unsafe_allow_html=True)
        pol = t.meta["policies"]
        st.write("Stay detection: " + ", ".join(f"{k} = {v}" for k, v in pol["stay"].items() if k != "source_type"))
        skip = {"rule_id", "version", "enabled", "severity", "zones", "source_type"}
        st.dataframe(pd.DataFrame([{"Event type": k, "Rule": f"{r['rule_id']} v{r['version']}", "Severity": r["severity"],
                                    "Zones": ", ".join(r["zones"]),
                                    "Thresholds": ", ".join(f"{a} = {v}" for a, v in r.items() if a not in skip) or "stay settings",
                                    "Meaning": EVENT_TYPES[k][1]} for k, r in pol["rules"].items()]), hide_index=True)


def authorization(t: KiosSimTools) -> None:
    _require_open()
    heading("Simulated authorization status", "sim")
    st.write("These links between predicted tracks and fictional records were written by hand for the demo. "
             "They say nothing about who owns or may drive any real vehicle.")
    st.dataframe(pd.DataFrame([{"Predicted track": track_ref(c["pred_track_id"]), "Fictional zone": c["zone_id"],
                                "Checked at frame": c["checked_frame"], "Simulated status": c["status"],
                                "Fictional record": c["authorization_ref"] or "—", "Grant type": c["grant_type"] or "—"}
                               for c in t.checks]), hide_index=True)
    heading("Fictional registry and visitor passes", "sim")
    used = {v: track_ref(k) for k, v in t.assignments.items()}
    st.dataframe(pd.DataFrame([{"Fictional record": k, "Type": g["grant_type"], "Fictional vehicle": g["vehicle_id"],
                                "Fictional registration": g["registration"], "Fictional unit": g.get("unit") or g.get("host_unit"),
                                "Permitted zones": ", ".join(g["permitted_zones"]),
                                "Valid frames": f"{g['valid_from_frame']}–{g['valid_to_frame']}" if "valid_from_frame" in g else "all",
                                "Assigned to": used.get(k, "unassigned")} for k, g in t.grants.items()]), hide_index=True)
    st.caption(f"Scenario {t.meta['scenario_id']}, pinned to prediction checksum {t.meta['prediction_sha256'][:16]}…")


def _md(text: str) -> str:
    return "\n".join(("\n" + ln if not ln.startswith("- ") else ln) for ln in text.splitlines()).replace("_", "\\_")


def analyst_section(t: KiosSimTools) -> None:
    from backend.apartment.analyst import GeminiClient
    _require_open()
    heading("Analyst", "sim", "pred")
    client = llm_guard.guard(GeminiClient())
    forced = st.toggle("Deterministic answers only", key="kios_forced")
    st.caption(f"Facts come from read-only tools. {client.model} may add a short explanation, which is shown only "
               "if it passes grounding checks." + ("" if client.available else " Gemini is not configured."))
    if "kios_analyst" not in st.session_state:
        st.session_state.kios_analyst = KiosSimAnalyst(tools=t, llm=client)
        st.session_state.kios_msgs = []
    a = st.session_state.kios_analyst
    a.llm, a.force_fallback = client, forced
    pending = None
    with st.expander("Sample questions", expanded=not st.session_state.kios_msgs):
        cols = st.columns(2)
        for i, q in enumerate(SAMPLE_QUESTIONS):
            if cols[i % 2].button(q, key=f"kios_q{i}", width="stretch"):
                pending = q
    q = st.chat_input("Ask about simulated events, e.g. What happened to track P-79?", key="kios_chat",
                      max_chars=client.limiter.limits.max_input_chars) or pending
    if q and llm_guard.accepted(client, q):
        with st.spinner("Checking records..."):
            r = a.ask(q)
        r.pop("results")
        r["limit_notice"] = llm_guard.notice(client)
        st.session_state.kios_msgs.append(r)
        st.rerun()
    for i, r in enumerate(st.session_state.kios_msgs):
        with st.chat_message("user"):
            st.text(r["question"])
        with st.chat_message("assistant"):
            st.markdown(f"**{r['disclaimer']}**")
            if r["explanation"]:
                st.markdown(badge("sim", " · Gemini explanation"), unsafe_allow_html=True)
                st.text(r["explanation"])
            st.markdown(_md(r["facts"]))
            if r.get("limit_notice"):
                st.caption(r["limit_notice"])
            ids = r["event_ids"][:6]
            if ids:
                cols = st.columns(3)
                for j, e in enumerate(ids):
                    cols[j % 3].button(f"View {e}", key=f"kios_j{i}_{e}", on_click=_jump, args=(e,))
            with st.expander("Technical evidence"):
                if r.get("technical_evidence"):
                    st.text(r["technical_evidence"])
                src = f"deterministic only ({r['fallback_reason']})" if r["used_fallback"] else "grounded Gemini explanation"
                plan = "; ".join(f"{c['tool']}({', '.join(f'{k}={v}' for k, v in c['args'].items())})" for c in r["calls"]) or "no tool"
                st.caption(f"{plan} | {src} | {r['latency_ms']} ms")
    if st.session_state.kios_msgs and st.button("Clear conversation", key="kios_clear"):
        a.reset(); st.session_state.kios_msgs = []; st.rerun()


def evaluation(_t: KiosSimTools | None = None, _folder: Path | None = None) -> None:
    """Keep the legacy evaluation entry point behind the KIOS release gate."""
    _require_open()
    st.info("Prediction evaluation is not available in the monitoring preview.")


def render_kios_sim_view() -> None:
    _settings_from_secrets()
    message = gate_message()
    if message:
        for key in ("kios_analyst", "kios_msgs", "kios_jump"):
            st.session_state.pop(key, None)
        st.header("KIOS Security Demo")
        st.info(message)
        st.caption(ATTRIBUTION_MD)
        return
    st.markdown(f'<div style="background:#7a4b00;color:#fff;padding:10px 14px;border-radius:6px;font-weight:700;'
                f'letter-spacing:.03em">{escape(DISCLAIMER)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="margin:8px 0">{badge("real")}{badge("pred")}{badge("sim")}</div>', unsafe_allow_html=True)
    st.caption(SCENE_NOTE)
    try:
        with st.spinner("Preparing KIOS demo assets..."):
            res = resolve_assets()
    except assets.GatedError:
        st.info(release_gate.KIOS_PENDING)
        st.caption(ATTRIBUTION_MD)
        return
    except assets.AssetError as exc:
        logging.getLogger("droneguard.kios_sim").warning("KIOS assets unavailable: %s", exc)
        st.error(f"The KIOS Security Demo is unavailable. {exc}")
        st.button("Try again", key="kios_retry", on_click=lambda: _failures().clear())
        st.caption(ATTRIBUTION_MD)
        return
    folder = res.folder
    for w in res.warnings:
        logging.getLogger("droneguard.kios_sim").warning(w)
    db = folder / DB_NAME
    t = load_tools(str(db), db.stat().st_mtime)
    st.session_state.setdefault("kios_section", SECTIONS[0])
    sec = st.radio("Section", SECTIONS, key="kios_section", horizontal=True, label_visibility="collapsed")
    if sec == SECTIONS[0]:
        monitor(t, folder)
    elif sec == SECTIONS[1]:
        authorization(t)
    elif sec == SECTIONS[2]:
        analyst_section(t)
    st.caption(ATTRIBUTION_MD)
