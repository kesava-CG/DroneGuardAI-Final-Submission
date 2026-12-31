"""DroneGuard AI Streamlit dashboard over the published SQLite frame index."""

from __future__ import annotations

import os
import sqlite3
import sys
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agent.analyst import (  # noqa: E402
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    OptionalLLMClient,
    SecurityAnalyst,
    load_project_env,
)
from backend import release_gate  # noqa: E402
from backend.agent.limits import ENV_KEYS as LIMIT_ENV_KEYS  # noqa: E402
from backend.agent.tools import AnalystQueryTools  # noqa: E402
from backend.alerts.rules import DISCLAIMER as ALERT_DISCLAIMER  # noqa: E402
from backend.telemetry.telemetry_simulator import DISCLAIMER as TELEMETRY_DISCLAIMER  # noqa: E402
from frontend import llm_guard  # noqa: E402

BASELINE_DB_PATH = PROJECT_ROOT / "outputs" / "index" / "uav0000086_00000_v_frame_index.sqlite"
BASELINE_VIDEO_PATH = (
    PROJECT_ROOT / "outputs" / "tracking" / "uav0000086_00000_v_sample100_tracking.mp4"
)
INDEX_CHOICES = {
    "Baseline: uav0000086_00000_v": {
        "db": BASELINE_DB_PATH,
        "video": BASELINE_VIDEO_PATH,
        "coverage": (
            "This application covers the indexed 100-frame sample of uav0000086_00000_v "
            "(frames 1-100, timestamps 0.000-4.125). The reconstructed source video contains "
            "464 frames. Unique track IDs are not equal to unique people."
        ),
    },
    "Multi-class: uav0000339_00001_v": {
        "db": PROJECT_ROOT
        / "outputs"
        / "multiclass"
        / "index"
        / "uav0000339_00001_v_frame_index.sqlite",
        "video": PROJECT_ROOT
        / "outputs"
        / "multiclass"
        / "tracking"
        / "uav0000339_00001_v_sample100_tracking.mp4",
        "coverage": (
            "Multi-class experiment: indexed 100-frame sample of uav0000339_00001_v. "
            "Classes are person, bicycle, car, motorcycle, bus, and truck. "
            "Vehicle authorization is unverified unless a trusted identity exists."
        ),
    },
    "Multi-class: uav0000305_00000_v": {
        "db": PROJECT_ROOT
        / "outputs"
        / "multiclass"
        / "index"
        / "uav0000305_00000_v_frame_index.sqlite",
        "video": PROJECT_ROOT
        / "outputs"
        / "multiclass"
        / "tracking"
        / "uav0000305_00000_v_sample100_tracking.mp4",
        "coverage": (
            "Multi-class bus supplement: indexed 100-frame sample of uav0000305_00000_v. "
            "Classes are person, bicycle, car, motorcycle, bus, and truck. "
            "Vehicle authorization is unverified unless a trusted identity exists."
        ),
    },
}
REQUIRED_TABLES = {"index_meta", "frames", "detections", "tracks", "telemetry", "alerts"}
LLM_ENV_KEYS = (
    "DRONEGUARD_LLM_API_KEY",
    "DRONEGUARD_LLM_BASE_URL",
    "DRONEGUARD_LLM_MODEL",
    *LIMIT_ENV_KEYS,
    "KIOS_SIM_MODE",
)
SECTIONS = (
    "Overview and system health",
    "AI Security Analyst",
    "Security Alerts",
    "Object Detection search",
    "Track Explorer",
    "Simulated Drone Telemetry",
)
APP_VIEWS = ("Apartment Security Demo", "VisDrone Benchmark", "KIOS Security Demo", "Synthetic Drone Demo")
COVERAGE_NOTE = INDEX_CHOICES["Baseline: uav0000086_00000_v"]["coverage"]


def selected_index() -> dict[str, Any]:
    """Return the currently selected index paths, defaulting to the baseline."""
    label = st.session_state.get("index_label", "Baseline: uav0000086_00000_v")
    choice = INDEX_CHOICES.get(label) or INDEX_CHOICES["Baseline: uav0000086_00000_v"]
    if not Path(choice["db"]).is_file():
        return INDEX_CHOICES["Baseline: uav0000086_00000_v"]
    return choice


def apply_runtime_credentials() -> None:
    """Load local .env and Streamlit secrets; keep restricted release gates closed."""
    os.environ["KIOS_SIM_MODE"] = "deploy"
    load_project_env()
    try:
        secrets = st.secrets
    except Exception:
        return
    for key in LLM_ENV_KEYS:
        if key == "KIOS_SIM_MODE":
            continue
        if os.environ.get(key, "").strip():
            continue
        value = _secret_value(secrets, key)
        if value:
            os.environ[key] = value


def _secret_value(secrets: Any, key: str) -> str:
    try:
        if key in secrets:
            return str(secrets[key]).strip()
    except Exception:
        return ""
    try:
        nested = secrets.get("droneguard", {})
        if key in nested:
            return str(nested[key]).strip()
    except Exception:
        return ""
    return ""


def inspect_index(db_path: Path) -> dict[str, Any]:
    """Open the published index read-only and fail closed if it is unusable."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Frame index not found: {db_path}")
    uri = db_path.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()
        if not integrity or str(integrity[0]).lower() != "ok":
            raise RuntimeError("Frame index failed SQLite integrity_check")
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        missing = sorted(REQUIRED_TABLES - tables)
        if missing:
            raise RuntimeError(f"Frame index is missing tables: {', '.join(missing)}")
        counts = {
            "frames": connection.execute("SELECT COUNT(*) FROM frames").fetchone()[0],
            "detections": connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0],
            "tracks": connection.execute("SELECT COUNT(*) FROM tracks").fetchone()[0],
            "telemetry": connection.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0],
            "alerts": connection.execute("SELECT COUNT(*) FROM alerts").fetchone()[0],
            "high_alerts": connection.execute(
                "SELECT COUNT(*) FROM alerts WHERE severity = 'HIGH'"
            ).fetchone()[0],
        }
        meta = connection.execute("SELECT * FROM index_meta LIMIT 1").fetchone()
    return {
        "ok": True,
        "path": str(db_path),
        "counts": counts,
        "sequence_id": meta[0] if meta else "uav0000086_00000_v",
    }


@st.cache_resource
def load_tools(db_path: str) -> AnalystQueryTools:
    inspect_index(Path(db_path))
    return AnalystQueryTools(db_path)


def get_analyst() -> SecurityAnalyst:
    apply_runtime_credentials()
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
    if "analyst" not in st.session_state:
        choice = selected_index()
        st.session_state.analyst = SecurityAnalyst(
            db_path=choice["db"],
            log_sessions=False,
            force_fallback=bool(st.session_state.get("force_fallback", False)),
            session_name=st.session_state.session_id,
        )
        st.session_state.analyst_db = str(choice["db"])
    analyst = st.session_state.analyst
    choice = selected_index()
    if st.session_state.get("analyst_db") != str(choice["db"]):
        st.session_state.analyst = SecurityAnalyst(
            db_path=choice["db"],
            log_sessions=False,
            force_fallback=bool(st.session_state.get("force_fallback", False)),
            session_name=st.session_state.session_id,
        )
        st.session_state.analyst_db = str(choice["db"])
        st.session_state.messages = []
        analyst = st.session_state.analyst
    analyst.force_fallback = bool(st.session_state.get("force_fallback", False))
    analyst.llm = llm_guard.guard(OptionalLLMClient())
    return analyst


def dataframe(rows: list[dict[str, Any]], columns: list[str] | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    if columns:
        keep = [column for column in columns if column in frame.columns]
        return frame[keep]
    return frame


def render_refs(refs: dict[str, Any] | None) -> None:
    if not refs:
        return
    st.caption("Evidence references")
    st.json(
        {
            "alert_ids": refs.get("alert_ids", []),
            "track_ids": refs.get("track_ids", []),
            "frame_numbers": refs.get("frame_numbers", []),
            "timestamps": refs.get("timestamps", []),
            "record_ids": refs.get("record_ids", []),
        }
    )


def render_overview(health: dict[str, Any], tools: AnalystQueryTools) -> None:
    st.header("Overview and system health")
    choice = selected_index()
    st.info(choice["coverage"])
    overview = tools.get_index_overview()["overview"]
    client = OptionalLLMClient()
    cols = st.columns(4)
    cols[0].metric("Indexed frames", overview["indexed_frames"])
    cols[1].metric("Detections", overview["detection_count"])
    cols[2].metric("Track observations", overview["track_observation_count"])
    cols[3].metric("Alerts", overview["alert_count"])
    cols = st.columns(4)
    cols[0].metric("Unique track IDs", overview["unique_track_ids"])
    cols[1].metric("HIGH alerts", overview["severity_counts"].get("HIGH", 0))
    cols[2].metric("SQLite", "OK" if health["ok"] else "FAILED")
    cols[3].metric("Gemini", "ready" if client.available else "fallback")
    st.write(
        {
            "sqlite_read_only": True,
            "index_path": str(Path(health["path"]).relative_to(PROJECT_ROOT))
            if str(health["path"]).startswith(str(PROJECT_ROOT))
            else health["path"],
            "model_id": client.model,
            "llm_available": client.available,
            "fallback_mode": (not client.available)
            or bool(st.session_state.get("force_fallback", False)),
            "sequence_id": overview["sequence_id"],
            "frame_span": [overview["first_frame"], overview["last_frame"]],
            "timestamp_span": [overview["first_timestamp"], overview["last_timestamp"]],
        }
    )
    st.subheader("Annotated tracking sample")
    st.caption(
        "ByteTrack overlay for the same 100-frame sample used by the selected index. "
        "The video is a stored tracking artifact and is not regenerated at runtime."
    )
    video_path = Path(choice["video"])
    if video_path.is_file():
        st.video(str(video_path))
    else:
        st.warning("Tracking sample video is not available in this deployment.")
    st.warning(TELEMETRY_DISCLAIMER)
    st.warning(ALERT_DISCLAIMER)
    st.caption(tools.limitations)


def render_analyst() -> None:
    st.header("AI Security Analyst")
    st.caption(
        "Questions are answered from SQLite evidence. Gemini 3.1 Flash-Lite may phrase "
        "the answer. If Gemini is unavailable or grounding fails, the deterministic "
        "fallback is returned."
    )
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("meta"):
                st.caption(message["meta"])
            if message.get("refs"):
                render_refs(message["refs"])
    limit = llm_guard.guard(OptionalLLMClient()).limiter.limits.max_input_chars
    question = st.chat_input("Ask a security question, for example: Show HIGH alerts", max_chars=limit)
    if question:
        analyst = get_analyst()
    if question and llm_guard.accepted(analyst.llm, question):
        result = analyst.ask(question)
        source = "deterministic fallback" if result["used_fallback"] else "Gemini phrasing"
        if llm_guard.notice(analyst.llm):
            source += f" | {llm_guard.notice(analyst.llm)}"
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "meta": (
                    f"intent={result['intent']} | {source} | "
                    f"latency_ms={result['latency_ms']}"
                ),
                "refs": result["refs"],
            }
        )
        st.rerun()
    if st.button("Clear this session"):
        analyst = get_analyst()
        analyst.reset_session()
        st.session_state.messages = []
        st.rerun()


def render_alerts(tools: AnalystQueryTools) -> None:
    st.header("Security Alerts")
    st.warning(ALERT_DISCLAIMER)
    severity = st.selectbox("Severity", ["ALL", "HIGH", "MEDIUM", "INFO", "LOW", "CRITICAL"])
    event_type = st.selectbox(
        "Event type",
        [
            "ALL",
            "RESTRICTED_ZONE_INTRUSION",
            "LOITERING",
            "SIMULATED_TELEMETRY_CONTEXT",
            "VEHICLE_PRESENCE",
            "VEHICLE_DWELL",
            "VEHICLE_CONTINUOUS_PRESENCE",
            "VEHICLE_RESTRICTED_ZONE_INTRUSION",
            "VEHICLE_ZONE_MOVEMENT",
            "UNVERIFIED_VEHICLE",
            "UNAUTHORIZED_VEHICLE",
        ],
    )
    payload = tools.list_alerts(
        severity=None if severity == "ALL" else severity,
        event_type=None if event_type == "ALL" else event_type,
    )
    st.metric("Matching alerts", payload["alert_count"])
    st.dataframe(
        dataframe(
            payload["alerts"],
            [
                "alert_id",
                "event_type",
                "severity",
                "track_id",
                "frame_number",
                "timestamp",
                "explanation",
            ],
        ),
        hide_index=True,
        width="stretch",
    )
    render_refs(payload["refs"])
    alert_ids = [row["alert_id"] for row in payload["alerts"]]
    if not alert_ids:
        return
    selected = st.selectbox("Explain alert", alert_ids)
    if st.button("Show explanation"):
        explained = tools.explain_alert(alert_id=selected)
        for item in explained.get("explanations") or []:
            alert = item.get("alert") or {}
            st.write(item.get("stored_explanation") or alert.get("explanation"))
            st.write(
                {
                    "alert_id": alert.get("alert_id"),
                    "track_id": alert.get("track_id"),
                    "frame_number": alert.get("frame_number"),
                    "timestamp": alert.get("timestamp"),
                    "event_type": alert.get("event_type"),
                    "severity": alert.get("severity"),
                    "parent_alert_id": (item.get("parent_alert") or {}).get("alert_id"),
                }
            )
            telemetry = item.get("telemetry") or {}
            if telemetry:
                st.caption(
                    "Simulated telemetry at this frame: "
                    f"battery {telemetry.get('battery_percent')}%, "
                    f"altitude {telemetry.get('altitude_m')} m, "
                    f"data_source={telemetry.get('data_source')}."
                )
        render_refs(explained.get("refs"))


def render_detections(tools: AnalystQueryTools) -> None:
    st.header("Object Detection search")
    st.caption(selected_index()["coverage"])
    class_name = st.selectbox(
        "Class",
        ["person", "bicycle", "car", "motorcycle", "bus", "truck"],
    )
    payload = tools.search_objects(class_name)
    cols = st.columns(2)
    cols[0].metric("M2 detections", payload["detection_count"])
    cols[1].metric("M3 track observations", payload["track_count"])
    search = tools.engine.search_by_class(class_name)
    st.subheader("Detection sample")
    st.dataframe(
        dataframe(
            search["detections"][:50],
            [
                "detection_id",
                "frame_number",
                "timestamp",
                "class_name",
                "confidence",
            ],
        ),
        hide_index=True,
        width="stretch",
    )
    render_refs(payload["refs"])


def render_tracks(tools: AnalystQueryTools) -> None:
    st.header("Track Explorer")
    st.caption("Unique track IDs are not equal to unique objects.")
    track_id = st.number_input("Track ID", min_value=1, value=11, step=1)
    payload = tools.get_track(int(track_id))
    cols = st.columns(3)
    cols[0].metric("Observations", payload["observation_count"])
    cols[1].metric("Alerts", payload["alert_count"])
    cols[2].metric(
        "Frame span",
        f"{payload['first_frame']}–{payload['last_frame']}"
        if payload["first_frame"] is not None
        else "none",
    )
    st.dataframe(
        dataframe(
            payload["tracks"],
            ["frame_number", "timestamp", "track_id", "class_name", "confidence"],
        ),
        hide_index=True,
        width="stretch",
    )
    if payload["alerts"]:
        st.subheader("Related alerts")
        st.dataframe(
            dataframe(
                payload["alerts"],
                ["alert_id", "event_type", "severity", "frame_number", "timestamp"],
            ),
            hide_index=True,
            width="stretch",
        )
    render_refs(payload["refs"])


def render_telemetry(tools: AnalystQueryTools) -> None:
    st.header("Simulated Drone Telemetry")
    st.warning(TELEMETRY_DISCLAIMER)
    frame_number = st.slider("Frame number", min_value=1, max_value=100, value=1)
    payload = tools.get_telemetry(frame_number=int(frame_number))
    telemetry = payload.get("telemetry") or {}
    if not payload.get("found"):
        st.error("No telemetry row exists for that frame.")
        return
    cols = st.columns(4)
    cols[0].metric("Battery %", telemetry.get("battery_percent"))
    cols[1].metric("Altitude m", telemetry.get("altitude_m"))
    cols[2].metric("Speed m/s", telemetry.get("speed_mps"))
    cols[3].metric("Heading deg", telemetry.get("heading_deg"))
    st.write(
        {
            "frame_number": telemetry.get("frame_number"),
            "timestamp": telemetry.get("timestamp"),
            "latitude": telemetry.get("latitude"),
            "longitude": telemetry.get("longitude"),
            "flight_status": telemetry.get("flight_status"),
            "data_source": telemetry.get("data_source"),
        }
    )
    render_refs(payload["refs"])
    frame_payload = tools.get_frame(int(frame_number))
    st.subheader("Frame context")
    st.write(
        {
            "detections": frame_payload.get("detection_count"),
            "tracks": frame_payload.get("track_count"),
            "alerts": frame_payload.get("alert_count"),
            "timestamp": (frame_payload.get("frame") or {}).get("timestamp"),
        }
    )


def main() -> None:
    st.set_page_config(page_title="DroneGuard AI", layout="wide")
    st.title("DroneGuard AI")
    view = st.sidebar.radio("View", APP_VIEWS, index=APP_VIEWS.index("KIOS Security Demo"), key="app_view")
    if view == APP_VIEWS[0]:
        from frontend.apartment_view import render_apartment_view

        apply_runtime_credentials()
        render_apartment_view()
        return
    if view == APP_VIEWS[2]:
        from frontend.kios_sim_view import render_kios_sim_view

        apply_runtime_credentials()
        render_kios_sim_view()
        return
    if view == APP_VIEWS[3]:
        from frontend.synthetic_demo_view import render_synthetic_demo_view

        apply_runtime_credentials()
        render_synthetic_demo_view()
        return
    st.caption("Evidence-grounded drone video security analyst")
    apply_runtime_credentials()
    if not release_gate.visdrone_allowed():
        st.header("VisDrone Benchmark")
        st.info(release_gate.VISDRONE_PENDING)
        return
    available_labels = [
        label
        for label, choice in INDEX_CHOICES.items()
        if Path(choice["db"]).is_file()
    ]
    if "Baseline: uav0000086_00000_v" not in available_labels:
        st.header("VisDrone Benchmark")
        st.info(release_gate.VISDRONE_MISSING)
        st.stop()

    with st.sidebar:
        st.subheader("Index")
        previous = st.session_state.get("index_label", available_labels[0])
        if previous not in available_labels:
            previous = available_labels[0]
        st.session_state.index_label = st.selectbox(
            "Indexed sequence",
            available_labels,
            index=available_labels.index(previous),
        )
        st.subheader("Navigation")
        section = st.radio("Section", SECTIONS, label_visibility="collapsed")
        st.session_state.force_fallback = st.checkbox(
            "Force deterministic fallback",
            value=bool(st.session_state.get("force_fallback", False)),
        )
        client = OptionalLLMClient()
        st.write("Gemini available" if client.available else "Fallback only")
        st.caption(f"Model: {client.model or DEFAULT_LLM_MODEL}")
        st.caption(f"Base URL configured: {bool(client.base_url or DEFAULT_LLM_BASE_URL)}")
        st.caption(selected_index()["coverage"])

    choice = selected_index()
    if st.session_state.get("analyst_db") and st.session_state.get("analyst_db") != str(choice["db"]):
        st.session_state.messages = []
        st.session_state.pop("analyst", None)
        st.session_state.analyst_db = str(choice["db"])
    try:
        health = inspect_index(Path(choice["db"]))
        tools = load_tools(str(choice["db"]))
    except Exception as exc:
        st.header("VisDrone Benchmark")
        st.info(release_gate.VISDRONE_MISSING)
        st.caption(f"Frame index could not be read ({type(exc).__name__}).")
        st.stop()

    if section == "Overview and system health":
        render_overview(health, tools)
    elif section == "AI Security Analyst":
        render_analyst()
    elif section == "Security Alerts":
        render_alerts(tools)
    elif section == "Object Detection search":
        render_detections(tools)
    elif section == "Track Explorer":
        render_tracks(tools)
    else:
        render_telemetry(tools)


if __name__ == "__main__":
    main()
