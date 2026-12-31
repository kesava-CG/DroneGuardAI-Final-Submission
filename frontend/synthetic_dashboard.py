"""Operations dashboard for the Synthetic Drone Demo.

The browser component draws and navigates. Questions are answered here by the existing analyst.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from backend.apartment.analyst import GeminiClient
from backend.synthetic_demo import navigation as nav
from backend.synthetic_demo.analyst import SAMPLE_QUESTIONS, SyntheticAnalyst
from frontend import llm_guard, synthetic_dashboard_data as D

ASSET_DIR = Path(__file__).parent / "synthetic_dashboard_ui"
KEY = "syn_dash"
MAX_MESSAGES = 30
S = st.session_state

PAGE_CSS = """<style>
.stApp, [data-testid="stAppViewContainer"] { background:#0a111f; }
[data-testid="stHeader"], [data-testid="stHeader"] * { background:transparent; pointer-events:none; }
[data-testid="stHeader"] button, [data-testid="stHeader"] button * { pointer-events:auto; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap:0; }
[data-testid="stAppDeployButton"] { display:none; }
[data-testid="stHeader"] { z-index:1; }
[data-testid="stHeader"] button, [data-testid="stHeader"] span, [data-testid="stExpandSidebarButton"] * { color:#cbd5e1; }
[data-testid="stMainBlockContainer"] { max-width:100%; padding:.75rem 2.75rem 1.5rem; }
@media (max-width:900px) { [data-testid="stMainBlockContainer"] { padding:3rem .6rem 1.5rem; } }
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:has(h1) { display:none; }
[data-testid="stSidebar"] { background:#0f1829; border-right:1px solid #1e2b42; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] svg { color:#dbe4f0; }
</style>"""


@st.cache_resource
def _component():
    read = lambda n: (ASSET_DIR / n).read_text(encoding="utf-8")
    return st.components.v2.component("synthetic_dashboard", html=read("dashboard.html"),
                                      css=read("dashboard.css"), js=read("scene.js") + "\n" + read("dashboard.js"))


@st.cache_resource
def _payload(_tools):
    return D.payload(_tools)


def _get(name):
    state = S.get(KEY)
    if state is None:
        return None
    return state.get(name) if hasattr(state, "get") else getattr(state, name, None)


def apply_view(t, view) -> None:
    """Store the frame and alert chosen in the browser, ignoring invalid values."""
    if not isinstance(view, dict):
        return
    frame, event = view.get("frame"), view.get("event")
    if isinstance(frame, int) and not isinstance(frame, bool):
        S["syn_frame"] = nav.clamp(frame, t.meta["frames"])
    if isinstance(event, str) and event in t.by_id and event != S.get("syn_event"):
        S["syn_event"] = event
        if "syn_analyst" in S:
            S["syn_analyst"].select(event)


def handle(t, action, client=None) -> None:
    if not isinstance(action, dict):
        return
    kind = action.get("type")
    apply_view(t, action.get("view"))
    if kind == "ask":
        S["syn_dash_seq"] = S.get("syn_dash_seq", 0) + 1
        S["syn_dash_error"] = None
        q = action.get("question")
        if not isinstance(q, str) or not q.strip():
            return
        client = client or llm_guard.guard(GeminiClient())
        problem = client.limiter.input_problem(q)
        if problem:
            S["syn_dash_error"] = problem
            return
        a = _analyst(t, client)
        r = a.ask(q)
        r["limit_notice"] = llm_guard.notice(client)
        r.pop("rejected_explanation", None)
        S["syn_dash_msgs"] = [*S.get("syn_dash_msgs", []), D.answer(r, t)][-MAX_MESSAGES:]
        S["syn_event"] = a.memory.get("focus", S["syn_event"])
    elif kind == "clear":
        a = _analyst(t, client or llm_guard.guard(GeminiClient()))
        a.selected = S["syn_event"]
        a.reset()
        S["syn_dash_msgs"], S["syn_dash_error"] = [], None
    elif kind == "fallback":
        S["syn_dash_forced"] = bool(action.get("value"))
    elif kind == "classic":
        S["syn_layout"] = "classic"


def _analyst(t, client):
    if "syn_analyst" not in S:
        S["syn_analyst"] = SyntheticAnalyst(llm=client, tools=t, selected=S["syn_event"])
    a = S["syn_analyst"]
    a.llm, a.force_fallback = client, bool(S.get("syn_dash_forced", False))
    return a


def render(t) -> None:
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    client = llm_guard.guard(GeminiClient())
    a = _analyst(t, client)
    if a.memory.get("focus") != S["syn_event"]:
        a.select(S["syn_event"])
    data = {**_payload(t), "state": {
        "frame": S["syn_frame"], "event": S["syn_event"], "messages": S.get("syn_dash_msgs", []),
        "seq": S.get("syn_dash_seq", 0), "error": S.get("syn_dash_error"),
        "gemini": bool(client.available), "model": client.model, "forced": a.force_fallback,
        "max_chars": client.limiter.limits.max_input_chars, "questions": list(SAMPLE_QUESTIONS)}}
    _component()(key=KEY, data=data, on_view_change=lambda: apply_view(t, _get("view")),
                 on_action_change=lambda: handle(t, _get("action")))
