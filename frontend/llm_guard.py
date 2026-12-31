"""Streamlit glue for the shared Gemini request limits."""

from __future__ import annotations

import streamlit as st

from backend.agent.limits import LIMIT_NOTICE, SessionLimiter

STATE_KEY = "llm_budget"


def guard(client):
    """Attach this session's limiter. One budget covers all three analysts."""
    state = st.session_state.setdefault(STATE_KEY, {"used": 0, "recent": []})
    client.limiter = SessionLimiter(state)
    return client


def accepted(client, question: str) -> bool:
    problem = client.limiter.input_problem(question)
    if problem:
        st.warning(problem)
    return problem is None


def notice(client) -> str | None:
    return LIMIT_NOTICE if client.limiter.denied else None
