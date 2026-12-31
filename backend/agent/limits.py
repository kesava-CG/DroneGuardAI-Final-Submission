"""Shared request limits for the dashboard's Gemini clients. Standard library only.

The dashboard attaches a SessionLimiter to each client. Clients created without one, as in the offline
evaluations, behave exactly as before.

Global counters live in process memory and reset when the process restarts. Each server process has its
own budget, so a provider-side quota or spending cap is still required.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, fields
from typing import Any, Callable

LOGGER = logging.getLogger("droneguard.limits")
PREFIX = "DRONEGUARD_LLM_"
MINUTE, DAY = 60.0, 86400.0
CACHE_ENTRIES = 256
CACHE_MAX_CHARS = 16_000
LIMIT_NOTICE = "AI phrasing is temporarily limited, so this answer comes from the stored records only."


@dataclass(frozen=True)
class Limits:
    session_limit: int = 20
    session_per_minute: int = 6
    global_per_minute: int = 12
    global_daily: int = 300
    max_concurrent: int = 2
    max_input_chars: int = 500
    timeout_seconds: int = 12
    max_output_tokens: int = 1024
    dedup_seconds: int = 300
    cooldown_seconds: int = 60

    @classmethod
    def from_env(cls, env=None) -> "Limits":
        env = os.environ if env is None else env
        values = {}
        for f in fields(cls):
            raw = str(env.get(PREFIX + f.name.upper(), "")).strip()
            if not raw:
                continue
            floor = 1 if f.name in ("max_input_chars", "timeout_seconds", "max_output_tokens") else 0
            try:
                value = int(raw)
            except ValueError:
                value = -1
            if value < floor:
                LOGGER.warning("Ignoring invalid %s%s; using the default", PREFIX, f.name.upper())
                continue
            values[f.name] = value
        return cls(**values)


ENV_KEYS = tuple(PREFIX + f.name.upper() for f in fields(Limits))


def cache_key(base_url: str, payload: dict[str, Any]) -> str:
    """Hash of the endpoint and the complete request body: model, settings, system prompt and context."""
    return hashlib.sha256(json.dumps([base_url, payload], sort_keys=True, default=str).encode()).hexdigest()


def _trim(window: deque, now: float, span: float) -> None:
    while window and now - window[0] >= span:
        window.popleft()


class GlobalLimiter:
    """Process-wide budget shared by every session and analyst."""

    def __init__(self, limits: Limits | None = None, clock: Callable[[], float] = time.monotonic):
        self.limits = limits or Limits()
        self.clock = clock
        self._lock = threading.Lock()
        self._minute: deque = deque()
        self._day: deque = deque()
        self._active: set[str] = set()
        self._cooldown_until = 0.0
        self._cache: OrderedDict[str, tuple[float, str]] = OrderedDict()

    def cached(self, key: str) -> str | None:
        with self._lock:
            hit = self._cache.get(key)
            if hit is None:
                return None
            if self.clock() - hit[0] >= self.limits.dedup_seconds:
                del self._cache[key]
                return None
            self._cache.move_to_end(key)
            return hit[1]

    def acquire(self, key: str, session: dict) -> str | None:
        """Reserve one call atomically. Returns None on success or a reason code."""
        lim = self.limits
        with self._lock:
            now = self.clock()
            recent = [t for t in session.get("recent", []) if now - t < MINUTE]
            session["recent"] = recent
            _trim(self._minute, now, MINUTE)
            _trim(self._day, now, DAY)
            if now < self._cooldown_until:
                return "limit_cooldown"
            if session.get("used", 0) >= lim.session_limit:
                return "limit_session"
            if len(recent) >= lim.session_per_minute:
                return "limit_session_rate"
            if len(self._day) >= lim.global_daily:
                return "limit_global_daily"
            if len(self._minute) >= lim.global_per_minute:
                return "limit_global_rate"
            if key in self._active:
                return "limit_duplicate_in_flight"
            if len(self._active) >= lim.max_concurrent:
                return "limit_concurrency"
            session["used"] = session.get("used", 0) + 1
            recent.append(now)
            self._minute.append(now)
            self._day.append(now)
            self._active.add(key)
            return None

    def release(self, key: str, result: str | None = None, rate_limited: bool = False) -> None:
        with self._lock:
            now = self.clock()
            self._active.discard(key)
            if rate_limited:
                self._cooldown_until = now + self.limits.cooldown_seconds
            if result and self.limits.dedup_seconds and len(result) <= CACHE_MAX_CHARS:
                self._cache[key] = (now, result)
                self._cache.move_to_end(key)
                while len(self._cache) > CACHE_ENTRIES:
                    self._cache.popitem(last=False)


_GLOBAL: GlobalLimiter | None = None
_GLOBAL_LOCK = threading.Lock()


def global_limiter() -> GlobalLimiter:
    global _GLOBAL
    with _GLOBAL_LOCK:
        if _GLOBAL is None:
            _GLOBAL = GlobalLimiter(Limits.from_env())
        return _GLOBAL


class SessionLimiter:
    """One browser session's view of the shared budget. `state` is stored in Streamlit session state."""

    def __init__(self, state: dict, shared: GlobalLimiter | None = None):
        self.state = state
        self.shared = shared or global_limiter()
        self.limits = self.shared.limits
        self.denied: str | None = None

    def input_problem(self, question: str) -> str | None:
        if len((question or "").strip()) > self.limits.max_input_chars:
            return f"Please shorten your question to {self.limits.max_input_chars} characters or fewer."
        return None

    def run(self, base_url: str, payload: dict[str, Any],
            send: Callable[[dict[str, Any], float], tuple[str | None, str | None]]) -> tuple[str | None, str | None]:
        """Return (text, error code). `send` performs the HTTP call and reports its own error code."""
        payload = {**payload, "max_tokens": self.limits.max_output_tokens}
        key = cache_key(base_url, payload)
        hit = self.shared.cached(key)
        if hit is not None:
            return hit, None
        reason = self.shared.acquire(key, self.state)
        if reason:
            self.denied = reason
            LOGGER.info("LLM call skipped (%s); using deterministic fallback", reason)
            return None, reason
        text, error = None, "llm_failed"
        try:
            text, error = send(payload, self.limits.timeout_seconds)
        except Exception as exc:
            LOGGER.info("LLM call failed (%s); using deterministic fallback", type(exc).__name__)
        finally:
            self.shared.release(key, text, error == "llm_rate_limited")
        return text, error
