"""Deterministic release gates for the dashboard. Anything missing or unreadable stays closed."""

from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GATES_PATH = PROJECT_ROOT / "config" / "release_gates.json"
# Git-ignored opt-in for private review on a researcher's own machine.
PREVIEW_PATH = PROJECT_ROOT / "local" / "preview.json"

KIOS_PENDING = ("The KIOS Security Demo is unavailable pending privacy review. "
                "No KIOS footage, event records or annotations are loaded or shown. "
                "The Apartment Security Demo remains available.")
KIOS_UNRELEASED = ("The KIOS Security Demo is unavailable because its release has not been published. "
                   "The Apartment Security Demo remains available.")
VISDRONE_PENDING = ("The VisDrone Benchmark is unavailable in this deployment until usage rights for the "
                    "VisDrone-derived video and index are confirmed. The Apartment Security Demo remains available.")
VISDRONE_MISSING = ("The VisDrone Benchmark is unavailable because its frame index is not present or cannot be read "
                    "in this deployment. The Apartment Security Demo remains available.")


def _read(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def local_preview(name: str) -> bool:
    """True only with the ignored local opt-in file and outside deployment mode."""
    if os.environ.get("KIOS_SIM_MODE", "").strip().lower() == "deploy":
        return False
    return _read(PREVIEW_PATH).get(name) is True


def visdrone_allowed() -> bool:
    entry = _read(GATES_PATH).get("visdrone")
    if isinstance(entry, dict) and entry.get("usage_rights") == "confirmed":
        return True
    return local_preview("visdrone")
