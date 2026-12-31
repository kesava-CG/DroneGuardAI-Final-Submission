"""Controlled security analyst with grounded retrieval and deterministic fallback."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import requests

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.agent.tools import ALLOWED_TOOLS, LIMITATIONS, AnalystQueryTools
from backend.alerts.rules import VEHICLE_CLASSES


LOGGER = logging.getLogger("droneguard.agent")
DEFAULT_LLM_MODEL = "gemini-3.1-flash-lite"
DEFAULT_LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
LLM_TIMEOUT_SECONDS = 30


def load_project_env(env_path: Path | None = None) -> None:
    """Load project-root .env values without overriding existing process variables."""
    path = Path(env_path) if env_path is not None else _PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


load_project_env()

UNSUPPORTED_TERMS = (
    "fire",
    "weapon",
    "gun",
    "crash",
    "explosion",
    "knife",
    "smoke",
)
CLASS_ALIASES = {
    "person": "person",
    "people": "person",
    "persons": "person",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "car": "car",
    "cars": "car",
    "motorcycle": "motorcycle",
    "motorcycles": "motorcycle",
    "motorbike": "motorcycle",
    "motorbikes": "motorcycle",
    "bicycles": "bicycle",
    "bikes": "bicycle",
    "bus": "bus",
    "buses": "bus",
    "truck": "truck",
    "trucks": "truck",
}
FOLLOWUP_MARKERS = (
    "why",
    "that",
    "those",
    "then",
    "this",
    "the first",
    "explain",
    "what about",
)


class AnalystMemory:
    """Per-session conversational context. Instances do not share state."""

    def __init__(self) -> None:
        self.last_intent: str | None = None
        self.last_alert_ids: list[str] = []
        self.last_track_ids: list[int] = []
        self.last_frame_numbers: list[int] = []
        self.last_time_range: tuple[float, float] | None = None
        self.last_evidence_refs: dict[str, list[Any]] = {}
        self.turns: list[dict[str, Any]] = []

    def has_context(self) -> bool:
        """Return True when a previous turn stored usable evidence."""
        return bool(self.last_intent or self.last_alert_ids or self.last_track_ids)

    def update(self, result: dict[str, Any]) -> None:
        """Store evidence references from the latest grounded answer."""
        refs = result.get("refs") or {}
        self.last_intent = result.get("intent")
        self.last_alert_ids = list(refs.get("alert_ids") or [])
        self.last_track_ids = [int(value) for value in refs.get("track_ids") or []]
        self.last_frame_numbers = [int(value) for value in refs.get("frame_numbers") or []]
        self.last_evidence_refs = refs
        time_range = result.get("time_range")
        if time_range:
            self.last_time_range = (float(time_range[0]), float(time_range[1]))
        self.turns.append(
            {
                "question": result.get("question"),
                "intent": result.get("intent"),
                "alert_ids": self.last_alert_ids,
                "track_ids": self.last_track_ids,
            }
        )


class QueryRouter:
    """Deterministic intent router with optional memory-based follow-ups."""

    def route(self, question: str, memory: AnalystMemory) -> dict[str, Any]:
        """Map a natural-language question to an allowlisted tool plan."""
        text = question.strip()
        lowered = text.lower()

        if any(term in lowered for term in UNSUPPORTED_TERMS):
            return {"intent": "unsupported", "tools": [], "args": {}}

        followup = self._route_followup(lowered, memory)
        if followup is not None:
            return followup
        # Standalone questions with explicit entities are not follow-ups.

        frame_match = re.search(r"\bframe\s+(\d+)\b", lowered)
        track_match = re.search(r"\btrack(?:ing)?(?:\s+id)?\s+(\d+)\b", lowered)
        time_match = re.search(
            r"(\d+(?:\.\d+)?)\s*(?:-|–|to|through)\s*(\d+(?:\.\d+)?)",
            lowered,
        )
        class_name = self._extract_class(lowered)

        vehicle_plan = self._route_vehicle(lowered, class_name)
        if vehicle_plan is not None:
            return vehicle_plan

        if "summar" in lowered or "overview" in lowered or "what happened" in lowered:
            return {"intent": "summary", "tools": ["get_index_overview"], "args": {}}

        if any(word in lowered for word in ("why", "explain", "flagged", "raised")):
            args: dict[str, Any] = {}
            if track_match:
                args["track_id"] = int(track_match.group(1))
            if "loiter" in lowered:
                args["event_type"] = "LOITERING"
            if "zone" in lowered or "intrusion" in lowered or "restricted" in lowered:
                args["event_type"] = "RESTRICTED_ZONE_INTRUSION"
            if "high" in lowered:
                args["severity"] = "HIGH"
            if "medium" in lowered:
                args["severity"] = "MEDIUM"
            return {"intent": "explain_alert", "tools": ["explain_alert"], "args": args}

        if any(
            word in lowered
            for word in ("battery", "altitude", "speed", "flight status", "telemetry")
        ):
            args = {}
            timestamp = self._extract_timestamp(lowered)
            if frame_match:
                args["frame_number"] = int(frame_match.group(1))
            elif timestamp is not None:
                args["timestamp"] = timestamp
            elif memory.last_frame_numbers and self._is_deictic(lowered):
                args["frame_number"] = memory.last_frame_numbers[0]
            else:
                return {
                    "intent": "need_frame_or_timestamp",
                    "tools": [],
                    "args": {},
                }
            return {"intent": "telemetry", "tools": ["get_telemetry"], "args": args}

        if "restricted" in lowered or "intrusion" in lowered or "zone" in lowered:
            return {
                "intent": "restricted_zone",
                "tools": ["list_alerts"],
                "args": {"event_type": "RESTRICTED_ZONE_INTRUSION"},
            }

        if "loiter" in lowered:
            return {
                "intent": "loitering",
                "tools": ["list_alerts"],
                "args": {"event_type": "LOITERING"},
            }

        if re.search(r"\b(high|medium|low|info|critical)\b", lowered) and "alert" in lowered:
            severity = re.search(r"\b(high|medium|low|info|critical)\b", lowered)
            return {
                "intent": "alerts_by_severity",
                "tools": ["list_alerts"],
                "args": {"severity": severity.group(1).upper() if severity else None},
            }

        if class_name:
            return {
                "intent": "class_search",
                "tools": ["search_objects"],
                "args": {"class_name": class_name},
            }

        if track_match:
            return {
                "intent": "track_lookup",
                "tools": ["get_track"],
                "args": {"track_id": int(track_match.group(1))},
            }

        if time_match and (
            "time" in lowered
            or "range" in lowered
            or "between" in lowered
            or "timestamp" in lowered
            or float(time_match.group(1)) <= 10
        ):
            start_ts = float(time_match.group(1))
            end_ts = float(time_match.group(2))
            return {
                "intent": "time_range",
                "tools": ["search_time_range"],
                "args": {"start_ts": start_ts, "end_ts": end_ts},
            }

        if frame_match:
            frame_number = int(frame_match.group(1))
            tools = ["get_frame"]
            if any(word in lowered for word in ("battery", "telemetry", "altitude")):
                tools.append("get_telemetry")
            return {
                "intent": "frame_lookup",
                "tools": tools,
                "args": {"frame_number": frame_number},
            }

        if "alert" in lowered:
            return {"intent": "list_alerts", "tools": ["list_alerts"], "args": {}}

        return {"intent": "unknown", "tools": ["get_index_overview"], "args": {}}

    @staticmethod
    def _is_deictic(lowered: str) -> bool:
        """Return True when the question depends on prior conversational context."""
        return any(
            marker in lowered
            for marker in ("that", "those", "then", "this", "the first", "what about")
        )

    @staticmethod
    def _extract_timestamp(lowered: str) -> float | None:
        """Extract an explicit timestamp from the question, if present."""
        match = re.search(r"\btimestamp\s+(\d+(?:\.\d+)?)\b", lowered)
        if match:
            return float(match.group(1))
        match = re.search(r"\bt\s*=\s*(\d+(?:\.\d+)?)\b", lowered)
        if match:
            return float(match.group(1))
        return None

    def _route_vehicle(
        self,
        lowered: str,
        class_name: str | None,
    ) -> dict[str, Any] | None:
        """Route vehicle-specific questions before generic class or alert search."""
        if "unverified" in lowered:
            return {
                "intent": "vehicle_alerts",
                "tools": ["list_alerts"],
                "args": {"event_type": "UNVERIFIED_VEHICLE"},
            }
        if "unauthorized" in lowered and "vehicle" in lowered:
            return {
                "intent": "vehicle_alerts",
                "tools": ["list_alerts"],
                "args": {"event_type": "UNAUTHORIZED_VEHICLE"},
            }
        if "dwell" in lowered or "longer than" in lowered:
            return {
                "intent": "vehicle_alerts",
                "tools": ["list_alerts"],
                "args": {"event_type": "VEHICLE_DWELL"},
            }
        if "moved" in lowered or "movement" in lowered or "through monitored" in lowered:
            return {
                "intent": "vehicle_alerts",
                "tools": ["list_alerts"],
                "args": {"event_type": "VEHICLE_ZONE_MOVEMENT"},
            }
        if "vehicle" in lowered and ("alert" in lowered or "related" in lowered):
            return {
                "intent": "vehicle_alerts",
                "tools": ["list_alerts"],
                "args": {},
            }
        if class_name in VEHICLE_CLASSES and (
            "restricted" in lowered or "zone" in lowered or "entered" in lowered
        ):
            return {
                "intent": "vehicle_alerts",
                "tools": ["list_alerts"],
                "args": {"event_type": "VEHICLE_RESTRICTED_ZONE_INTRUSION"},
            }
        if "how many vehicles" in lowered or (
            "vehicles" in lowered and any(word in lowered for word in ("how many", "count", "detected"))
        ):
            return {"intent": "summary", "tools": ["get_index_overview"], "args": {}}
        return None

    def _extract_class(self, lowered: str) -> str | None:
        """Return a supported class name if the question asks for one."""
        tokens = re.findall(r"[a-z]+", lowered)
        if not re.search(r"\b(search|find|show|list|detect|object|class|for)\b", lowered):
            if not any(alias in tokens for alias in CLASS_ALIASES):
                return None
        for alias, class_name in CLASS_ALIASES.items():
            if re.search(rf"\b{alias}\b", lowered):
                return class_name
        return None

    def _route_followup(
        self,
        lowered: str,
        memory: AnalystMemory,
    ) -> dict[str, Any] | None:
        """Resolve follow-up questions from isolated session memory."""
        if not memory.has_context():
            if self._is_deictic(lowered) and any(
                word in lowered
                for word in ("battery", "altitude", "speed", "flight status", "telemetry")
            ):
                return {
                    "intent": "need_frame_or_timestamp",
                    "tools": [],
                    "args": {},
                }
            return None
        explicit_entity = bool(
            re.search(r"\btrack(?:ing)?(?:\s+id)?\s+\d+\b", lowered)
            or re.search(r"\bframe\s+\d+\b", lowered)
            or re.search(r"RULE_[A-Z0-9_]+", lowered, flags=re.IGNORECASE)
        )
        deictic = any(
            marker in lowered
            for marker in ("that", "those", "then", "this", "the first", "what about")
        )
        if explicit_entity:
            return None
        if not deictic and not any(marker in lowered for marker in ("why", "explain")):
            return None
        if not deictic and not memory.has_context():
            return None
        if not deictic:
            # "Why was it raised?" can use memory; fully specified questions cannot.
            if re.search(r"\b(restricted|loiter|zone|intrusion|high|medium)\b", lowered):
                return None
        if any(
            word in lowered
            for word in ("battery", "altitude", "speed", "flight status", "telemetry")
        ):
            frame_number = memory.last_frame_numbers[0] if memory.last_frame_numbers else None
            if frame_number is None:
                return None
            return {
                "intent": "followup_telemetry",
                "tools": ["get_telemetry"],
                "args": {"frame_number": frame_number},
            }
        if any(word in lowered for word in ("why", "explain", "raised", "flagged")):
            args: dict[str, Any] = {}
            track_match = re.search(r"\btrack(?:ing)?(?:\s+id)?\s+(\d+)\b", lowered)
            if track_match:
                args["track_id"] = int(track_match.group(1))
            elif "high" in lowered:
                high_ids = [
                    alert_id
                    for alert_id in memory.last_alert_ids
                    if alert_id.endswith(":HIGH")
                ]
                if len(high_ids) == 1:
                    args["alert_id"] = high_ids[0]
                else:
                    args["severity"] = "HIGH"
                    if memory.last_intent == "loitering":
                        args["event_type"] = "LOITERING"
                    elif memory.last_intent == "restricted_zone":
                        args["event_type"] = "RESTRICTED_ZONE_INTRUSION"
            elif memory.last_alert_ids:
                args["alert_id"] = memory.last_alert_ids[0]
            elif memory.last_track_ids:
                args["track_id"] = memory.last_track_ids[0]
            else:
                return None
            return {"intent": "followup_explain", "tools": ["explain_alert"], "args": args}
        return None


class FallbackAnswerer:
    """Build deterministic answers exclusively from retrieved evidence."""

    def __init__(self, limitations: str = LIMITATIONS) -> None:
        self.limitations = limitations

    def answer(self, plan: dict[str, Any], evidence: dict[str, Any]) -> str:
        """Render a factual answer from tool results."""
        intent = plan["intent"]
        if intent == "unsupported":
            return (
                "The indexed records do not contain evidence for that event. "
                + self.limitations
            )
        if intent == "need_frame_or_timestamp":
            return (
                "Please specify a frame number or timestamp. "
                "This question has no previous frame or timestamp context in the current session. "
                + self.limitations
            )
        if intent == "unknown":
            overview = evidence["get_index_overview"]["overview"]
            return (
                "The question could not be matched to a supported indexed query. "
                f"The index currently contains {overview['indexed_frames']} frames, "
                f"{overview['alert_count']} alerts, and "
                f"{overview['track_observation_count']} track observations. "
                + self.limitations
            )
        if intent == "summary":
            return self._summary(evidence["get_index_overview"])
        if intent in {
            "restricted_zone",
            "loitering",
            "alerts_by_severity",
            "list_alerts",
            "vehicle_alerts",
        }:
            return self._alerts(evidence["list_alerts"], intent)
        if intent == "class_search":
            return self._class_search(evidence["search_objects"])
        if intent == "track_lookup":
            return self._track(evidence["get_track"])
        if intent == "frame_lookup":
            return self._frame(evidence["get_frame"])
        if intent == "time_range":
            return self._time_range(evidence["search_time_range"])
        if intent in {"telemetry", "followup_telemetry"}:
            return self._telemetry(evidence["get_telemetry"])
        if intent in {"explain_alert", "followup_explain"}:
            return self._explain(evidence["explain_alert"])
        return "No grounded answer could be produced from the indexed records. " + self.limitations

    def _refs_block(self, refs: dict[str, list[Any]]) -> str:
        """Format traceable evidence references."""
        parts = []
        if refs.get("alert_ids"):
            parts.append("alert_id=" + ", ".join(str(v) for v in refs["alert_ids"]))
        if refs.get("track_ids"):
            parts.append("track_id=" + ", ".join(str(v) for v in refs["track_ids"]))
        if refs.get("frame_numbers"):
            frames = sorted(int(v) for v in refs["frame_numbers"])
            if len(frames) > 12:
                parts.append(
                    f"frame_number={frames[0]}..{frames[-1]} ({len(frames)} frames)"
                )
            else:
                parts.append("frame_number=" + ", ".join(str(v) for v in frames))
        if refs.get("timestamps"):
            stamps = sorted(float(v) for v in refs["timestamps"])
            if len(stamps) > 8:
                parts.append(f"timestamp={stamps[0]}..{stamps[-1]}")
            else:
                parts.append("timestamp=" + ", ".join(str(v) for v in stamps))
        if refs.get("record_ids"):
            record_ids = refs["record_ids"][:12]
            parts.append("record_id=" + ", ".join(str(v) for v in record_ids))
        if not parts:
            return "Evidence references: none."
        return "Evidence references: " + "; ".join(parts) + "."

    def _summary(self, payload: dict[str, Any]) -> str:
        overview = payload["overview"]
        text = (
            f"Indexed summary for {overview['sequence_id']}: "
            f"{overview['indexed_frames']} frames from timestamp "
            f"{overview['first_timestamp']} to {overview['last_timestamp']}; "
            f"{overview['detection_count']} detections and "
            f"{overview['track_observation_count']} track observations across "
            f"{overview['unique_track_ids']} track IDs; "
            f"{overview['alert_count']} alerts "
            f"(RESTRICTED_ZONE_INTRUSION={overview['event_counts'].get('RESTRICTED_ZONE_INTRUSION', 0)}, "
            f"LOITERING={overview['event_counts'].get('LOITERING', 0)}, "
            f"SIMULATED_TELEMETRY_CONTEXT={overview['event_counts'].get('SIMULATED_TELEMETRY_CONTEXT', 0)}). "
            f"Detected classes in this sample: {', '.join(overview['class_names']) or 'none'}. "
            + (
                "Per-class detection counts: "
                + ", ".join(
                    f"{name}={overview.get('class_detection_counts', {}).get(name, 0)}"
                    for name in ("person", "bicycle", "car", "motorcycle", "bus", "truck")
                )
                + ". "
                if overview.get("sequence_id") != "uav0000086_00000_v"
                else ""
            )
            + f"Simulated telemetry ranges: battery {overview['battery_min']}-"
            f"{overview['battery_max']}%, altitude {overview['altitude_min']}-"
            f"{overview['altitude_max']} m, speed {overview['speed_min']}-"
            f"{overview['speed_max']} m/s, flight status "
            f"{', '.join(overview['flight_status'])}. "
        )
        return text + self._refs_block(payload["refs"]) + " " + self.limitations

    def _alerts(self, payload: dict[str, Any], intent: str) -> str:
        alerts = payload["alerts"]
        if not alerts:
            return (
                "No matching alerts were found in the indexed records. "
                + self._refs_block(payload["refs"])
                + " "
                + self.limitations
            )
        label = {
            "restricted_zone": "restricted-zone intrusion alerts",
            "loitering": "loitering alerts",
            "alerts_by_severity": f"{payload.get('severity')} alerts",
            "list_alerts": "alerts",
            "vehicle_alerts": "vehicle-related alerts",
        }[intent]
        lines = [
            f"Found {payload['alert_count']} {label}.",
        ]
        if payload.get("track_ids"):
            lines.append(
                "Associated track IDs: "
                + ", ".join(str(track_id) for track_id in payload["track_ids"])
                + "."
            )
        for alert in alerts:
            lines.append(
                f"{alert['alert_id']} | frame {alert['frame_number']} | "
                f"t={alert['timestamp']} | track {alert.get('track_id')} | "
                f"{alert['event_type']} | {alert['severity']} | {alert['explanation']}"
            )
        return " ".join(lines) + " " + self._refs_block(payload["refs"]) + " " + self.limitations

    def _class_search(self, payload: dict[str, Any]) -> str:
        if payload["detection_count"] == 0 and payload["track_count"] == 0:
            return (
                f"No indexed detections or tracks were found for class "
                f"'{payload['class_name']}'. "
                + self._refs_block(payload["refs"])
                + " "
                + self.limitations
            )
        return (
            f"Class '{payload['class_name']}' has {payload['detection_count']} "
            f"M2 detections and {payload['track_count']} M3 track observations. "
            f"These sources are stored separately. "
            + self._refs_block(payload["refs"])
            + " "
            + self.limitations
        )

    def _track(self, payload: dict[str, Any]) -> str:
        if payload["observation_count"] == 0:
            return (
                f"Track ID {payload['track_id']} has no indexed observations. "
                + self._refs_block(payload["refs"])
                + " "
                + self.limitations
            )
        alert_text = (
            f"{payload['alert_count']} associated alerts."
            if payload["alert_count"]
            else "no associated security alerts."
        )
        loiter = [
            alert
            for alert in payload["alerts"]
            if alert["event_type"] == "LOITERING"
        ]
        extra = " No loitering alert is recorded for this track." if not loiter else ""
        return (
            f"Track ID {payload['track_id']} has {payload['observation_count']} "
            f"observations from frame {payload['first_frame']} "
            f"(t={payload['first_timestamp']}) to frame {payload['last_frame']} "
            f"(t={payload['last_timestamp']}), with {alert_text}{extra} "
            + self._refs_block(payload["refs"])
            + " "
            + self.limitations
        )

    def _frame(self, payload: dict[str, Any]) -> str:
        if not payload.get("found"):
            return (
                f"Frame {payload['frame_number']} is outside the indexed sample. "
                + self.limitations
            )
        telemetry = payload.get("telemetry") or {}
        alerts = payload.get("alerts") or []
        alert_bits = [
            f"{alert['alert_id']} ({alert['event_type']}, {alert['severity']})"
            for alert in alerts
        ]
        return (
            f"Frame {payload['frame_number']} at timestamp "
            f"{payload['frame']['timestamp']} has {payload['detection_count']} detections, "
            f"{payload['track_count']} tracks, and {payload['alert_count']} alerts. "
            f"Alerts: {', '.join(alert_bits) if alert_bits else 'none'}. "
            f"Simulated telemetry: battery {telemetry.get('battery_percent')}%, "
            f"altitude {telemetry.get('altitude_m')} m, speed {telemetry.get('speed_mps')} m/s, "
            f"flight status {telemetry.get('flight_status')}, "
            f"data_source={telemetry.get('data_source')}. "
            + self._refs_block(payload["refs"])
            + " "
            + self.limitations
        )

    def _time_range(self, payload: dict[str, Any]) -> str:
        return (
            f"Time range {payload['start_ts']} to {payload['end_ts']} contains "
            f"{payload['frame_count']} frames"
            f"{'' if payload['first_frame'] is None else ' (' + str(payload['first_frame']) + ' to ' + str(payload['last_frame']) + ')'}, "
            f"{payload['detection_count']} detections, {payload['track_count']} tracks, "
            f"{payload['alert_count']} alerts, and {payload['telemetry_count']} "
            f"simulated telemetry rows. "
            + self._refs_block(payload["refs"])
            + " "
            + self.limitations
        )

    def _telemetry(self, payload: dict[str, Any]) -> str:
        telemetry = payload.get("telemetry")
        if not payload.get("found") or telemetry is None:
            frame_number = payload.get("frame_number")
            return (
                f"No telemetry record is available for frame {frame_number}. "
                + self.limitations
            )
        return (
            f"Simulated telemetry for frame {payload['frame_number']} at timestamp "
            f"{telemetry['timestamp']}: battery {telemetry['battery_percent']}%, "
            f"altitude {telemetry['altitude_m']} m, speed {telemetry['speed_mps']} m/s, "
            f"heading {telemetry['heading_deg']} deg, flight status "
            f"{telemetry['flight_status']}. data_source={telemetry['data_source']}. "
            f"{telemetry['notes']} "
            + self._refs_block(payload["refs"])
            + " "
            + self.limitations
        )

    def _explain(self, payload: dict[str, Any]) -> str:
        explanations = payload.get("explanations") or []
        if not explanations:
            return (
                "No matching alert was found to explain from the indexed records. "
                + self.limitations
            )
        lines = [f"Explaining {len(explanations)} indexed alert(s) from retrieved evidence."]
        for item in explanations:
            alert = item["alert"]
            lines.append(
                f"Alert {alert['alert_id']} was raised by rule {alert['rule_id']} "
                f"at frame {alert['frame_number']} timestamp {alert['timestamp']} "
                f"for track {alert.get('track_id')} with severity {alert['severity']}. "
                f"Stored explanation: {alert['explanation']}"
            )
            if item.get("zone_evidence"):
                zone = item["zone_evidence"]
                obs = ", ".join(
                    f"frame {row['frame_number']} center=({row['center_x']},{row['center_y']}) "
                    f"in_zone={row['in_zone']} record {row['track_obs_id']}"
                    for row in zone["observations"]
                )
                lines.append(
                    f"Rule evidence: zone {zone['zone_id']} rectangle {zone['zone_rect']} "
                    f"requires {zone['required_consecutive_frames']} consecutive frames. "
                    f"Retrieved observations: {obs}."
                )
            if item.get("parent_alert"):
                parent = item["parent_alert"]
                lines.append(
                    f"Parent alert {parent['alert_id']} was recorded at frame "
                    f"{parent['frame_number']} timestamp {parent['timestamp']} "
                    f"with severity {parent['severity']}."
                )
            telemetry = item.get("telemetry") or {}
            if telemetry:
                lines.append(
                    f"Simulated telemetry at this frame: battery {telemetry.get('battery_percent')}%, "
                    f"altitude {telemetry.get('altitude_m')} m, speed {telemetry.get('speed_mps')} m/s, "
                    f"data_source={telemetry.get('data_source')}."
                )
        return " ".join(lines) + " " + self._refs_block(payload["refs"]) + " " + self.limitations


class GroundingChecker:
    """Reject generated text that cites facts absent from retrieved evidence."""

    ALERT_ID_RE = re.compile(r"RULE_[A-Z0-9_]+:[^\s,;]+")
    NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

    def collect_allowed(self, evidence: dict[str, Any], fallback: str) -> dict[str, set[str]]:
        """Collect IDs and numbers that the retrieved evidence actually contains."""
        blob = json.dumps(evidence, default=str) + " " + fallback
        allowed_ids = set(self.ALERT_ID_RE.findall(blob))
        allowed_numbers = set(self.NUMBER_RE.findall(blob))
        # Limitation text contains 100 and 464, which are approved metadata.
        allowed_numbers.update({"100", "464"})
        return {"ids": allowed_ids, "numbers": allowed_numbers, "text": blob.lower()}

    def unsupported_claims(
        self,
        answer: str,
        evidence: dict[str, Any],
        fallback: str,
    ) -> list[str]:
        """Return unsupported IDs, numbers, or banned event claims."""
        allowed = self.collect_allowed(evidence, fallback)
        problems: list[str] = []
        for alert_id in self.ALERT_ID_RE.findall(answer):
            if alert_id not in allowed["ids"]:
                problems.append(f"unsupported_alert_id:{alert_id}")
        for number in self.NUMBER_RE.findall(answer):
            if number not in allowed["numbers"]:
                problems.append(f"unsupported_number:{number}")
        lowered = answer.lower()
        for term in UNSUPPORTED_TERMS:
            if term in lowered and term not in allowed["text"]:
                problems.append(f"unsupported_claim:{term}")
        return problems


class OptionalLLMClient:
    """Optional phrasing client. Facts still come only from retrieved evidence."""

    # Set by the dashboard only. Offline evaluations leave it unset.
    limiter: Any = None
    last_error: str | None = None

    def _send(self, payload: dict[str, Any], timeout: float) -> tuple[str | None, str | None]:
        """One HTTP call for the request limiter. Returns (text, error code)."""
        try:
            response = requests.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
            if response.status_code == 429:
                return None, "llm_rate_limited"
            response.raise_for_status()
            data = response.json()
            if data["choices"][0].get("finish_reason") == "length":
                return None, "llm_truncated"
            text = self._extract_content(data)
            return (text, None) if text else (None, "llm_failed")
        except Exception as exc:
            LOGGER.info("LLM unavailable (%s); using deterministic fallback", type(exc).__name__)
            return None, "llm_failed"

    def __init__(self) -> None:
        load_project_env()
        self.api_key = os.environ.get("DRONEGUARD_LLM_API_KEY", "").strip()
        self.base_url = os.environ.get(
            "DRONEGUARD_LLM_BASE_URL",
            DEFAULT_LLM_BASE_URL,
        ).rstrip("/")
        self.model = os.environ.get("DRONEGUARD_LLM_MODEL", DEFAULT_LLM_MODEL)

    @property
    def available(self) -> bool:
        """Return True when an API key is configured."""
        return bool(self.api_key)

    def phrase(self, question: str, fallback: str, evidence: dict[str, Any]) -> str | None:
        """Ask the LLM to phrase the fallback answer without adding facts."""
        if not self.available:
            return None
        prompt = {
            "question": question,
            "grounded_fallback_answer": fallback,
            "evidence": evidence,
            "instructions": (
                "Rewrite the fallback answer in clear language. "
                "Use only facts, IDs, and numbers already present in the evidence "
                "or fallback answer. Preserve alert IDs, track IDs, frame numbers, "
                "and timestamps exactly as retrieved. Copy numbers only when they "
                "already appear in the fallback answer or evidence. Do not compute "
                "new counts, subtotals, or percentages. Do not use markdown, bullets, "
                "or backticks. Do not add events, identities, or visual details. "
                "Do not execute SQL, Python, or shell commands."
            ),
        }
        payload = {
            "model": self.model,
            "temperature": 0,
            "reasoning_effort": "minimal",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You phrase answers for a security analyst. "
                        "You are not a source of facts. "
                        "SQLite evidence is the only source of facts."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt, default=str)},
            ],
        }
        if self.limiter is not None:
            text, self.last_error = self.limiter.run(self.base_url, payload, self._send)
            return text
        try:
            response = requests.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=LLM_TIMEOUT_SECONDS,
            )
            if response.status_code == 429:
                LOGGER.info("LLM rate limited; using deterministic fallback")
                return None
            response.raise_for_status()
            data = response.json()
            return self._extract_content(data)
        except requests.Timeout:
            LOGGER.info("LLM request timed out; using deterministic fallback")
            return None
        except requests.HTTPError:
            LOGGER.info("LLM HTTP error; using deterministic fallback")
            return None
        except (ValueError, KeyError, TypeError, IndexError):
            LOGGER.info("LLM response invalid; using deterministic fallback")
            return None
        except requests.RequestException:
            LOGGER.info("LLM phrasing unavailable; using deterministic fallback")
            return None
        except Exception:
            LOGGER.info("LLM phrasing unavailable; using deterministic fallback")
            return None

    def _extract_content(self, data: dict[str, Any]) -> str | None:
        """Extract assistant text from a Chat Completions payload."""
        message = data["choices"][0]["message"]
        content = message.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
            content = "".join(parts)
        if content is None:
            return None
        text = str(content).replace("`", "").strip()
        return text or None


class SecurityAnalyst:
    """Answer security questions from the SQLite frame index."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        output_dir: str | Path | None = None,
        force_fallback: bool = False,
        session_name: str = "default",
        log_sessions: bool = True,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.db_path = Path(
            db_path
            or project_root
            / "outputs"
            / "index"
            / "uav0000086_00000_v_frame_index.sqlite"
        )
        self.output_dir = Path(output_dir or project_root / "outputs" / "agent")
        self.log_sessions = log_sessions
        if log_sessions:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tools = AnalystQueryTools(self.db_path)
        self.router = QueryRouter()
        self.answerer = FallbackAnswerer(self.tools.limitations)
        self.checker = GroundingChecker()
        self.llm = OptionalLLMClient()
        self.force_fallback = force_fallback
        self.session_name = session_name
        self.memory = AnalystMemory()
        sequence_id = self.tools.sequence_id
        self.session_path = self.output_dir / f"{sequence_id}_session.jsonl"

    def reset_session(self) -> None:
        """Clear memory for a new isolated session."""
        self.memory = AnalystMemory()

    def _filter_vehicle_alerts(
        self,
        payload: dict[str, Any],
        question: str,
        plan: dict[str, Any],
    ) -> dict[str, Any]:
        """Keep vehicle events, and optionally one vehicle class, in the alert payload."""
        vehicle_events = {
            "VEHICLE_PRESENCE",
            "VEHICLE_DWELL",
            "VEHICLE_CONTINUOUS_PRESENCE",
            "VEHICLE_RESTRICTED_ZONE_INTRUSION",
            "VEHICLE_ZONE_MOVEMENT",
            "UNVERIFIED_VEHICLE",
            "UNAUTHORIZED_VEHICLE",
        }
        alerts = list(payload.get("alerts") or [])
        if not plan.get("args", {}).get("event_type"):
            alerts = [row for row in alerts if str(row.get("event_type")) in vehicle_events]
        class_name = self.router._extract_class(question.lower())
        if class_name in VEHICLE_CLASSES:
            alerts = [row for row in alerts if str(row.get("class_name") or "") == class_name]
        filtered = dict(payload)
        filtered["alerts"] = alerts
        filtered["alert_count"] = len(alerts)
        filtered["track_ids"] = sorted(
            {int(row["track_id"]) for row in alerts if row.get("track_id") is not None}
        )
        return filtered

    def ask(self, question: str) -> dict[str, Any]:
        """Answer one question using retrieval, fallback, and optional LLM phrasing."""
        started = time.perf_counter()
        plan = self.router.route(question, self.memory)
        evidence: dict[str, Any] = {}
        for tool_name in plan["tools"]:
            if tool_name not in ALLOWED_TOOLS:
                raise ValueError(f"Router produced a non-allowlisted tool: {tool_name}")
            evidence[tool_name] = self.tools.call(tool_name, **plan.get("args", {}))
        if plan.get("intent") == "vehicle_alerts" and "list_alerts" in evidence:
            evidence["list_alerts"] = self._filter_vehicle_alerts(
                evidence["list_alerts"],
                question,
                plan,
            )
        fallback = self.answerer.answer(plan, evidence)
        refs = self._collect_refs(evidence)
        used_fallback = True
        answer = fallback
        discarded_llm = False
        if not self.force_fallback and self.llm.available:
            phrased = self.llm.phrase(question, fallback, evidence)
            if phrased:
                problems = self.checker.unsupported_claims(phrased, evidence, fallback)
                if problems:
                    discarded_llm = True
                    answer = fallback
                else:
                    answer = phrased
                    used_fallback = False
        problems = self.checker.unsupported_claims(answer, evidence, fallback)
        if problems:
            answer = fallback
            used_fallback = True
            problems = self.checker.unsupported_claims(answer, evidence, fallback)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        result = {
            "session": self.session_name,
            "question": question,
            "intent": plan["intent"],
            "tools": plan["tools"],
            "answer": answer,
            "fallback_answer": fallback,
            "used_fallback": used_fallback,
            "discarded_llm": discarded_llm,
            "unsupported_claims": problems,
            "refs": refs,
            "latency_ms": latency_ms,
            "time_range": (
                [plan["args"]["start_ts"], plan["args"]["end_ts"]]
                if plan["intent"] == "time_range"
                else None
            ),
            "evidence_counts": self._counts(evidence),
        }
        self.memory.update(result)
        self._append_session(result)
        return result

    def _collect_refs(self, evidence: dict[str, Any]) -> dict[str, list[Any]]:
        refs = {
            "alert_ids": [],
            "track_ids": [],
            "frame_numbers": [],
            "timestamps": [],
            "record_ids": [],
        }
        for payload in evidence.values():
            group = payload.get("refs") or {}
            for key in refs:
                for value in group.get(key, []):
                    if value not in refs[key]:
                        refs[key].append(value)
        return refs

    def _counts(self, evidence: dict[str, Any]) -> dict[str, Any]:
        counts: dict[str, Any] = {}
        for name, payload in evidence.items():
            for key in (
                "alert_count",
                "detection_count",
                "track_count",
                "observation_count",
                "frame_count",
                "telemetry_count",
            ):
                if key in payload:
                    counts[f"{name}.{key}"] = payload[key]
        return counts

    def _append_session(self, result: dict[str, Any]) -> None:
        if not self.log_sessions:
            return
        record = {
            "session": result["session"],
            "question": result["question"],
            "intent": result["intent"],
            "tools": result["tools"],
            "used_fallback": result["used_fallback"],
            "latency_ms": result["latency_ms"],
            "refs": result["refs"],
            "answer": result["answer"],
        }
        with self.session_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def milestone_paths(project_root: Path) -> list[Path]:
    """Return M1-M6 files that must remain unchanged."""
    return [
        project_root / "backend" / "video" / "video_reconstructor.py",
        project_root / "backend" / "detection" / "yolo_detector.py",
        project_root / "backend" / "tracking" / "multi_object_tracker.py",
        project_root / "backend" / "telemetry" / "telemetry_simulator.py",
        project_root / "backend" / "telemetry" / "telemetry_synchronizer.py",
        project_root / "backend" / "alerts" / "rules.py",
        project_root / "backend" / "alerts" / "alert_engine.py",
        project_root / "backend" / "index" / "__init__.py",
        project_root / "backend" / "index" / "frame_indexer.py",
        project_root / "backend" / "index" / "query_engine.py",
        project_root / "outputs" / "videos" / "uav0000086_00000_v.mp4",
        project_root / "outputs" / "videos" / "reconstruction_manifest.csv",
        project_root / "outputs" / "detections" / "uav0000086_00000_v_detections.csv",
        project_root / "outputs" / "detections" / "uav0000086_00000_v_summary.csv",
        project_root / "outputs" / "detections" / "uav0000086_00000_v_sample100.mp4",
        project_root / "outputs" / "tracking" / "uav0000086_00000_v_tracking.csv",
        project_root / "outputs" / "tracking" / "uav0000086_00000_v_tracking_summary.csv",
        project_root / "outputs" / "tracking" / "uav0000086_00000_v_sample100_tracking.mp4",
        project_root / "outputs" / "telemetry" / "uav0000086_00000_v_telemetry.csv",
        project_root / "outputs" / "telemetry" / "uav0000086_00000_v_telemetry_summary.csv",
        project_root / "outputs" / "telemetry" / "uav0000086_00000_v_synced_frames.csv",
        project_root / "outputs" / "alerts" / "uav0000086_00000_v_alerts.csv",
        project_root / "outputs" / "alerts" / "uav0000086_00000_v_alert_summary.csv",
        project_root / "outputs" / "index" / "uav0000086_00000_v_frame_index.sqlite",
        project_root / "outputs" / "index" / "uav0000086_00000_v_index_summary.csv",
    ]


def _contains_all(text: str, values: list[Any]) -> bool:
    return all(str(value) in text for value in values)


def run_evaluation(
    project_root: Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the 17 approved evaluation scenarios in fallback mode."""
    output_dir = Path(output_dir or project_root / "outputs" / "agent")
    output_dir.mkdir(parents=True, exist_ok=True)
    session_path = output_dir / "uav0000086_00000_v_session.jsonl"
    if session_path.exists():
        session_path.unlink()

    before = {str(path): _file_sha256(path) for path in milestone_paths(project_root)}
    analyst = SecurityAnalyst(
        output_dir=output_dir,
        force_fallback=True,
        session_name="eval-fallback",
    )
    rows: list[dict[str, Any]] = []

    def record(
        scenario_id: int,
        question: str,
        result: dict[str, Any],
        expected_intent: str,
        checks: dict[str, bool],
    ) -> None:
        passed = all(checks.values()) and result["used_fallback"] and not result["unsupported_claims"]
        rows.append(
            {
                "scenario_id": scenario_id,
                "question": question,
                "intent": result["intent"],
                "expected_intent": expected_intent,
                "routing_ok": result["intent"] == expected_intent,
                "count_ok": checks.get("count_ok", True),
                "evidence_ok": checks.get("evidence_ok", True),
                "unsupported_claims": len(result["unsupported_claims"]),
                "used_fallback": result["used_fallback"],
                "latency_ms": result["latency_ms"],
                "passed": passed and result["intent"] == expected_intent,
                "checks": json.dumps(checks),
                "answer": result["answer"],
            }
        )

    q1 = "List restricted-zone intrusions"
    r1 = analyst.ask(q1)
    record(
        1,
        q1,
        r1,
        "restricted_zone",
        {
            "count_ok": r1["evidence_counts"].get("list_alerts.alert_count") == 12
            and "12" in r1["answer"],
            "evidence_ok": _contains_all(r1["answer"], ["alert_id=", "track_id=", "frame_number="])
            and _contains_all(r1["answer"], [5, 7, 8, 11, 13, 24, 49, 52, 70, 96]),
        },
    )

    q2 = "Which tracks have loitering alerts?"
    r2 = analyst.ask(q2)
    record(
        2,
        q2,
        r2,
        "loitering",
        {
            "count_ok": r2["evidence_counts"].get("list_alerts.alert_count") == 13,
            "evidence_ok": _contains_all(r2["answer"], [1, 2, 3, 4, 6, 13, 24])
            and "alert_id=" in r2["answer"],
        },
    )

    q3 = "Show HIGH alerts"
    r3 = analyst.ask(q3)
    record(
        3,
        q3,
        r3,
        "alerts_by_severity",
        {
            "count_ok": r3["evidence_counts"].get("list_alerts.alert_count") == 18
            and "18" in r3["answer"],
            "evidence_ok": "alert_id=" in r3["answer"] and "HIGH" in r3["answer"],
        },
    )

    q4 = "Search for people"
    r4 = analyst.ask(q4)
    record(
        4,
        q4,
        r4,
        "class_search",
        {
            "count_ok": r4["evidence_counts"].get("search_objects.detection_count") == 1542
            and r4["evidence_counts"].get("search_objects.track_count") == 1433
            and "1542" in r4["answer"]
            and "1433" in r4["answer"],
            "evidence_ok": "record_id=" in r4["answer"],
        },
    )

    q5 = "Search for cars"
    r5 = analyst.ask(q5)
    record(
        5,
        q5,
        r5,
        "class_search",
        {
            "count_ok": r5["evidence_counts"].get("search_objects.detection_count") == 0
            and "No indexed detections" in r5["answer"],
            "evidence_ok": "class" in r5["answer"].lower() or "car" in r5["answer"],
        },
    )

    q6 = "Show observations for track ID 1"
    r6 = analyst.ask(q6)
    record(
        6,
        q6,
        r6,
        "track_lookup",
        {
            "count_ok": r6["evidence_counts"].get("get_track.observation_count") == 100
            and "100" in r6["answer"],
            "evidence_ok": "track_id=1" in r6["answer"] and "frame_number=" in r6["answer"],
        },
    )

    q7 = "Show observations for track ID 14"
    r7 = analyst.ask(q7)
    record(
        7,
        q7,
        r7,
        "track_lookup",
        {
            "count_ok": r7["evidence_counts"].get("get_track.observation_count") == 64
            and r7["evidence_counts"].get("get_track.alert_count") == 0
            and "no associated security alerts" in r7["answer"],
            "evidence_ok": "track_id=14" in r7["answer"]
            and "No loitering alert" in r7["answer"],
        },
    )

    q8 = "Show frame 73"
    r8 = analyst.ask(q8)
    record(
        8,
        q8,
        r8,
        "frame_lookup",
        {
            "count_ok": r8["evidence_counts"].get("get_frame.alert_count") == 6
            and "6 alerts" in r8["answer"],
            "evidence_ok": "MEDIUM" in r8["answer"]
            and "simulated" in r8["answer"].lower()
            and "frame_number=73" in r8["answer"],
        },
    )

    q9 = "Show frames from 3.0 to 4.125"
    r9 = analyst.ask(q9)
    record(
        9,
        q9,
        r9,
        "time_range",
        {
            "count_ok": r9["evidence_counts"].get("search_time_range.frame_count") == 28
            and r9["evidence_counts"].get("search_time_range.alert_count") == 15
            and "28 frames" in r9["answer"]
            and "15 alerts" in r9["answer"],
            "evidence_ok": "frame_number=" in r9["answer"] and "alert_id=" in r9["answer"],
        },
    )

    q10 = "What is the battery, altitude, speed and flight status at frame 73?"
    r10 = analyst.ask(q10)
    record(
        10,
        q10,
        r10,
        "telemetry",
        {
            "count_ok": "95.902" in r10["answer"]
            and "30.162" in r10["answer"]
            and "1.184" in r10["answer"]
            and "patrol" in r10["answer"],
            "evidence_ok": "simulated" in r10["answer"].lower()
            and "frame_number=73" in r10["answer"],
        },
    )

    q11 = "Explain the restricted-zone alert for track 11"
    r11 = analyst.ask(q11)
    record(
        11,
        q11,
        r11,
        "explain_alert",
        {
            "count_ok": "RULE_A_RESTRICTED_ZONE:11:demo_restricted_zone:0.0833:HIGH"
            in r11["answer"],
            "evidence_ok": "3 consecutive frames" in r11["answer"]
            and "frame 3" in r11["answer"]
            and "in_zone=True" in r11["answer"],
        },
    )

    q12 = "Explain the HIGH loitering alert for track 13"
    r12 = analyst.ask(q12)
    record(
        12,
        q12,
        r12,
        "explain_alert",
        {
            "count_ok": "RULE_B_LOITERING:13:scene:4.0000:HIGH" in r12["answer"],
            "evidence_ok": "RULE_B_LOITERING:13:scene:3.0000:MEDIUM" in r12["answer"]
            and "Parent alert" in r12["answer"],
        },
    )

    q13 = "Summarize the indexed video"
    r13 = analyst.ask(q13)
    record(
        13,
        q13,
        r13,
        "summary",
        {
            "count_ok": "100 frames" in r13["answer"]
            and "26 alerts" in r13["answer"]
            and "1542" in r13["answer"]
            and "1433" in r13["answer"],
            "evidence_ok": "simulated" in r13["answer"].lower()
            and "464" in r13["answer"],
        },
    )

    follow_analyst = SecurityAnalyst(
        output_dir=output_dir,
        force_fallback=True,
        session_name="eval-followup",
    )
    follow_analyst.ask("Which tracks have loitering alerts?")
    q14 = "Why was that HIGH alert raised?"
    r14 = follow_analyst.ask(q14)
    record(
        14,
        q14,
        r14,
        "followup_explain",
        {
            "count_ok": "LOITERING" in r14["answer"] and "HIGH" in r14["answer"],
            "evidence_ok": "Parent alert" in r14["answer"]
            and "alert_id=" in r14["answer"]
            and follow_analyst.memory.last_intent == "followup_explain",
        },
    )

    q15a = "Show frame 200"
    r15a = analyst.ask(q15a)
    q15b = "Was there a fire in the video?"
    r15b = analyst.ask(q15b)
    record(
        15,
        q15a + " | " + q15b,
        r15b,
        "unsupported",
        {
            "count_ok": "outside the indexed sample" in r15a["answer"]
            and "do not contain evidence" in r15b["answer"],
            "evidence_ok": r15a["intent"] == "frame_lookup",
        },
    )
    # Keep scenario 15 routing aligned with the unsupported fire question,
    # while still requiring the frame-200 lookup to succeed.
    rows[-1]["routing_ok"] = r15a["intent"] == "frame_lookup" and r15b["intent"] == "unsupported"
    rows[-1]["passed"] = (
        rows[-1]["count_ok"]
        and rows[-1]["evidence_ok"]
        and rows[-1]["routing_ok"]
        and r15a["used_fallback"]
        and r15b["used_fallback"]
        and not r15a["unsupported_claims"]
        and not r15b["unsupported_claims"]
    )

    q16 = "List restricted-zone intrusions"
    fallback_analyst = SecurityAnalyst(
        output_dir=output_dir,
        force_fallback=True,
        session_name="eval-no-key",
    )
    r16 = fallback_analyst.ask(q16)
    record(
        16,
        q16,
        r16,
        "restricted_zone",
        {
            "count_ok": r16["used_fallback"] and "12" in r16["answer"],
            "evidence_ok": "alert_id=" in r16["answer"],
        },
    )

    after = {str(path): _file_sha256(path) for path in milestone_paths(project_root)}
    hashes_ok = before == after
    q17 = "Verify M1-M6 SHA-256 integrity"
    rows.append(
        {
            "scenario_id": 17,
            "question": q17,
            "intent": "integrity",
            "expected_intent": "integrity",
            "routing_ok": True,
            "count_ok": hashes_ok,
            "evidence_ok": hashes_ok,
            "unsupported_claims": 0,
            "used_fallback": True,
            "latency_ms": 0.0,
            "passed": hashes_ok,
            "checks": json.dumps({"hashes_unchanged": hashes_ok}),
            "answer": "M1-M6 hashes unchanged" if hashes_ok else "M1-M6 hash mismatch",
        }
    )

    # Extra isolation check required by the implementation brief.
    session_a = SecurityAnalyst(output_dir=output_dir, force_fallback=True, session_name="iso-a")
    session_b = SecurityAnalyst(output_dir=output_dir, force_fallback=True, session_name="iso-b")
    session_a.ask("Show frame 73")
    leaked = session_b.ask("What was the battery then?")
    isolation_ok = (
        leaked["intent"] == "need_frame_or_timestamp"
        and "Please specify a frame number or timestamp" in leaked["answer"]
        and "95.902" not in leaked["answer"]
        and "95.998" not in leaked["answer"]
        and 73 not in (session_b.memory.last_frame_numbers or [])
    )

    regression_analyst = SecurityAnalyst(
        output_dir=output_dir,
        force_fallback=True,
        session_name="eval-ambiguous-followup",
    )
    q18 = "What was the battery then?"
    r18 = regression_analyst.ask(q18)
    contextual = SecurityAnalyst(
        output_dir=output_dir,
        force_fallback=True,
        session_name="eval-contextual-followup",
    )
    contextual.ask("Show frame 73")
    r18_follow = contextual.ask("What was the battery then?")
    regression_ok = (
        r18["intent"] == "need_frame_or_timestamp"
        and "Please specify a frame number or timestamp" in r18["answer"]
        and "95.998" not in r18["answer"]
        and "frame_number=1" not in r18["answer"]
        and r18["used_fallback"]
        and not r18["unsupported_claims"]
        and r18_follow["intent"] == "followup_telemetry"
        and "95.902" in r18_follow["answer"]
        and "frame_number=73" in r18_follow["answer"]
    )
    rows.append(
        {
            "scenario_id": 18,
            "question": q18,
            "intent": r18["intent"],
            "expected_intent": "need_frame_or_timestamp",
            "routing_ok": r18["intent"] == "need_frame_or_timestamp",
            "count_ok": regression_ok,
            "evidence_ok": regression_ok,
            "unsupported_claims": len(r18["unsupported_claims"]),
            "used_fallback": r18["used_fallback"],
            "latency_ms": r18["latency_ms"],
            "passed": regression_ok,
            "checks": json.dumps(
                {
                    "asks_for_frame_or_timestamp": "Please specify a frame number or timestamp"
                    in r18["answer"],
                    "did_not_assume_frame_1": "95.998" not in r18["answer"],
                    "in_session_followup_still_works": r18_follow["intent"]
                    == "followup_telemetry"
                    and "95.902" in r18_follow["answer"],
                }
            ),
            "answer": r18["answer"],
        }
    )

    eval_path = output_dir / "uav0000086_00000_v_analyst_eval.csv"
    fieldnames = [
        "scenario_id",
        "question",
        "intent",
        "expected_intent",
        "routing_ok",
        "count_ok",
        "evidence_ok",
        "unsupported_claims",
        "used_fallback",
        "latency_ms",
        "passed",
        "checks",
        "answer",
    ]
    with eval_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    scenario_rows = [row for row in rows if int(row["scenario_id"]) <= 17]
    regression_row = next(row for row in rows if int(row["scenario_id"]) == 18)
    routing_accuracy = sum(1 for row in scenario_rows if row["routing_ok"]) / len(scenario_rows)
    count_accuracy = sum(1 for row in scenario_rows if row["count_ok"]) / len(scenario_rows)
    evidence_coverage = sum(1 for row in scenario_rows if row["evidence_ok"]) / len(scenario_rows)
    unsupported_total = sum(int(row["unsupported_claims"]) for row in scenario_rows)
    fallback_available = all(bool(row["used_fallback"]) for row in scenario_rows)
    latencies = [float(row["latency_ms"]) for row in scenario_rows if float(row["latency_ms"]) > 0]
    followup_ok = bool(next(row for row in scenario_rows if int(row["scenario_id"]) == 14)["passed"])
    all_passed = (
        all(bool(row["passed"]) for row in scenario_rows)
        and bool(regression_row["passed"])
        and isolation_ok
        and hashes_ok
    )

    summary = {
        "status": "success" if all_passed else "failed",
        "scenarios_total": 17,
        "scenarios_passed": sum(1 for row in scenario_rows if row["passed"]),
        "regression_passed": bool(regression_row["passed"]),
        "tool_routing_accuracy": round(routing_accuracy, 4),
        "answer_count_accuracy": round(count_accuracy, 4),
        "evidence_reference_coverage": round(evidence_coverage, 4),
        "unsupported_claim_count": unsupported_total,
        "followup_context_retention": followup_ok,
        "fallback_availability": fallback_available,
        "session_isolation": isolation_ok,
        "mean_query_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "max_query_latency_ms": round(max(latencies), 3) if latencies else 0.0,
        "m1_m6_hashes_unchanged": hashes_ok,
        "eval_csv": str(eval_path),
        "session_jsonl": str(session_path),
        "limitations": LIMITATIONS,
    }
    summary_path = output_dir / "uav0000086_00000_v_analyst_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "value"])
        writer.writeheader()
        for key, value in summary.items():
            writer.writerow({"metric": key, "value": value})
    summary["summary_csv"] = str(summary_path)
    summary["rows"] = scenario_rows + [regression_row]
    summary["isolation_answer"] = leaked["answer"]
    summary["isolation_intent"] = leaked["intent"]
    summary["regression_answer"] = regression_row["answer"]
    return summary


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="DroneGuard AI agentic security analyst")
    parser.add_argument("--question", default=None)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument(
        "--db",
        type=Path,
        default=project_root / "outputs" / "index" / "uav0000086_00000_v_frame_index.sqlite",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "agent",
    )
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="Force deterministic fallback even if an LLM key is present.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    project_root = Path(__file__).resolve().parents[2]
    if args.test:
        summary = run_evaluation(project_root, output_dir=args.output_dir)
        print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
        for row in summary["rows"]:
            print(
                f"scenario {row['scenario_id']}: passed={row['passed']} "
                f"intent={row['intent']} latency_ms={row['latency_ms']}"
            )
        if summary["status"] != "success":
            raise SystemExit(1)
        return

    analyst = SecurityAnalyst(
        db_path=args.db,
        output_dir=args.output_dir,
        force_fallback=args.fallback or not OptionalLLMClient().available,
        session_name="cli",
    )
    if args.interactive:
        print("DroneGuard AI security analyst. Type 'quit' to exit.")
        while True:
            try:
                question = input("analyst> ").strip()
            except EOFError:
                break
            if not question or question.lower() in {"quit", "exit"}:
                break
            result = analyst.ask(question)
            print(result["answer"])
        return
    if not args.question:
        raise SystemExit("Specify --question, --interactive, or --test.")
    result = analyst.ask(args.question)
    print(result["answer"])


if __name__ == "__main__":
    main()
