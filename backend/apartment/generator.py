"""Deterministic generator for sampled apartment frames and telemetry.

The generator emits observations only. It never emits alerts, entity IDs or
expected outcomes; those are computed by the rule engine or kept for tests.
"""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from typing import Any

from backend.apartment.property_model import PropertyModel, load_json
from backend.apartment.schema import (
    CONFIG_DIR,
    OBJECT_CLASSES,
    ValidationError,
    format_clock,
    parse_clock,
    simulated,
)

ENTRY_MODES = ("gate", "boundary", "inside")


def load_scenarios(config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    return load_json(Path(config_dir) / "scenarios.json")


def describe(object_class: str, attributes: dict[str, Any]) -> str:
    if object_class == "person":
        return attributes.get("description") or "person"
    parts = [attributes.get(k) for k in ("color", "make", "model")]
    text = " ".join(p for p in parts if p)
    return text or object_class


def iso_timestamp(model: PropertyModel, second: int) -> str:
    return f"{model.date}T{format_clock(second, True)}{model.config['utc_offset']}"


def observed_attributes(actor_key: str, actor: dict[str, Any]) -> dict[str, Any]:
    """Attributes the simulated perception layer reports for an actor."""
    if actor["class"] == "person":
        token = hashlib.sha256(f"appearance:{actor_key}".encode()).hexdigest()[:10]
        return {
            "description": actor["description"],
            "access_pass": actor.get("pass", "none"),
            "appearance_token": f"SIM-APP-{token}",
        }
    return {k: actor[k] for k in ("color", "make", "model", "registration") if actor.get(k)}


class ScenarioGenerator:
    def __init__(self, model: PropertyModel, script: dict[str, Any], seed: int | None = None) -> None:
        self.model = model
        self.script = script
        self.seed = int(script.get("seed", 42) if seed is None else seed)
        self.rng = random.Random(self.seed)
        self._validate()

    def _validate(self) -> None:
        actors = self.script["actors"]
        for key, actor in actors.items():
            if actor.get("class") not in OBJECT_CLASSES:
                raise ValidationError(f"Actor {key} has an unknown class")
        previous_end, ids = -1, set()
        for scenario in self.script["scenarios"]:
            sid = scenario["scenario_id"]
            start, end = parse_clock(scenario["start"]), parse_clock(scenario["end"])
            if sid in ids:
                raise ValidationError(f"Duplicate scenario {sid}")
            ids.add(sid)
            if not previous_end < start < end < 86400:
                raise ValidationError(f"Scenario {sid} overlaps or is out of order")
            previous_end = end
            if scenario["sample_seconds"] <= 0:
                raise ValidationError(f"Scenario {sid} needs a positive sampling interval")
            self.model.zone(scenario["focus_zone"])
            for visit in scenario["visits"]:
                if visit["actor"] not in actors:
                    raise ValidationError(f"{sid}: unknown actor {visit['actor']}")
                if visit["entry"] not in ENTRY_MODES:
                    raise ValidationError(f"{sid}: unknown entry mode {visit['entry']}")
                legs = visit["legs"]
                for zone_id, minutes, _ in legs:
                    self.model.zone(zone_id)
                    if minutes <= 0:
                        raise ValidationError(f"{sid}: leg duration must be positive")
                for (a, *_), (b, *_) in zip(legs, legs[1:]):
                    if b not in self.model.zone(a)["neighbors"]:
                        raise ValidationError(f"{sid}: {a} is not adjacent to {b}")
                if visit["entry"] == "gate" and legs[0][0] != "main_gate":
                    raise ValidationError(f"{sid}: gate entry must start at main_gate")
                if visit["entry"] == "boundary" and legs[0][0] != "boundary":
                    raise ValidationError(f"{sid}: boundary entry must start at boundary")
                if visit["exit"] and legs[-1][0] not in ("main_gate", "boundary"):
                    raise ValidationError(f"{sid}: exit must end at main_gate or boundary")
                begin = parse_clock(visit["at"])
                finish = begin + sum(round(m * 60) for _, m, _ in legs)
                if begin < start or finish > end:
                    raise ValidationError(f"{sid}: visit by {visit['actor']} falls outside the window")

    def scenarios(self) -> list[dict[str, Any]]:
        """Scenario metadata without expected alerts."""
        return [
            simulated({
                "scenario_id": s["scenario_id"],
                "title": s["title"],
                "category": s["category"],
                "start_time": iso_timestamp(self.model, parse_clock(s["start"])),
                "end_time": iso_timestamp(self.model, parse_clock(s["end"])),
                "sample_seconds": s["sample_seconds"],
                "focus_zone": s["focus_zone"],
            })
            for s in self.script["scenarios"]
        ]

    def generate(self) -> list[dict[str, Any]]:
        self.rng = random.Random(self.seed)
        frames: list[dict[str, Any]] = []
        track_counter = 0
        for scenario in self.script["scenarios"]:
            start, end = parse_clock(scenario["start"]), parse_clock(scenario["end"])
            step = int(scenario["sample_seconds"])
            times = set(range(start, end + 1, step)) | {end}
            visits = []
            for visit in sorted(scenario["visits"], key=lambda v: parse_clock(v["at"])):
                track_counter += 1
                total = sum(round(m * 60) for _, m, _ in visit["legs"])
                begin = parse_clock(visit["at"])
                jitter = self.rng.choice((0, 5, 10, 15))
                if not visit.get("fixed_time") and begin + jitter + total <= end:
                    begin += jitter
                actor = self.script["actors"][visit["actor"]]
                legs, cursor = [], begin
                for zone_id, minutes, activity in visit["legs"]:
                    stop = cursor + round(minutes * 60)
                    legs.append((zone_id, cursor, stop, activity, self._point(zone_id)))
                    times.add(cursor)
                    cursor = stop
                times.add(cursor)
                visits.append({
                    "track": f"SIM-TRK-{track_counter:04d}",
                    "class": actor["class"],
                    "attributes": observed_attributes(visit["actor"], actor),
                    "entry": visit["entry"],
                    "exit": bool(visit["exit"]),
                    "begin": begin,
                    "end": cursor,
                    "legs": legs,
                })
            flight = self._flight(scenario, start)
            for second in sorted(times):
                observations = [o for v in visits if (o := self._observe(v, second))]
                telemetry, zone_id = self._telemetry(flight, second, start)
                frames.append(simulated({
                    "scenario_id": scenario["scenario_id"],
                    "frame_number": len(frames) + 1,
                    "timestamp": iso_timestamp(self.model, second),
                    "zone_id": zone_id,
                    "frame_description": self._frame_text(zone_id, telemetry, observations),
                    "telemetry": telemetry,
                    "observations": observations,
                }))
        return frames

    def _point(self, zone_id: str) -> tuple[float, float]:
        zone = self.model.zone(zone_id)
        x1, y1, x2, y2 = zone["rect"]
        if zone.get("perimeter"):
            return (round(self.rng.uniform(1.5, 3.5), 1), round(self.rng.uniform(20, 50), 1))
        return (round(self.rng.uniform(x1 + 3, x2 - 3), 1), round(self.rng.uniform(y1 + 3, y2 - 3), 1))

    def _observe(self, visit: dict[str, Any], second: int) -> dict[str, Any] | None:
        if not visit["begin"] <= second <= visit["end"]:
            return None
        leg = next((l for l in visit["legs"] if l[1] <= second < l[2]), visit["legs"][-1])
        zone_id, _, _, activity, (x, y) = leg
        if not activity.startswith("parked"):
            x = round(x + self.rng.uniform(-1, 1), 1)
            y = round(y + self.rng.uniform(-1, 1), 1)
        crossing = None
        if second == visit["begin"] and visit["entry"] != "inside":
            crossing = "entry"
        elif second == visit["end"] and visit["exit"]:
            crossing = "exit"
        return {
            "simulated_track_id": visit["track"],
            "object_class": visit["class"],
            "zone_id": zone_id,
            "activity": activity,
            "x": x,
            "y": y,
            "crossing": crossing,
            "track_end": second == visit["end"],
            "attributes": dict(visit["attributes"]),
        }

    def _frame_text(self, zone_id: str, telemetry: dict[str, Any], observations: list[dict[str, Any]]) -> str:
        status = telemetry["flight_status"].replace("_", " ").lower()
        head = f"Drone {status} over {self.model.zone_name(zone_id)}."
        if not observations:
            return f"{head} No people or vehicles in view."
        items = [
            f"{describe(o['object_class'], o['attributes'])} {o['activity']} at {self.model.zone_name(o['zone_id'])}"
            for o in observations
        ]
        return f"{head} In view: " + "; ".join(items) + "."

    def _flight(self, scenario: dict[str, Any], start: int) -> dict[str, Any]:
        spec = scenario.get("telemetry", {})
        drone = self.model.drone
        return {
            "zone": scenario["focus_zone"],
            "battery0": spec.get("start_battery", round(self.rng.uniform(92, 100), 1)),
            "drain": spec.get("drain_per_min", drone["battery_drain_per_min"]),
            "mode": spec.get("mode", "PATROL"),
            "return_below": spec.get("return_below"),
            "return_at": None,
            "faults": spec.get("faults", []),
            "phase": self.rng.uniform(0, 2 * math.pi),
        }

    def _telemetry(self, flight: dict[str, Any], second: int, start: int) -> tuple[dict[str, Any], str]:
        drone = self.model.drone
        dock = tuple(drone["dock"])
        target = self.model.center(flight["zone"])
        elapsed = second - start
        battery = flight["battery0"] - flight["drain"] * elapsed / 60
        if flight["return_below"] is not None and flight["return_at"] is None and battery < flight["return_below"]:
            flight["return_at"] = second
        zone_id, status = flight["zone"], flight["mode"]
        altitude = drone["cruise_altitude_m"] + self.rng.uniform(-1, 1)
        angle = flight["phase"] + elapsed / 90
        if flight["return_at"] is not None:
            back = second - flight["return_at"]
            if back >= 120:
                battery = flight["battery0"] - flight["drain"] * (flight["return_at"] - start + 120) / 60
                battery += (back - 120) / 60
                status, zone_id, (x, y), altitude, speed, heading = "DOCKED", "main_gate", dock, 0.0, 0.0, 0.0
            else:
                frac = back / 120
                x = target[0] + (dock[0] - target[0]) * frac
                y = target[1] + (dock[1] - target[1]) * frac
                status, speed = "RETURN_TO_DOCK", drone["cruise_speed_mps"]
                zone_id = flight["zone"] if frac < 0.5 else "main_gate"
                heading = math.degrees(math.atan2(dock[0] - target[0], dock[1] - target[1])) % 360
        elif elapsed < 30:
            frac = elapsed / 30
            x = dock[0] + (target[0] - dock[0]) * frac
            y = dock[1] + (target[1] - dock[1]) * frac
            status, speed = "TAKEOFF", drone["cruise_speed_mps"]
            altitude = max(2.0, drone["cruise_altitude_m"] * frac)
            heading = math.degrees(math.atan2(target[0] - dock[0], target[1] - dock[1])) % 360
        else:
            radius = 0.5 if status == "HOVER" else 2.0
            x, y = target[0] + radius * math.cos(angle), target[1] + radius * math.sin(angle)
            speed = 0.3 if status == "HOVER" else drone["cruise_speed_mps"] + self.rng.uniform(-0.8, 0.8)
            heading = (math.degrees(angle) + 180) % 360
        link = self.rng.randint(85, 99)
        gps = self.rng.randint(12, 16)
        for fault in flight["faults"]:
            if parse_clock(fault["from"]) <= second < parse_clock(fault["to"]):
                link = fault.get("link_quality", link)
                gps = fault.get("gps_satellites", gps)
                altitude = fault.get("altitude_m", altitude)
                speed = fault.get("speed_mps", speed)
        return {
            "drone_id": drone["drone_id"],
            "flight_status": status,
            "x": round(x, 1),
            "y": round(y, 1),
            "altitude_m": round(altitude, 1),
            "speed_mps": round(speed, 1),
            "heading_deg": round(heading, 1) % 360,
            "battery_percent": round(min(100.0, max(0.0, battery)), 1),
            "link_quality": link,
            "gps_satellites": gps,
        }, zone_id
