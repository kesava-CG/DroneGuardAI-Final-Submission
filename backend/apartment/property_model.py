"""Configurable fictional property, zones and rule settings."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from backend.apartment.schema import (
    CONFIG_DIR,
    OBJECT_CLASSES,
    REGISTRATION_RE,
    ROLES,
    ValidationError,
    in_window,
    parse_clock,
    severity_rank,
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config_hash(*configs: dict[str, Any]) -> str:
    blob = json.dumps(configs, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class PropertyModel:
    """Zone layout, access policy, simulated vehicle registry and rules."""

    def __init__(self, config: dict[str, Any], rules: dict[str, Any]) -> None:
        self.config = copy.deepcopy(config)
        self.rules: dict[str, dict[str, Any]] = copy.deepcopy(rules)
        self.zones: dict[str, dict[str, Any]] = {z["zone_id"]: z for z in self.config["zones"]}
        self.registry = {v["registration"]: v for v in self.config.get("vehicle_registry", [])}
        self._validate()

    @classmethod
    def load(cls, config_dir: Path = CONFIG_DIR) -> "PropertyModel":
        config_dir = Path(config_dir)
        return cls(load_json(config_dir / "property.json"), load_json(config_dir / "rules.json")["rules"])

    def _validate(self) -> None:
        if len(self.zones) != len(self.config["zones"]):
            raise ValidationError("Duplicate zone_id in property config")
        for zone in self.zones.values():
            for key in ("name", "zone_group", "purpose", "rect", "neighbors", "allowed_classes", "rules"):
                if key not in zone:
                    raise ValidationError(f"Zone {zone['zone_id']} is missing {key!r}")
            unknown = set(zone["neighbors"]) - set(self.zones)
            if unknown:
                raise ValidationError(f"Zone {zone['zone_id']} has unknown neighbors {sorted(unknown)}")
            if set(zone["allowed_classes"]) - set(OBJECT_CLASSES):
                raise ValidationError(f"Zone {zone['zone_id']} lists an unknown class")
            for window in zone.get("class_hours", {}).values():
                parse_clock(window[0]), parse_clock(window[1])
        for registration, entry in self.registry.items():
            if not REGISTRATION_RE.match(registration) or entry["role"] not in ROLES:
                raise ValidationError(f"Invalid registry entry {registration!r}")
        for name, rule in self.rules.items():
            if not rule.get("recommendation"):
                raise ValidationError(f"Rule {name} has no recommendation")
            for severity in rule["severity"].values():
                severity_rank(severity)

    @property
    def name(self) -> str:
        return self.config["name"]

    @property
    def date(self) -> str:
        return self.config["simulated_date"]

    @property
    def drone(self) -> dict[str, Any]:
        return self.config["drone"]

    def zone(self, zone_id: str) -> dict[str, Any]:
        if zone_id not in self.zones:
            raise ValidationError(f"Unknown zone: {zone_id!r}")
        return self.zones[zone_id]

    def zone_name(self, zone_id: str) -> str:
        return self.zone(zone_id)["name"]

    def zone_groups(self) -> list[str]:
        return list(dict.fromkeys(z["zone_group"] for z in self.zones.values()))

    def center(self, zone_id: str) -> tuple[float, float]:
        zone = self.zone(zone_id)
        x1, y1, x2, y2 = zone["rect"]
        if zone.get("perimeter"):
            return (3.0, (y1 + y2) / 2)
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def is_night(self, second: int) -> bool:
        return in_window(second, self.config["night_hours"])

    def vehicle_role(self, registration: str | None) -> tuple[str, str | None]:
        entry = self.registry.get(registration or "")
        return (entry["role"], entry.get("holder")) if entry else ("unverified", None)

    def rule(self, name: str) -> dict[str, Any] | None:
        rule = self.rules.get(name)
        return rule if rule and rule.get("enabled", True) else None

    def resolve_zones(self, value: str) -> list[str]:
        """Resolve a zone ID, name, group or alias to zone IDs."""
        key = str(value).strip().lower()
        if key in self.zones:
            return [key]
        group = [z for z, d in self.zones.items() if d["zone_group"].lower() == key]
        if group:
            return group
        for zone_id, zone in self.zones.items():
            if key == zone["name"].lower() or key in zone.get("aliases", []):
                return [zone_id]
        for name, aliases in self.config.get("group_aliases", {}).items():
            if key in aliases:
                return [z for z, d in self.zones.items() if d["zone_group"] == name]
        raise ValidationError(f"Unknown zone: {value!r}")

    def find_zones(self, text: str) -> list[tuple[int, str]]:
        """Find zone mentions in free text, in order of appearance."""
        lowered = text.lower()
        candidates: list[tuple[str, str]] = []
        for zone_id, zone in self.zones.items():
            for alias in [zone_id, zone["name"].lower(), *zone.get("aliases", [])]:
                candidates.append((alias, zone_id))
        for name, aliases in self.config.get("group_aliases", {}).items():
            for alias in [name.lower(), *aliases]:
                candidates.append((alias, name))
        taken: list[tuple[int, int]] = []
        found: list[tuple[int, str]] = []
        for alias, target in sorted(candidates, key=lambda c: -len(c[0])):
            for match in re.finditer(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", lowered):
                span = match.span()
                if any(span[0] < e and s < span[1] for s, e in taken):
                    continue
                taken.append(span)
                found.append((span[0], target))
        return sorted(found)
