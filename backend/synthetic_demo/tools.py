"""The seven existing read-only analyst tools, served from the in-memory synthetic demo."""

from __future__ import annotations

import copy
import re
from typing import Any

from backend.synthetic_demo import reuse
from backend.synthetic_demo.engine import Demo, default_demo
from backend.synthetic_demo.schema import (DISCLAIMER, SOURCE_TYPE, ValidationError, simulated, track_ref)

ALLOWED_TOOLS = reuse.tools.ALLOWED_TOOLS
EXTRA = ("frame_number", "track_id", "object_type", "zone_name", "label", "rule", "provenance")


def parse_track(v) -> int:
    m = re.fullmatch(r"(?:SIM-TRK-)?(\d+)", str(v).strip(), re.I)
    if not m or isinstance(v, bool):
        raise ValidationError(f"Invalid demo track ID: {v!r}")
    return int(m.group(1))


reuse.tools.parse_track = parse_track


class SyntheticTools(reuse.tools.KiosSimTools):
    def __init__(self, demo: Demo | None = None):
        self.demo = d = demo or default_demo()
        w, h = d.scenario["image_size"]
        self.meta = {"sequence_id": d.scenario["sequence_id"], "scenario_id": d.scenario["scenario_id"],
                     "frames": len(d.frames), "width": w, "height": h, "policies": d.fixtures.policies,
                     "policy_version": d.fixtures.policies["policy_version"], "disclaimer": DISCLAIMER}
        self.frames = d.frames
        self.events = d.events
        self.by_id = {e["event_id"]: e for e in d.events}
        self.zones = {k: dict(v) for k, v in d.fixtures.zones.items()}
        self.tracks = {t["pred_track_id"]: t for t in d.tracks}
        self.grants = d.fixtures.grants
        self.assignments = d.fixtures.assignments
        self.checks, self.stays = d.checks, d.stays
        self._rows = [{"obs_id": o["obs_id"], "frame_number": o["frame_number"], "pred_track_id": o["pred_track_id"],
                       "confidence": o["confidence"], **dict(zip(("x1", "y1", "x2", "y2"), o["bbox"]))}
                      for f in d.frames for o in f["objects"]]

    def _q(self, sql, params=()):
        """Answer the fixed lookups used by the reused tools."""
        if sql == "SELECT * FROM observations WHERE pred_track_id=? ORDER BY frame_number":
            return [r for r in self._rows if r["pred_track_id"] == params[0]]
        if sql == "SELECT * FROM observations WHERE frame_number=? ORDER BY pred_track_id":
            return [r for r in self._rows if r["frame_number"] == params[0]]
        if sql == "SELECT * FROM sim_telemetry WHERE frame_number=?":
            return [dict(self.frames[params[0] - 1]["telemetry"])]
        if sql == "SELECT * FROM sim_telemetry ORDER BY frame_number":
            return [dict(f["telemetry"]) for f in self.frames]
        raise ValidationError("Unsupported lookup")

    def call(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        if args is not None and not isinstance(args, dict):
            raise ValidationError("Tool arguments must be an object")
        return copy.deepcopy(super().call(tool, args))

    def _track(self, t):
        t = parse_track(t)
        if t not in self.tracks:
            raise ValidationError(f"Unknown demo track: {track_ref(t)}")
        return t

    @staticmethod
    def _brief(e):
        return {**reuse.tools.KiosSimTools._brief(e), **{k: e[k] for k in EXTRA}}

    def get_track_history(self, pred_track_id, samples=15):
        r = super().get_track_history(pred_track_id, samples)
        where = {o["obs_id"]: o["zone_id"] for f in self.frames for o in f["objects"]}
        r["sampled_path"] = [simulated({**p, "zone_id": where[p["obs_id"]]}) for p in r["sampled_path"]]
        return r

    def get_frame(self, frame_number, pred_track_id=None):
        r = super().get_frame(frame_number, pred_track_id)
        f = self.frames[r["frame_number"] - 1]
        only = r["args"].get("pred_track_id")
        r.update(title=f["title"], description=f["description"], focus_zone_id=f["focus_zone_id"],
                 zones=f["zones"], telemetry=f["telemetry"], footage_origin=SOURCE_TYPE,
                 observations=[o for o in f["objects"] if only is None or o["pred_track_id"] == only],
                 triggered_event_ids=[e["event_id"] for e in r["events"] if e["trigger_frame"] == f["frame_number"]])
        # Only alerts already raised by this frame are reported.
        r["events"] = [e for e in r["events"] if e["trigger_frame"] <= f["frame_number"]]
        return r

    def _phases(self, a, b):
        phases = []
        for f in self.frames[a - 1:b]:
            t = f["telemetry"]
            key = (t["flight_status"], t["monitoring_status"])
            if phases and (phases[-1]["flight_status"], phases[-1]["monitoring_status"]) == key:
                phases[-1]["end_frame"] = f["frame_number"]
            else:
                phases.append(simulated({"flight_status": key[0], "monitoring_status": key[1],
                                         "start_frame": f["frame_number"], "end_frame": f["frame_number"]}))
        return phases

    def _telemetry_range(self, a, b):
        rows = [f["telemetry"] for f in self.frames[a - 1:b]]
        ranges = {k: {"min": min(r[k] for r in rows), "max": max(r[k] for r in rows)}
                  for k in ("altitude_m", "battery_percent", "link_quality_percent", "gps_satellites")}
        phases = self._phases(a, b)
        return simulated({"drone_id": rows[0]["drone_id"],
                          "flight_status": ", ".join(dict.fromkeys(p["flight_status"] for p in phases)),
                          "phases": phases, "start_frame": a, "end_frame": b, "ranges": ranges,
                          "battery_start": rows[0]["battery_percent"], "battery_end": rows[-1]["battery_percent"]})

    def get_sim_telemetry(self, frame_number=None):
        if frame_number is not None:
            return super().get_sim_telemetry(frame_number)
        return self._out("get_sim_telemetry", {}, 1, telemetry=self._telemetry_range(1, len(self.frames)))

    def summarize_activity(self, start_frame=None, end_frame=None):
        r = super().summarize_activity(start_frame, end_frame)
        a, b = r["start_frame"], r["end_frame"]
        r.update(property_name=self.demo.scenario["property_name"], frames_monitored=b - a + 1,
                 telemetry=self._telemetry_range(a, b),
                 zones_monitored=list(dict.fromkeys(f["focus_zone_id"] for f in self.frames[a - 1:b])),
                 events=[self._brief(e) for e in self.events if a <= e["trigger_frame"] <= b])
        return r
