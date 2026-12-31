"""Deterministic generation of simulated events from predicted tracks."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from backend.kios_sim.fixtures import Fixtures
from backend.kios_sim.geometry import contains
from backend.kios_sim.rules import displacement, is_crossing, mean_conf, occupancy_runs, segment, stationary_window
from backend.kios_sim.schema import EVENT_TYPES, PROVENANCE, ValidationError, simulated, track_ref
from backend.kios_sim.source import Predictions


def _evidence(role, o):
    return {"role": role, "obs_id": o.obs_id, "frame_number": o.frame, "pred_track_id": o.track,
            "class_name": o.cls, "bbox": [o.x1, o.y1, o.x2, o.y2], "confidence": o.conf,
            "anchor": [round(v, 2) for v in o.center], "origin": PROVENANCE["evidence"]}


def generate(pred: Predictions, fx: Fixtures) -> dict[str, list[dict[str, Any]]]:
    if list(fx.raw["zones"]["image_size"]) != [pred.width, pred.height]:
        raise ValidationError("Zone image size does not match the predictions")
    tracks = defaultdict(list)
    for o in sorted(pred.observations, key=lambda o: (o.track, o.frame)):
        tracks[o.track].append(o)
    for t, obs in tracks.items():
        if len({o.cls for o in obs}) > 1:
            raise ValidationError(f"Predicted track {t} mixes classes")
    fx.check_pin(pred.sequence_id, pred.checksum, {t for t, o in tracks.items() if o[0].cls == "car"})

    pol = fx.policies
    cfg, rules = pol["stay"], pol["rules"]
    events, stays_out, checks = [], [], []
    presence = defaultdict(lambda: defaultdict(set))
    entered = {}
    by_key = {(o.track, o.frame): o for o in pred.observations}

    def on(kind, zone):
        return rules[kind]["enabled"] and zone in rules[kind]["zones"]

    def emit(kind, track, zone, start, trigger, end, thresholds, measured, evidence, text, auth=None, related=()):
        r = rules[kind]
        events.append(simulated({
            "event_type": kind, "category": EVENT_TYPES[kind][0], "severity": r["severity"],
            "pred_track_id": track, "related_track_ids": sorted(related), "class_name": tracks[track][0].cls,
            "zone_id": zone, "trigger_frame": trigger, "start_frame": start, "end_frame": end,
            "rule_id": r["rule_id"], "rule_version": r["version"], "policy_version": pol["policy_version"],
            "thresholds": thresholds, "measured": measured, "explanation": text, "meaning": EVENT_TYPES[kind][1],
            "authorization": auth, "evidence": [_evidence(role, o) for role, o in evidence],
            "provenance": {"event": PROVENANCE["event"], "zone": PROVENANCE["zone"],
                           "evidence": PROVENANCE["evidence"], "footage": PROVENANCE["footage"],
                           "sequence_id": pred.sequence_id, "prediction_sha256": pred.checksum,
                           "scenario_id": fx.raw["scenario_assignments"]["scenario_id"]}}))

    base_thr = {k: cfg[k] for k in ("confirm_frames", "min_mean_confidence")}
    cross_thr = {**base_thr, "min_outside_frames": cfg["min_outside_frames"],
                 "max_transition_gap_frames": cfg["max_transition_gap_frames"]}

    for t, obs in sorted(tracks.items()):
        cls, ref = obs[0].cls, track_ref(t)
        fired = set()
        for z in fx.zones:
            for s in segment(obs, fx.polygons[z], cfg):
                cross = is_crossing(s, cfg)
                trig = s.confirmed
                win = s.obs[s.confirm_index - cfg["confirm_frames"] + 1:s.confirm_index + 1]
                pre = s.outside_before
                gap = s.start - pre[-1].frame - 1 if pre else None
                stays_out.append(simulated({"pred_track_id": t, "zone_id": z, "start_frame": s.start, "end_frame": s.end,
                                            "observed_frames": len(s.obs),
                                            "entry_mode": "OBSERVED_CROSSING" if cross else "NO_OBSERVED_CROSSING"}))
                meas = {"observed_frames_at_trigger": s.confirm_index + 1, "mean_confidence": round(mean_conf(win), 4),
                        "outside_frames_before": len(pre), "transition_gap_frames": gap}
                ev = ([("last_outside", pre[-1])] if pre else []) + [("first_inside", s.obs[0]), ("trigger", trig)]

                monitored = cls in fx.zone_classes(z)
                kind = "PERSON_ZONE_INTRUSION" if cls == "person" else "VEHICLE_ZONE_INTRUSION"
                if monitored:
                    auth = None
                    if cls == "car":
                        auth = fx.authorize(t, z, trig.frame)
                        checks.append({"pred_track_id": t, **auth})
                    allowed = auth and auth["status"] == "SIMULATED_AUTHORIZED"
                    if not allowed and cross and on(kind, z) and (kind, z) not in fired:
                        fired.add((kind, z))
                        extra = " with no valid simulated permit" if auth else ""
                        emit(kind, t, z, s.start, trig.frame, s.end, cross_thr, meas, ev,
                             f"{ref} was observed crossing from outside into {z} at frame {s.start}{extra}.", auth)
                    elif not allowed and not cross and on("ZONE_OCCUPANCY_OBSERVED", z) and ("ZOO", z) not in fired:
                        fired.add(("ZOO", z))
                        why = "first appeared inside" if not pre and s.start == obs[0].frame else "was observed inside"
                        emit("ZONE_OCCUPANCY_OBSERVED", t, z, s.start, trig.frame, s.end, cross_thr, meas, ev,
                             f"{ref} {why} {z} at frame {s.start} without an observed crossing.", auth)

                k = "SIMULATED_UNVERIFIED_VEHICLE"
                n = rules[k]["min_observed_frames"]
                if cls == "car" and on(k, z) and (k, z) not in fired and len(s.obs) >= n:
                    i = max(n - 1, s.confirm_index)
                    o = s.obs[i]
                    auth = fx.authorize(t, z, o.frame)
                    checks.append({"pred_track_id": t, **auth})
                    if auth["status"] != "SIMULATED_AUTHORIZED":
                        fired.add((k, z))
                        emit(k, t, z, s.start, o.frame, s.end, {**base_thr, "min_observed_frames": n},
                             {"observed_frames_at_trigger": i + 1, "mean_confidence": round(mean_conf(s.obs[:i + 1]), 4)},
                             [("first_inside", s.obs[0]), ("trigger", o)],
                             f"{ref} has no valid simulated authorization for {z} ({auth['status']}).", auth)

                k = "POTENTIAL_PERSON_LOITERING"
                if cls == "person" and on(k, z) and (k, z) not in fired:
                    n, rad = rules[k]["min_observed_frames"], rules[k]["max_radius_px"]
                    hit = stationary_window(s.obs, n, rad)
                    if hit:
                        fired.add((k, z))
                        w = s.obs[hit[0]:hit[0] + n]
                        emit(k, t, z, w[0].frame, w[-1].frame, w[-1].frame,
                             {"min_observed_frames": n, "max_radius_px": rad},
                             {"observed_frames": n, "max_radius_px": round(hit[1], 2),
                              "mean_confidence": round(mean_conf(w), 4)},
                             [("window_start", w[0]), ("window_middle", w[n // 2]), ("trigger", w[-1])],
                             f"{ref} stayed within {rad:g} px of one point in {z} for {n} observed frames.")

                if cls == "person" and on("RESTRICTED_AREA_OCCUPANCY", z):
                    for f in range(s.start, s.end + 1):
                        presence[z][f].add(t)
                        entered[(z, t, f)] = s.start

        k = "TRACKING_CONTINUITY_LOST"
        r, last = rules[k], obs[-1]
        if len(obs) >= r["min_track_observations"] and pred.frames - last.frame >= r["missing_frames"]:
            for z in r["zones"]:
                if on(k, z) and contains(fx.polygons[z], last.center):
                    trig_f = last.frame + r["missing_frames"]
                    emit(k, t, z, last.frame, trig_f, trig_f,
                         {"min_track_observations": r["min_track_observations"], "missing_frames": r["missing_frames"]},
                         {"last_seen_frame": last.frame, "frames_without_observation": r["missing_frames"],
                          "track_observations": len(obs), "mean_confidence": round(mean_conf(obs), 4)},
                         [("before_loss", obs[max(0, len(obs) - 13)]), ("last_seen", last)],
                         f"Tracker diagnostic: {ref} was last reported at frame {last.frame} in {z} and had no "
                         f"observation for the next {r['missing_frames']} frames.")

    k = "RESTRICTED_AREA_OCCUPANCY"
    r = rules[k]
    for z, pres in presence.items():
        last_trigger = None
        for a, b in occupancy_runs(pres, r["min_tracks"]):
            trig_f = a + r["min_consecutive_frames"] - 1
            if trig_f > b or (last_trigger is not None and trig_f - last_trigger <= r["cooldown_frames"]):
                continue
            last_trigger = trig_f
            members = sorted(pres[trig_f])
            primary = max(members, key=lambda m: (entered[(z, m, trig_f)], -m))
            near = lambda m, f: by_key.get((m, f)) or max((o for o in tracks[m] if o.frame <= f), key=lambda o: o.frame)
            ev = [("occupancy_start", near(primary, a))] + [("trigger" if m == primary else "participant", near(m, trig_f)) for m in members]
            emit(k, primary, z, a, trig_f, b,
                 {"min_tracks": r["min_tracks"], "min_consecutive_frames": r["min_consecutive_frames"],
                  "cooldown_frames": r["cooldown_frames"]},
                 {"distinct_tracks": len(members), "consecutive_frames": r["min_consecutive_frames"],
                  "peak_tracks": max(len(pres[f]) for f in range(a, b + 1))}, ev,
                 f"Simulated occupancy monitoring: {len(members)} predicted person tracks "
                 f"({', '.join(map(track_ref, members))}) were inside {z} together for "
                 f"{r['min_consecutive_frames']} consecutive frames.", related=members)

    order = list(EVENT_TYPES)
    events.sort(key=lambda e: (e["trigger_frame"], order.index(e["event_type"]), e["pred_track_id"], e["zone_id"]))
    for i, e in enumerate(events, 1):
        e["event_id"] = f"SIM-KEVT-{i:04d}"
        for j, v in enumerate(e["evidence"], 1):
            v["evidence_id"] = f"EVD-{i:04d}-{j}"
        e["evidence_ids"] = [v["evidence_id"] for v in e["evidence"]]
        e["evidence_frame"] = next((v["frame_number"] for v in e["evidence"] if v["role"] in ("trigger", "last_seen")))

    summary = []
    for t, obs in sorted(tracks.items()):
        gaps = [[a.frame + 1, b.frame - 1] for a, b in zip(obs, obs[1:]) if b.frame - a.frame > 1]
        summary.append({"pred_track_id": t, "class_name": obs[0].cls, "first_frame": obs[0].frame,
                        "last_frame": obs[-1].frame, "observations": len(obs), "gaps": gaps,
                        "mean_confidence": round(mean_conf(obs), 4), "displacement_px": displacement(obs)})
    return {"events": events, "stays": stays_out, "auth_checks": checks, "tracks": summary}
