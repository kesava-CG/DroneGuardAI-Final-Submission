"""CLEAR-MOT and identity metrics comparing predicted IDs with ground-truth IDs.

Per-frame matching follows CLEAR-MOT as implemented in TrackEval: a correspondence from the
previous frame is preferred while it stays valid, and the remaining pairs are solved with the
Hungarian algorithm. IDF1 uses one global Hungarian assignment over the whole sequence.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from backend.kios.matching import boxes, iou_matrix, max_assignment

DEFINITIONS = {
    "matching": "Per frame and class, Hungarian assignment at IoU >= 0.5 with preference for the previous frame's correspondence.",
    "id_switch": "A ground-truth track is matched to a different predicted ID than at its previous match.",
    "fragmentation": "A ground-truth track goes from unmatched back to matched. Frames where the ground truth itself is absent are skipped.",
    "idf1": "2*IDTP/(GT+Pred) from one global one-to-one assignment maximizing overlapping frames at IoU >= 0.5.",
    "mota": "1-(FN+FP+IDSW)/GT",
    "coverage": "Matched frames / annotated frames per ground-truth track. MT >= 80%, ML <= 20%.",
    "subgroup_fp": "Unmatched predictions are charged to a subgroup when that predicted ID was matched mostly to that subgroup. Predictions never matched to any car are reported as unattributed.",
}


def _center(r):
    return (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2


def _by_track(gt_rows):
    tracks = defaultdict(list)
    for r in sorted(gt_rows, key=lambda r: r["frame_number"]):
        tracks[r["gt_track_id"]].append(r)
    return tracks


def classify_tracks(gt_rows, min_displacement: float = 50.0) -> dict[int, str]:
    """Label each ground-truth track as person, moving_car, or stationary_car."""
    groups = {}
    for tid, rows in _by_track(gt_rows).items():
        if rows[0]["class_name"] != "car":
            groups[tid] = rows[0]["class_name"]
            continue
        c0 = _center(rows[0])
        moved = max(math.dist(c0, _center(r)) for r in rows)
        groups[tid] = "moving_car" if moved >= min_displacement else "stationary_car"
    return groups


def find_gaps(gt_rows) -> list[dict[str, Any]]:
    gaps = []
    for tid, rows in sorted(_by_track(gt_rows).items()):
        for a, b in zip(rows, rows[1:]):
            if b["frame_number"] - a["frame_number"] > 1:
                gaps.append({"gt_track_id": tid, "class_name": a["class_name"],
                             "last_before": a["frame_number"], "first_after": b["frame_number"],
                             "gap_frames": b["frame_number"] - a["frame_number"] - 1,
                             "box_before": a, "box_after": b})
    return gaps


def _scores(gt, pred, tp, fp, fn, idsw, frag, idtp) -> dict[str, Any]:
    div = lambda a, b: round(a / b, 4) if b else 0.0
    return {"gt_boxes": gt, "pred_boxes": pred, "tp": tp, "fp": fp, "fn": fn, "id_switches": idsw,
            "fragmentations": frag, "idtp": idtp, "idfp": pred - idtp, "idfn": gt - idtp,
            "idp": div(idtp, pred), "idr": div(idtp, gt), "idf1": div(2 * idtp, gt + pred),
            "mota": round(1 - (fn + fp + idsw) / gt, 4) if gt else 0.0,
            "precision": div(tp, pred), "recall": div(tp, gt)}


def evaluate_class(gt_rows, pred_rows, thr: float = 0.5) -> dict[str, Any]:
    """Evaluate one class. Returns raw per-track and per-prediction records."""
    gt_f, pr_f = defaultdict(list), defaultdict(list)
    for r in gt_rows:
        gt_f[r["frame_number"]].append(r)
    for r in pred_rows:
        pr_f[r["frame_number"]].append(r)

    overlap: Counter = Counter()
    last_match: dict[int, int] = {}
    prev_frame: dict[int, int] = {}
    was_matched: dict[int, bool] = {}
    ever: set[int] = set()
    tracks: dict[int, dict[str, Any]] = {}
    matches: list[dict[str, Any]] = []
    unmatched_pred: list[dict[str, Any]] = []

    for f in sorted(set(gt_f) | set(pr_f)):
        gt, pr = gt_f.get(f, []), pr_f.get(f, [])
        ious = iou_matrix(boxes(gt), boxes(pr))
        valid = ious >= thr
        score = ious.copy()
        for i, j in zip(*np.nonzero(valid)):
            g, p = gt[i]["gt_track_id"], pr[j]["track_id"]
            overlap[(g, p)] += 1
            if prev_frame.get(g) == p:
                score[i, j] += 1000.0
        pairs = dict(max_assignment(score, valid))
        prev_frame = {}
        for i, g_row in enumerate(gt):
            g = g_row["gt_track_id"]
            t = tracks.setdefault(g, {"gt_track_id": g, "class_name": g_row["class_name"],
                                      "first_frame": f, "gt_frames": 0, "matched_frames": 0,
                                      "id_switches": 0, "fragmentations": 0, "pred_ids": Counter()})
            t["gt_frames"] += 1
            t["last_frame"] = f
            if i in pairs:
                j = pairs[i]
                p = pr[j]["track_id"]
                switch = g in last_match and last_match[g] != p
                frag = g in ever and not was_matched.get(g, True)
                t["matched_frames"] += 1
                t["id_switches"] += switch
                t["fragmentations"] += frag
                t["pred_ids"][p] += 1
                last_match[g] = prev_frame[g] = p
                ever.add(g)
                matches.append({"frame_number": f, "class_name": g_row["class_name"], "gt_track_id": g,
                                "pred_track_id": p, "iou": round(float(ious[i, j]), 4),
                                "id_switch": int(switch), "fragmentation": int(frag)})
            was_matched[g] = i in pairs
        used = set(pairs.values())
        unmatched_pred += [p for j, p in enumerate(pr) if j not in used]

    g_ids, p_ids = sorted(tracks), sorted({r["track_id"] for r in pred_rows})
    gi, pi = {g: i for i, g in enumerate(g_ids)}, {p: i for i, p in enumerate(p_ids)}
    mat = np.zeros((len(g_ids), len(p_ids)))
    for (g, p), c in overlap.items():
        mat[gi[g], pi[p]] = c
    assigned = {g_ids[i]: (p_ids[j], int(mat[i, j])) for i, j in max_assignment(mat, mat > 0)}
    for g, t in tracks.items():
        p, c = assigned.get(g, (None, 0))
        t["assigned_pred_track_id"], t["idtp"] = p, c
        t["coverage"] = round(t["matched_frames"] / t["gt_frames"], 4)
    return {"tracks": tracks, "matches": matches, "unmatched_pred": unmatched_pred,
            "pred_counts": Counter(r["track_id"] for r in pred_rows)}


def summarize(result, gt_ids=None, pred_ids=None) -> dict[str, Any]:
    tracks = [t for g, t in result["tracks"].items() if gt_ids is None or g in gt_ids]
    counts = result["pred_counts"] if pred_ids is None else {p: c for p, c in result["pred_counts"].items() if p in pred_ids}
    s = lambda k: sum(t[k] for t in tracks)
    gt, tp, pred = s("gt_frames"), s("matched_frames"), sum(counts.values())
    fp = sum(1 for r in result["unmatched_pred"] if r["track_id"] in counts)
    if gt_ids is not None:
        pred = tp + fp  # matches of an attributed prediction to another subgroup are excluded
    out = _scores(gt, pred, tp, fp, gt - tp, s("id_switches"), s("fragmentations"), s("idtp"))
    cov = [t["matched_frames"] / t["gt_frames"] for t in tracks]
    out.update({"gt_tracks": len(tracks), "pred_tracks": len(counts),
                "gt_tracks_matched": sum(c > 0 for c in cov),
                "mean_coverage": round(sum(cov) / len(cov), 4) if cov else 0.0,
                "mostly_tracked": sum(c >= 0.8 for c in cov), "mostly_lost": sum(c <= 0.2 for c in cov)})
    return out


def _pool(parts: list[dict[str, Any]]) -> dict[str, Any]:
    s = lambda k: sum(p[k] for p in parts)
    out = _scores(s("gt_boxes"), s("pred_boxes"), s("tp"), s("fp"), s("fn"), s("id_switches"), s("fragmentations"), s("idtp"))
    for k in ("gt_tracks", "pred_tracks", "gt_tracks_matched", "mostly_tracked", "mostly_lost"):
        out[k] = s(k)
    n = out["gt_tracks"]
    out["mean_coverage"] = round(sum(p["mean_coverage"] * p["gt_tracks"] for p in parts) / n, 4) if n else 0.0
    return out


def attribute_predictions(result, groups) -> dict[int, str]:
    votes: dict[int, Counter] = defaultdict(Counter)
    for m in result["matches"]:
        votes[m["pred_track_id"]][groups[m["gt_track_id"]]] += 1
    return {p: v.most_common(1)[0][0] for p, v in votes.items()}


def gap_analysis(gt_rows, pred_rows, result, window: int = 30, thr: float = 0.5) -> list[dict[str, Any]]:
    """Describe tracker behaviour around each gap in the ground truth."""
    by_gt = defaultdict(dict)
    matched_pred = set()
    for m in result["matches"]:
        by_gt[m["gt_track_id"]][m["frame_number"]] = m["pred_track_id"]
        matched_pred.add((m["frame_number"], m["pred_track_id"]))
    pred_f = defaultdict(list)
    for r in pred_rows:
        pred_f[r["frame_number"]].append(r)
    out = []
    for gap in find_gaps(gt_rows):
        g, a, b = gap["gt_track_id"], gap["last_before"], gap["first_after"]
        seq = by_gt.get(g, {})
        before = [f for f in seq if a - window < f <= a]
        after = [f for f in seq if b <= f < b + window]
        id_before = seq[max(before)] if before else None
        id_after = seq[min(after)] if after else None
        prev_any = [f for f in seq if f <= a]
        next_any = [f for f in seq if f >= b]
        spanning = bool(prev_any and next_any and seq[max(prev_any)] != seq[min(next_any)])
        box_a, box_b = boxes([gap["box_before"]]), boxes([gap["box_after"]])
        in_gap_fp = held = 0
        for f in range(a + 1, b):
            w = (f - a) / (b - a)
            interp = (1 - w) * box_a + w * box_b
            rows = pred_f.get(f, [])
            held += any(r["track_id"] == id_before for r in rows) if id_before is not None else 0
            if rows:
                ious = iou_matrix(interp, boxes(rows))[0]
                in_gap_fp += sum(1 for r, v in zip(rows, ious) if v >= thr and (f, r["track_id"]) not in matched_pred)
        if id_before is None and id_after is None:
            outcome = "not tracked on either side"
        elif id_before is None:
            outcome = "not tracked before gap"
        elif id_after is None:
            outcome = "not tracked after gap"
        else:
            outcome = "identity kept" if id_before == id_after else "identity changed"
        out.append({"gt_track_id": g, "gap_start_frame": a + 1, "gap_end_frame": b - 1,
                    "gap_frames": gap["gap_frames"], "pred_id_before": id_before, "pred_id_after": id_after,
                    "outcome": outcome, "id_switch_spanning_gap": int(spanning),
                    "recovery_delay_frames": (min(next_any) - b) if next_any else None,
                    "frames_prior_id_present_in_gap": held, "fp_near_interpolated_position": in_gap_fp})
    return out


def split_at_gaps(gt_rows):
    """Give each contiguous segment its own synthetic ID (evaluation-only sensitivity check)."""
    out = []
    for tid, rows in _by_track(gt_rows).items():
        seg, prev = 0, None
        for r in rows:
            if prev is not None and r["frame_number"] - prev > 1:
                seg += 1
            prev = r["frame_number"]
            out.append({**r, "gt_track_id": tid + 100000 * seg})
    return out


def evaluate_tracking(gt_rows, pred_rows, thr: float = 0.5, min_displacement: float = 50.0) -> dict[str, Any]:
    groups = classify_tracks(gt_rows, min_displacement)
    sel = lambda rows, c: [r for r in rows if r["class_name"] == c]
    res = {c: evaluate_class(sel(gt_rows, c), sel(pred_rows, c), thr) for c in ("person", "car")}
    summary = {c: summarize(res[c]) for c in res}
    summary["overall"] = _pool([summary["person"], summary["car"]])

    owner = attribute_predictions(res["car"], groups)
    for name in ("moving_car", "stationary_car"):
        summary[name] = summarize(res["car"], {g for g, k in groups.items() if k == name},
                                  {p for p, k in owner.items() if k == name})
    summary["car_unattributed"] = {
        "pred_tracks": sum(1 for p in res["car"]["pred_counts"] if p not in owner),
        "fp": sum(c for p, c in res["car"]["pred_counts"].items() if p not in owner)}

    gaps = gap_analysis(sel(gt_rows, "person"), sel(pred_rows, "person"), res["person"], thr=thr)
    gapped = {g["gt_track_id"] for g in gaps}
    person_owner = attribute_predictions(res["person"], {g: ("gapped" if g in gapped else "continuous") for g in groups})
    for name in ("gapped", "continuous"):
        ids = {g for g in res["person"]["tracks"] if (g in gapped) == (name == "gapped")}
        summary[f"person_{name}"] = summarize(res["person"], ids, {p for p, k in person_owner.items() if k == name})
    summary["person_gaps_split"] = summarize(evaluate_class(split_at_gaps(sel(gt_rows, "person")), sel(pred_rows, "person"), thr))

    per_track = []
    for c in res:
        for g, t in sorted(res[c]["tracks"].items()):
            row = {k: v for k, v in t.items() if k != "pred_ids"}
            row.update(group=groups[g], distinct_pred_ids=len(t["pred_ids"]),
                       pred_ids=";".join(f"{p}:{n}" for p, n in t["pred_ids"].most_common()))
            per_track.append(row)
    return {"iou_threshold": thr, "moving_car_min_displacement_px": min_displacement,
            "definitions": DEFINITIONS, "summary": summary, "gaps": gaps, "per_track": per_track,
            "matches": res["person"]["matches"] + res["car"]["matches"]}
