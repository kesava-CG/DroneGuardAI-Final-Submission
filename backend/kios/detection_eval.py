"""Detection metrics for KIOS, restricted to person and car."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from backend.kios.config import CLASS_NAMES
from backend.kios.matching import boxes, iou_matrix
from backend.multiclass.evaluate_detections import match_class
from backend.multiclass.full_vidval_metrics import _average_precision


def group(rows: list[dict[str, Any]]) -> dict[tuple[int, str], list[dict[str, Any]]]:
    out: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        out[(r["frame_number"], r["class_name"])].append(r)
    return out


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def match_frame(gt: list[dict], pred: list[dict], thr: float) -> list[tuple[int, float] | None]:
    """Confidence-ordered greedy matching. Returns (gt index, iou) or None per prediction."""
    result: list[tuple[int, float] | None] = [None] * len(pred)
    if not gt or not pred:
        return result
    ious = iou_matrix(boxes(pred), boxes(gt))
    for p in sorted(range(len(pred)), key=lambda i: -pred[i]["confidence"]):
        g = int(np.argmax(ious[p]))
        if ious[p, g] >= thr:
            result[p] = (g, float(ious[p, g]))
            ious[:, g] = -1.0
    return result


def average_precision(gt_by, pred_by, frames, cls: str, thr: float) -> float:
    scored, total = [], 0
    for f in frames:
        gt, pred = gt_by.get((f, cls), []), pred_by.get((f, cls), [])
        total += len(gt)
        scored += [(p["confidence"], m is not None) for p, m in zip(pred, match_frame(gt, pred, thr))]
    if not total or not scored:
        return 0.0
    scored.sort(key=lambda s: -s[0])
    hits = np.array([s[1] for s in scored], dtype=float)
    cum = np.cumsum(hits)
    return float(_average_precision((cum / total).tolist(), (cum / np.arange(1, len(hits) + 1)).tolist()))


def evaluate_detections(gt_rows, pred_rows, frames, map_rows=None, thr: float = 0.5,
                        cross_check: bool = False) -> dict[str, Any]:
    """Per-class and pooled metrics at the operating point, plus AP from low-confidence rows."""
    frames = list(frames)
    keep = set(frames)
    gt_by = group([r for r in gt_rows if r["frame_number"] in keep])
    pred_by = group([r for r in pred_rows if r["frame_number"] in keep])
    map_by = group([r for r in (map_rows if map_rows is not None else pred_rows) if r["frame_number"] in keep])
    per_class, comparison, per_frame = {}, [], []
    for cls in CLASS_NAMES:
        tp = fp = fn = 0
        for f in frames:
            gt, pred = gt_by.get((f, cls), []), pred_by.get((f, cls), [])
            matches = match_frame(gt, pred, thr)
            hit = {m[0] for m in matches if m}
            t, a, b = len(hit), len(pred) - len(hit), len(gt) - len(hit)
            if cross_check and tuple(match_class(gt, pred, thr)) != (t, a, b):
                raise AssertionError(f"Mismatch with existing matcher at frame {f} ({cls})")
            tp, fp, fn = tp + t, fp + a, fn + b
            per_frame.append({"frame_number": f, "class_name": cls, "tp": t, "fp": a, "fn": b})
            for p, m in zip(pred, matches):
                comparison.append({"frame_number": f, "class_name": cls, "outcome": "TP" if m else "FP",
                                   "gt_track_id": gt[m[0]]["gt_track_id"] if m else None,
                                   "iou": round(m[1], 4) if m else None, "confidence": p["confidence"],
                                   **{k: p[k] for k in ("x1", "y1", "x2", "y2")}})
            for i, g in enumerate(gt):
                if i not in hit:
                    comparison.append({"frame_number": f, "class_name": cls, "outcome": "FN",
                                       "gt_track_id": g["gt_track_id"], "iou": None, "confidence": None,
                                       **{k: g[k] for k in ("x1", "y1", "x2", "y2")}})
        per_class[cls] = {"ground_truth": tp + fn, "predicted": tp + fp, "tp": tp, "fp": fp, "fn": fn,
                          **prf(tp, fp, fn), "ap50": round(average_precision(gt_by, map_by, frames, cls, thr), 4)}
    tot = {k: sum(c[k] for c in per_class.values()) for k in ("ground_truth", "predicted", "tp", "fp", "fn")}
    present = [c for c in per_class.values() if c["ground_truth"]]
    mean = lambda k: round(sum(c[k] for c in present) / len(present), 4) if present else 0.0
    return {"frames": len(frames), "iou_threshold": thr, "per_class": per_class,
            "overall": {**tot, **prf(tot["tp"], tot["fp"], tot["fn"]), "macro_f1": mean("f1"), "map50": mean("ap50")},
            "comparison": comparison, "per_frame": per_frame}


def recall_by_group(comparison, groups: dict[int, str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"ground_truth": 0, "tp": 0, "fn": 0})
    for c in comparison:
        if c["gt_track_id"] is None:
            continue
        g = out[groups[c["gt_track_id"]]]
        g["ground_truth"] += 1
        g["tp" if c["outcome"] == "TP" else "fn"] += 1
    return {k: {**v, "recall": round(v["tp"] / v["ground_truth"], 4)} for k, v in sorted(out.items())}


SELECTION_RULE = ("Highest macro-averaged F1 over person and car at the operating point; "
                  "ties broken by mAP@0.5, then by lower inference time.")


def select_config(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return max(runs, key=lambda r: (r["metrics"]["overall"]["macro_f1"], r["metrics"]["overall"]["map50"],
                                    -r["performance"]["mean_inference_ms"]))
