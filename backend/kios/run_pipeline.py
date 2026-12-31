"""KIOS pilot runner.

    python -m backend.kios.run_pipeline compare   # 100-frame 640 vs 1280 comparison
    python -m backend.kios.run_pipeline full      # full sequence with the selected size
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from backend.kios import config as C
from backend.kios import inference
from backend.kios.adapter import load_sequence
from backend.kios.config import KiosConfig
from backend.kios.detection_eval import SELECTION_RULE, evaluate_detections, recall_by_group, select_config
from backend.kios.index import extend_index, metric_rows, run_downstream
from backend.kios.io_utils import (DETECTION_FIELDS, GT_FIELDS, TRACKING_FIELDS, read_csv, read_json,
                                   relabel_summary, write_csv, write_json)
from backend.kios.tracking_eval import classify_tracks, evaluate_tracking
from backend.kios.video import reconstruct

FRAME_FIELDS = ["frame_number", "source_frame_index", "image_file", "annotation_file", "width", "height",
                "gt_person_count", "gt_car_count"]


def sample_frames(total: int, count: int = 100) -> list[int]:
    """Evenly spaced 1-based frame numbers across the whole clip."""
    count = min(count, total)
    return sorted({1 + round(i * (total - 1) / max(count - 1, 1)) for i in range(count)})


def ensure_video(config: KiosConfig, frames) -> tuple[Path, dict[str, Any]]:
    folder = config.output_dir / "videos"
    video, meta = folder / f"{config.sequence_id}.mp4", folder / f"{config.sequence_id}_metadata.json"
    if video.is_file() and meta.is_file():
        info = read_json(meta)
        if info.get("frames_written") == len(frames) and info.get("alignment", {}).get("aligned"):
            return video, info
    return video, reconstruct(config, frames)


def _cached_detect(path: Path, video, config, imgsz, conf, wanted=None):
    perf_path = path.with_name(path.stem + "_performance.json")
    if path.is_file() and perf_path.is_file():
        perf = read_json(perf_path)
        if (perf["imgsz"], perf["conf"], perf["nms_iou"]) == (imgsz, conf, config.nms_iou):
            return read_csv(path), perf
    rows, perf = inference.detect(video, config, imgsz, conf, wanted)
    write_csv(path, rows, DETECTION_FIELDS)
    write_json(perf_path, perf)
    return rows, perf


def _headline(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if k not in ("comparison", "per_frame")}


def _det_rows(run: str, ev, perf) -> list[tuple]:
    rows = metric_rows(run, "detection", "overall", ev["overall"]) + metric_rows(run, "performance", "detection", perf)
    for cls, m in ev["per_class"].items():
        rows += metric_rows(run, "detection", cls, m)
    return rows


def compare(config: KiosConfig, sizes=(640, 1280), count: int = 100) -> dict[str, Any]:
    frames, gt, _ = load_sequence(config)
    video, _ = ensure_video(config, frames)
    sample = sample_frames(len(frames), count)
    out = config.output_dir / "comparison"
    runs, table = [], []
    for size in sizes:
        det, perf = _cached_detect(out / f"imgsz{size}_detections.csv", video, config, size, config.conf, set(sample))
        low, low_perf = _cached_detect(out / f"imgsz{size}_map_detections.csv", video, config, size, config.map_conf, set(sample))
        ev = _headline(evaluate_detections(gt, det, sample, low, config.eval_iou, cross_check=True))
        runs.append({"imgsz": size, "metrics": ev, "performance": perf, "map_pass_performance": low_perf})
        for scope, m in [*ev["per_class"].items(), ("overall", ev["overall"])]:
            table.append({"imgsz": size, "scope": scope, **m, "mean_inference_ms": perf["mean_inference_ms"],
                          "processing_fps": perf["processing_fps"]})
    best = select_config(runs)
    stable = all(r["performance"]["frames"] == len(sample) and r["performance"]["detections"] > 0 for r in runs)
    result = {"sampling": f"{len(sample)} evenly spaced frames across the clip, identical for every size",
              "frames": sample, "conf": config.conf, "nms_iou": config.nms_iou, "map_conf": config.map_conf,
              "selection_rule": SELECTION_RULE, "selected_imgsz": best["imgsz"], "stable": stable,
              "environment": inference.environment(), "runs": runs}
    write_csv(out / "comparison.csv", table)
    write_json(out / "comparison.json", result)
    return result


def full(config: KiosConfig, render: bool = True) -> dict[str, Any]:
    from backend.kios.viewer import build_viewer

    out, seq = config.output_dir, config.sequence_id
    comparison = read_json(out / "comparison" / "comparison.json")
    if not comparison.get("stable"):
        raise RuntimeError("The comparison run was not stable; full evaluation aborted")
    size = comparison["selected_imgsz"]
    timing: dict[str, float] = {}

    def timed(name, fn, *a, **k):
        t0 = time.perf_counter()
        value = fn(*a, **k)
        timing[name] = round(time.perf_counter() - t0, 2)
        print(f"{name}: {timing[name]} s", flush=True)
        return value

    frames, gt, validation = timed("adapter", load_sequence, config)
    video, video_info = ensure_video(config, frames)
    timing["reconstruction"] = video_info["reconstruction_seconds"]
    n = len(frames)
    write_csv(out / "metadata" / f"{seq}_frames.csv", frames, FRAME_FIELDS)
    write_csv(out / "ground_truth" / f"{seq}_ground_truth.csv", gt, GT_FIELDS)

    det_csv = out / "detections" / f"{seq}_detections.csv"
    det, perf = _cached_detect(det_csv, video, config, size, config.conf)
    low, low_perf = _cached_detect(out / "detections" / f"{seq}_map_detections.csv", video, config, size, config.map_conf)
    if perf["frames"] != n or low_perf["frames"] != n:
        raise RuntimeError("Detection did not cover every frame")
    timing["detection"], timing["detection_map_pass"] = perf["wall_s"], low_perf["wall_s"]

    tracks, trk_info = inference.track(det, n, config)
    timing["tracking"] = trk_info["wall_s"]
    trk_csv = write_csv(out / "tracking" / f"{seq}_tracking.csv", tracks, TRACKING_FIELDS)

    dev = timed("detection_evaluation", evaluate_detections, gt, det, range(1, n + 1), low, config.eval_iou)
    groups = classify_tracks(gt, config.moving_car_min_displacement_px)
    det_summary = {**_headline(dev), "recall_by_group": recall_by_group(dev["comparison"], groups),
                   "recall_moving_cars": recall_by_group(dev["comparison"], {g: f"gt_{g}" if k == "moving_car" else k for g, k in groups.items()})}
    det_summary["recall_moving_cars"] = {k: v for k, v in det_summary["recall_moving_cars"].items() if k.startswith("gt_")}
    tev = timed("tracking_evaluation", evaluate_tracking, gt, tracks, config.eval_iou, config.moving_car_min_displacement_px)
    trk_summary = {k: v for k, v in tev.items() if k not in ("matches", "per_track")}
    trk_summary["moving_cars"] = [t for t in tev["per_track"] if t["group"] == "moving_car"]

    ev = out / "evaluation"
    write_json(ev / "detection_metrics.json", det_summary)
    write_csv(ev / "detection_comparison.csv", dev["comparison"])
    write_csv(ev / "detection_per_frame.csv", dev["per_frame"])
    write_json(ev / "tracking_metrics.json", trk_summary)
    write_csv(ev / "tracking_per_gt_track.csv", tev["per_track"])
    write_csv(ev / "tracking_matches.csv", tev["matches"])
    write_csv(ev / "person_gap_analysis.csv", tev["gaps"])

    down = timed("telemetry_alerts_index", run_downstream, config, video, det_csv, trk_csv, n)
    if render:
        timed("render", inference.render, video, out / "tracking" / f"{seq}_tracking.mp4", tracks, config, n)

    rows = _det_rows(f"full_{size}", det_summary, perf)
    rows += metric_rows(f"full_{size}", "performance", "detection_map_pass", low_perf)
    rows += metric_rows(f"full_{size}", "performance", "tracking", trk_info)
    rows += metric_rows(f"full_{size}", "performance", "stage_seconds", timing)
    for k, m in det_summary["recall_by_group"].items():
        rows += metric_rows(f"full_{size}", "detection_group", k, m)
    for k, m in tev["summary"].items():
        rows += metric_rows(f"full_{size}", "tracking", k, m)
    for r in comparison["runs"]:
        rows += _det_rows(f"compare_{r['imgsz']}", r["metrics"], r["performance"])

    run_meta = {"selected_imgsz": size, "selection_rule": SELECTION_RULE, "fps_notice": C.FPS_NOTICE,
                "assumed_playback_fps": config.playback_fps, "detector": perf, "tracker": trk_info,
                "environment": comparison["environment"], "validation": validation}
    db = Path(down["index"]["database_path"])
    index = extend_index(db, config, frames, gt, dev, tev, rows, run_meta)
    relabel_summary(down["index"]["summary_csv"], {"database_bytes": index["bytes"]})
    write_json(out / "metadata" / f"{seq}_metadata.json", {**C.dataset_metadata(config), "run": run_meta})

    report = {"metadata": C.dataset_metadata(config), "validation": validation, "selected_imgsz": size,
              "environment": comparison["environment"], "comparison": comparison, "detection": det_summary,
              "detection_performance": perf, "map_pass_performance": low_perf, "tracker": trk_info,
              "tracking": trk_summary, "demo_alerts": {"total": down["alerts"]["alerts_total"],
                                                       "by_type": down["alerts"]["alerts_by_event_type"]},
              "index": index, "stage_seconds": timing}
    write_json(out / "report.json", report)
    build_viewer(config, report, frames, gt, tracks, dev["comparison"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["compare", "full"])
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    config = KiosConfig()
    if args.stage == "compare":
        result = compare(config)
        for r in result["runs"]:
            print(r["imgsz"], r["metrics"], r["performance"])
        print("Selected imgsz:", result["selected_imgsz"], "| stable:", result["stable"])
    else:
        full(config, render=not args.no_render)
        print("Report:", config.output_dir / "report.json")


if __name__ == "__main__":
    main()
