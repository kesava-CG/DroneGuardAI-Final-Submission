"""M2 detection and M3 tracking for KIOS. This module never reads ground truth."""

from __future__ import annotations

import os
import platform
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from backend.kios.config import FPS_NOTICE, TARGET_CLASSES, WEIGHTS_PATH, KiosConfig, playback_timestamp
from backend.kios.io_utils import DETECTION_FIELDS, TRACKING_FIELDS
from backend.multiclass.class_safe_ids import assert_class_consistent, assign_class_safe_ids


def environment() -> dict[str, Any]:
    import torch
    import ultralytics
    from ultralytics.utils.cpu import CPUInfo
    return {"cpu": CPUInfo.name(), "logical_cores": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "device": "cpu", "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "ultralytics": ultralytics.__version__, "opencv": cv2.__version__,
            "model": WEIGHTS_PATH.name}


def load_model():
    from ultralytics import YOLO
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"YOLO11n weights not found: {WEIGHTS_PATH}")
    model = YOLO(str(WEIGHTS_PATH))
    for cid, name in TARGET_CLASSES.items():
        if model.names[cid] != name:
            raise RuntimeError(f"Model class {cid} is {model.names[cid]!r}, expected {name!r}")
    return model


def iter_frames(video: Path, wanted: set[int] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    last = max(wanted) if wanted else None
    n = 0
    try:
        while last is None or n < last:
            ok, image = capture.read()
            if not ok:
                break
            n += 1
            if wanted is None or n in wanted:
                yield n, image
    finally:
        capture.release()


def _predict(model, image, imgsz: int, conf: float, iou: float):
    return model.predict(source=image, imgsz=imgsz, conf=conf, iou=iou, classes=list(TARGET_CLASSES),
                         device="cpu", verbose=False)[0]


def _rows(result, frame_number: int) -> list[dict[str, Any]]:
    rows = []
    for x1, y1, x2, y2, conf, cid in result.boxes.data.cpu().numpy()[:, :6].tolist():
        if int(cid) in TARGET_CLASSES:
            rows.append({"frame_number": frame_number, "class_id": int(cid), "class_name": TARGET_CLASSES[int(cid)],
                         "confidence": round(conf, 6), "x1": round(x1, 2), "y1": round(y1, 2),
                         "x2": round(x2, 2), "y2": round(y2, 2)})
    return rows


def detect(video: Path, config: KiosConfig, imgsz: int, conf: float,
           wanted: set[int] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model = load_model()
    for _, image in iter_frames(video, {1}):
        for _ in range(3):  # warm-up, excluded from timing
            _predict(model, image, imgsz, conf, config.nms_iou)
    rows, times = [], []
    started = time.perf_counter()
    for n, image in iter_frames(video, wanted):
        t0 = time.perf_counter()
        result = _predict(model, image, imgsz, conf, config.nms_iou)
        times.append(time.perf_counter() - t0)
        rows += _rows(result, n)
        if len(times) % 100 == 0:
            print(f"  imgsz={imgsz} conf={conf}: {len(times)} frames", flush=True)
    elapsed = time.perf_counter() - started
    if not times or (wanted and len(times) != len(wanted)):
        raise RuntimeError(f"Detection processed {len(times)} frames")
    ms = np.array(times) * 1000
    return rows, {"imgsz": imgsz, "conf": conf, "nms_iou": config.nms_iou, "frames": len(times),
                  "detections": len(rows), "mean_inference_ms": round(float(ms.mean()), 2),
                  "median_inference_ms": round(float(np.median(ms)), 2),
                  "p95_inference_ms": round(float(np.percentile(ms, 95)), 2),
                  "total_inference_s": round(float(sum(times)), 2), "wall_s": round(elapsed, 2),
                  "processing_fps": round(len(times) / sum(times), 2),
                  "wall_fps": round(len(times) / elapsed, 2)}


def tracker_settings() -> dict[str, Any]:
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml
    return dict(YAML.load(check_yaml("bytetrack.yaml")))


def track(detections: list[dict[str, Any]], num_frames: int, config: KiosConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one independent ByteTrack instance per class over detector output only."""
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    for d in detections:
        if set(d) - set(DETECTION_FIELDS):
            raise ValueError(f"Tracker input may contain detector fields only, got {sorted(set(d) - set(DETECTION_FIELDS))}")
    settings = tracker_settings()
    by_frame = defaultdict(list)
    for d in detections:
        by_frame[(d["frame_number"], d["class_id"])].append([d[k] for k in ("x1", "y1", "x2", "y2", "confidence", "class_id")])
    trackers = {cid: BYTETracker(IterableSimpleNamespace(**settings)) for cid in TARGET_CLASSES}
    out, dropped = [], 0
    started = time.perf_counter()
    for n in range(1, num_frames + 1):
        for cid, tracker in trackers.items():
            data = np.array(by_frame.get((n, cid), []), dtype=np.float32).reshape(-1, 6)
            for x1, y1, x2, y2, tid, conf, _, _ in tracker.update(Boxes(data, (config.height, config.width))).tolist():
                x1, x2 = (round(min(max(v, 0.0), config.width), 2) for v in (x1, x2))
                y1, y2 = (round(min(max(v, 0.0), config.height), 2) for v in (y1, y2))
                if x2 <= x1 or y2 <= y1:
                    dropped += 1
                    continue
                out.append({"frame_number": n, "timestamp": playback_timestamp(n, config.playback_fps),
                            "track_id": int(tid), "tracker_id": int(tid), "class_name": TARGET_CLASSES[cid],
                            "confidence": round(conf, 4), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    elapsed = time.perf_counter() - started
    report = assign_class_safe_ids(out)
    assert_class_consistent(out)
    out.sort(key=lambda r: (r["frame_number"], r["track_id"]))
    per_class = {name: len({r["track_id"] for r in out if r["class_name"] == name}) for name in TARGET_CLASSES.values()}
    return [{k: r[k] for k in TRACKING_FIELDS} for r in out], {
        "tracker": "ByteTrack (Ultralytics), one instance per class", "settings": settings,
        "input_conf": config.conf, "frames": num_frames, "observations": len(out),
        "unique_pred_ids": report["unique_safe_ids"], "unique_pred_ids_per_class": per_class,
        "class_safe_remap": report["remapped"], "degenerate_boxes_dropped": dropped,
        "ground_truth_used": False, "wall_s": round(elapsed, 2),
        "processing_fps": round(num_frames / elapsed, 1) if elapsed else None}


def render(video: Path, target: Path, rows: list[dict[str, Any]], config: KiosConfig, total: int) -> None:
    """Write an annotated video carrying the frame number and the playback notice."""
    colors = {"person": (0, 220, 255), "car": (0, 200, 0)}
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[r["frame_number"]].append(r)
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), config.playback_fps, (config.width, config.height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write {target}")
    font = cv2.FONT_HERSHEY_SIMPLEX
    for n, image in iter_frames(video):
        for r in by_frame.get(n, []):
            c = colors[r["class_name"]]
            x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
            cv2.rectangle(image, (x1, y1), (x2, y2), c, 2)
            label = f"{r['class_name']} #{r['track_id']}" if "track_id" in r else f"{r['class_name']} {r['confidence']:.2f}"
            cv2.putText(image, label, (x1, max(y1 - 4, 12)), font, 0.45, c, 1, cv2.LINE_AA)
        cv2.rectangle(image, (0, config.height - 56), (config.width, config.height), (0, 0, 0), -1)
        cv2.putText(image, f"Frame {n}/{total}  |  KIOS dataset, CC BY 4.0, doi:10.5281/zenodo.21216709 (modified)",
                    (10, config.height - 34), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(image, FPS_NOTICE, (10, config.height - 10), font, 0.6, (0, 220, 255), 1, cv2.LINE_AA)
        writer.write(image)
    writer.release()
