"""Pascal VOC parsing and frame alignment for KIOS sequences."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

from backend.kios.config import CLASS_MAP, KiosConfig

STEM_RE = re.compile(r"frame_(\d{6})")


class KiosDataError(ValueError):
    """Raised when KIOS inputs are malformed or misaligned."""


def source_index(path: str | Path) -> int:
    stem = Path(path).stem
    match = STEM_RE.fullmatch(stem)
    if not match:
        raise KiosDataError(f"Unexpected KIOS filename: {Path(path).name}")
    return int(match.group(1))


def to_frame_number(index: int) -> int:
    """0-based KIOS index -> 1-based pipeline frame number."""
    if index < 0:
        raise KiosDataError(f"Negative frame index: {index}")
    return index + 1


def to_source_index(frame_number: int) -> int:
    if frame_number < 1:
        raise KiosDataError(f"Frame numbers start at 1, got {frame_number}")
    return frame_number - 1


def map_class(label: str) -> tuple[int, str]:
    try:
        return CLASS_MAP[label]
    except KeyError:
        raise KiosDataError(f"Unmapped KIOS class: {label!r}") from None


def _text(node: ET.Element, tag: str, where: str) -> str:
    value = node.findtext(tag)
    if value is None or not value.strip():
        raise KiosDataError(f"{where}: missing <{tag}>")
    return value.strip()


def parse_voc(path: str | Path, width: int = 1920, height: int = 1080) -> list[dict[str, Any]]:
    """Parse one annotation file. The frame comes from the XML file's own stem."""
    path = Path(path)
    index = source_index(path)
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise KiosDataError(f"{path.name}: invalid XML ({exc})") from exc
    try:
        size = (int(_text(root, "size/width", path.name)), int(_text(root, "size/height", path.name)))
    except ValueError as exc:
        raise KiosDataError(f"{path.name}: invalid <size>") from exc
    if size != (width, height):
        raise KiosDataError(f"{path.name}: size {size} != {(width, height)}")

    rows, seen = [], set()
    for obj in root.findall("object"):
        label = _text(obj, "name", path.name)
        class_id, class_name = map_class(label)
        attrs = {a.findtext("name"): (a.findtext("value") or "").strip() for a in obj.iter("attribute")}
        raw_id = attrs.get("track_id", "")
        if not raw_id.isdigit():
            raise KiosDataError(f"{path.name}: missing or invalid track_id {raw_id!r}")
        gt_id = int(raw_id)
        if gt_id in seen:
            raise KiosDataError(f"{path.name}: duplicate track_id {gt_id}")
        seen.add(gt_id)
        try:
            x1, y1, x2, y2 = (float(_text(obj, f"bndbox/{k}", path.name)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except ValueError as exc:
            raise KiosDataError(f"{path.name}: invalid box for track {gt_id}") from exc
        if not all(map(math.isfinite, (x1, y1, x2, y2))) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise KiosDataError(f"{path.name}: invalid box {(x1, y1, x2, y2)} for track {gt_id}")
        rows.append({
            "frame_number": to_frame_number(index), "source_frame_index": index,
            "gt_track_id": gt_id, "source_label": label, "class_id": class_id,
            "class_name": class_name, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "is_keyframe": int(attrs.get("keyframe", "").lower() == "true"),
        })
    return rows


def _collect(folder: Path, suffix: str) -> dict[int, Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise KiosDataError(f"Folder not found: {folder}")
    found = {}
    for path in folder.iterdir():
        if path.suffix.lower() != suffix:
            raise KiosDataError(f"Unexpected file in {folder.name}/: {path.name}")
        found[source_index(path)] = path
    return found


def check_alignment(frames_dir: Path, annotations_dir: Path, expected: int | None = None) -> dict[str, Any]:
    """Report gaps and mismatches without raising."""
    images, anns = _collect(frames_dir, ".jpg"), _collect(annotations_dir, ".xml")
    present = set(images) | set(anns)
    end = expected if expected is not None else (max(present) + 1 if present else 0)
    want = set(range(end))
    report = {
        "expected_frames": end, "image_count": len(images), "annotation_count": len(anns),
        "missing_images": sorted(want - set(images)), "missing_annotations": sorted(want - set(anns)),
        "unexpected_images": sorted(set(images) - want), "unexpected_annotations": sorted(set(anns) - want),
    }
    report["aligned"] = end > 0 and not any(v for v in report.values() if isinstance(v, list))
    return report


def load_sequence(config: KiosConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Return (frame table, ground-truth rows, validation summary). Raises on any problem."""
    report = check_alignment(config.frames_dir, config.annotations_dir, config.expected_frames)
    if not report["aligned"]:
        problems = {k: v[:10] for k, v in report.items() if isinstance(v, list) and v}
        raise KiosDataError(f"Frame/annotation alignment failed: {problems or 'no frames'}")
    images, anns = _collect(config.frames_dir, ".jpg"), _collect(config.annotations_dir, ".xml")
    frames, gt = [], []
    for index in sorted(images):
        rows = parse_voc(anns[index], config.width, config.height)
        counts = Counter(r["class_name"] for r in rows)
        frames.append({
            "frame_number": to_frame_number(index), "source_frame_index": index,
            "image_file": images[index].name, "annotation_file": anns[index].name,
            "image_path": images[index], "width": config.width, "height": config.height,
            "gt_person_count": counts["person"], "gt_car_count": counts["car"],
        })
        gt.extend(rows)

    track_class: dict[int, str] = {}
    for r in gt:
        if track_class.setdefault(r["gt_track_id"], r["class_name"]) != r["class_name"]:
            raise KiosDataError(f"Ground-truth track {r['gt_track_id']} changes class")
    boxes = dict(Counter(r["class_name"] for r in gt))
    if config.expected_boxes and boxes != config.expected_boxes:
        raise KiosDataError(f"Box counts {boxes} != expected {config.expected_boxes}")
    if config.expected_tracks is not None and len(track_class) != config.expected_tracks:
        raise KiosDataError(f"Track count {len(track_class)} != expected {config.expected_tracks}")
    report.update(box_counts=boxes, gt_tracks=len(track_class),
                  gt_tracks_per_class=dict(Counter(track_class.values())),
                  gt_track_id_range=[min(track_class), max(track_class)] if track_class else [])
    return frames, gt, report
