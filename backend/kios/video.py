"""M1 reconstruction for a KIOS sequence using the existing reconstructor."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.kios.config import KiosConfig, timing_metadata
from backend.kios.io_utils import write_json
from backend.video.video_reconstructor import VideoReconstructor


class KiosReconstructor(VideoReconstructor):
    """Writes a fixed sequence name and refuses to silently skip frames."""

    def __init__(self, frames_dir: Path, output_dir: Path, sequence_id: str, fps: float):
        super().__init__(frames_dir, output_dir, fps=fps)
        self.sequence_id = sequence_id

    def reconstruct(self, frames_dir: Path) -> dict[str, Any]:
        result = self.reconstruct_sequence(frames_dir)
        if result.get("output_path"):
            target = self.output_dir / f"{self.sequence_id}.mp4"
            Path(result["output_path"]).replace(target)
            result["output_path"] = str(target)
            result["sequence"] = self.sequence_id
        return result


def _small(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)


def verify_alignment(video: Path, frames: list[dict[str, Any]], samples: int = 8) -> dict[str, Any]:
    """Check that sampled video frames match their source JPEG better than a distant one."""
    n = len(frames)
    picks = sorted({round(i * (n - 1) / max(samples - 1, 1)) for i in range(samples)})
    capture = cv2.VideoCapture(str(video))
    decoded, count = {}, 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if count in picks:
            decoded[count] = _small(image)
        count += 1
    capture.release()
    checks = []
    for i in picks:
        if i not in decoded:
            continue
        same = float(np.abs(decoded[i] - _small(cv2.imread(str(frames[i]["image_path"])))).mean())
        other_i = (i + n // 2) % n
        other = float(np.abs(decoded[i] - _small(cv2.imread(str(frames[other_i]["image_path"])))).mean())
        checks.append({"frame_number": i + 1, "diff_same": round(same, 3), "diff_other": round(other, 3)})
    ok = count == n and len(checks) == len(picks) and all(c["diff_same"] < c["diff_other"] for c in checks)
    return {"decoded_frames": count, "aligned": ok, "checks": checks}


def reconstruct(config: KiosConfig, frames: list[dict[str, Any]]) -> dict[str, Any]:
    out = config.output_dir / "videos"
    started = time.perf_counter()
    result = KiosReconstructor(config.frames_dir, out, config.sequence_id, config.playback_fps).reconstruct(config.frames_dir)
    if result.get("status") != "success" or result.get("frames_written") != len(frames):
        raise RuntimeError(f"Reconstruction failed: {result}")
    if (result["output_width"], result["output_height"]) != (config.width, config.height):
        raise RuntimeError(f"Unexpected video size: {result['output_width']}x{result['output_height']}")
    elapsed = time.perf_counter() - started
    alignment = verify_alignment(Path(result["output_path"]), frames)
    if not alignment["aligned"]:
        raise RuntimeError(f"Video/frame alignment check failed: {alignment}")
    for key in [k for k in result if "fps" in k or "duration" in k]:
        result[f"assumed_{key}"] = result.pop(key)
    summary = {**result, "reconstruction_seconds": round(elapsed, 2), "alignment": alignment,
               "timing": timing_metadata(config)}
    write_json(out / f"{config.sequence_id}_metadata.json", summary)
    return summary
