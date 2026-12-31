"""Offline H.264 encoding of the KIOS frames and MP4 inspection."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

from backend.kios_sim.schema import PLAYBACK_FPS

GOP = 12


def find_ffmpeg() -> str:
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            raise RuntimeError("FFmpeg is required for encoding. Set FFMPEG or put ffmpeg on PATH.") from None
    return exe


def encode(frames_dir: Path, target: Path, crf: int = 27, scale: str | None = None) -> Path:
    """Encode every source JPEG, one video frame each, with no overlays."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.mp4")
    vf = "scale=" + (f"{scale}:" if scale else "") + "in_range=pc:out_range=tv,format=yuv420p"
    subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(int(PLAYBACK_FPS)),
                    "-start_number", "0", "-i", str(Path(frames_dir) / "frame_%06d.jpg"), "-vf", vf,
                    "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-profile:v", "high",
                    "-pix_fmt", "yuv420p", "-g", str(GOP), "-keyint_min", str(GOP), "-sc_threshold", "0",
                    "-bf", "0", "-movflags", "+faststart", "-an", str(tmp)], check=True)
    tmp.replace(target)
    return target


def _boxes(buf: bytes, start: int, end: int):
    while start + 8 <= end:
        size, kind = struct.unpack(">I4s", buf[start:start + 8])
        head = 8
        if size == 1:
            size, head = struct.unpack(">Q", buf[start + 8:start + 16])[0], 16
        elif size == 0:
            size = end - start
        if size < head:
            return
        yield kind.decode("latin-1"), start + head, start + size
        start += size


def _find(buf, start, end, path):
    for kind, a, b in _boxes(buf, start, end):
        if kind == path[0]:
            return (a, b) if len(path) == 1 else _find(buf, a, b, path[1:])
    return None


def _read_moov(path: Path):
    """List top-level boxes and load only the metadata box."""
    total, top, moov, pos = path.stat().st_size, [], b"", 0
    with path.open("rb") as f:
        while pos + 8 <= total:
            f.seek(pos)
            head = f.read(16)
            size, kind = struct.unpack(">I4s", head[:8])
            if size == 1:
                size = struct.unpack(">Q", head[8:16])[0]
            elif size == 0:
                size = total - pos
            if size < 8 or pos + size > total:
                break
            top.append(kind.decode("latin-1"))
            if kind == b"moov":
                f.seek(pos)
                moov = f.read(size)
            pos += size
    return top, moov, total


def inspect_mp4(path: Path) -> dict[str, Any]:
    """Read codec, pixel format, atom order, frame count and keyframe spacing without FFmpeg."""
    top, buf, total = _read_moov(Path(path))
    stbl = _find(buf, 0, len(buf), ["moov", "trak", "mdia", "minf", "stbl"])
    if not stbl:
        raise ValueError("No video sample table found")
    a, b = _find(buf, *stbl, ["stsd"])
    codec = buf[a + 12:a + 16].decode("latin-1")
    width, height = struct.unpack(">HH", buf[a + 40:a + 44])
    s, _ = _find(buf, *stbl, ["stsz"])
    frames = struct.unpack(">I", buf[s + 8:s + 12])[0]
    sync = _find(buf, *stbl, ["stss"])
    keys = list(range(1, frames + 1))
    if sync:
        n = struct.unpack(">I", buf[sync[0] + 4:sync[0] + 8])[0]
        keys = list(struct.unpack(f">{n}I", buf[sync[0] + 8:sync[0] + 8 + 4 * n]))
    gaps = [y - x for x, y in zip(keys, keys[1:] + [frames + 1])]
    cfg = _find(buf, a + 8 + 86, b, ["avcC"])
    pix = None
    if cfg:
        c = buf[cfg[0]:cfg[1]]
        profile = c[1]
        if profile in (66, 77, 88):
            pix = "yuv420p"
        elif profile == 100:
            # High profile extension after the parameter sets: chroma_format, bit depths.
            i = 6
            for _ in range(c[5] & 31):
                i += 2 + struct.unpack(">H", c[i:i + 2])[0]
            n, i = c[i], i + 1
            for _ in range(n):
                i += 2 + struct.unpack(">H", c[i:i + 2])[0]
            if i + 2 < len(c) and (c[i] & 3, c[i + 1] & 7, c[i + 2] & 7) == (1, 0, 0):
                pix = "yuv420p"
    return {"codec": codec, "pixel_format": pix, "width": width, "height": height, "frames": frames,
            "faststart": "moov" in top and "mdat" in top and top.index("moov") < top.index("mdat"),
            "keyframes": len(keys), "max_keyframe_interval": max(gaps) if gaps else None, "bytes": total}
