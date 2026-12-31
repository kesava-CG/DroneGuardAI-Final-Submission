"""Frame-based stay segmentation and rule predicates."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from backend.kios_sim.geometry import contains


@dataclass
class Stay:
    obs: list            # inside observations
    outside_before: list  # uninterrupted outside observations directly before the stay
    confirm_index: int | None = None

    @property
    def start(self):
        return self.obs[0].frame

    @property
    def end(self):
        return self.obs[-1].frame

    @property
    def confirmed(self):
        return self.obs[self.confirm_index]


def mean_conf(obs) -> float:
    return sum(o.conf for o in obs) / len(obs)


def segment(track, poly, cfg) -> list[Stay]:
    """Split one track into confirmed stays inside a polygon."""
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)

    def inside(o):
        x, y = o.center
        return x0 <= x <= x1 and y0 <= y <= y1 and contains(poly, (x, y))

    stays, cur, outside, before = [], [], [], []
    for o in track:
        if cur:
            gap = o.frame - cur[-1].frame - 1
            if gap > cfg["max_gap_frames"] or (outside and o.frame - cur[-1].frame > cfg["exit_tolerance_frames"]):
                stays.append(Stay(cur, before)); cur = []
        if inside(o):
            if not cur:
                before = outside
            cur.append(o); outside = []
        else:
            outside.append(o)
    if cur:
        stays.append(Stay(cur, before))

    n, out = cfg["confirm_frames"], []
    for s in stays:
        for i in range(n - 1, len(s.obs)):
            if mean_conf(s.obs[i - n + 1:i + 1]) >= cfg["min_mean_confidence"]:
                s.confirm_index = i
                out.append(s)
                break
    return out


def is_crossing(stay: Stay, cfg) -> bool:
    pre = stay.outside_before
    return (len(pre) >= cfg["min_outside_frames"]
            and stay.start - pre[-1].frame - 1 <= cfg["max_transition_gap_frames"])


def stationary_window(obs, window: int, radius: float):
    """First run of `window` observations all within `radius` of their mean. Returns (index, max_radius)."""
    if len(obs) < window:
        return None
    pts = np.array([o.center for o in obs], float)
    csum = np.vstack([[0, 0], np.cumsum(pts, axis=0)])
    means = (csum[window:] - csum[:-window]) / window
    for i, m in enumerate(means):
        w = pts[i:i + window]
        if np.abs(w - m).max() > radius:
            continue
        r = float(np.sqrt(((w - m) ** 2).sum(axis=1)).max())
        if r <= radius + 1e-9:
            return i, r
    return None


def occupancy_runs(presence: dict[int, set[int]], min_tracks: int):
    """Yield (start, end) runs of consecutive frames with at least min_tracks present."""
    start = prev = None
    for f in sorted(f for f, t in presence.items() if len(t) >= min_tracks):
        if prev is None or f != prev + 1:
            if start is not None:
                yield start, prev
            start = f
        prev = f
    if start is not None:
        yield start, prev


def displacement(obs) -> float:
    return round(math.dist(obs[0].center, obs[-1].center), 1)
