"""Polygon helpers in image pixel coordinates."""

from __future__ import annotations

from backend.kios_sim.schema import ValidationError

EPS = 1e-9


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _on_segment(p, a, b):
    return (abs(_cross(a, b, p)) <= EPS and min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS
            and min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS)


def edges(poly):
    return list(zip(poly, list(poly[1:]) + [poly[0]]))


def contains(poly, p) -> bool:
    """Ray casting; points on the boundary count as inside."""
    x, y = p
    inside = False
    for a, b in edges(poly):
        if _on_segment(p, a, b):
            return True
        if (a[1] > y) != (b[1] > y) and x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            inside = not inside
    return inside


def area(poly) -> float:
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in edges(poly))) / 2


def _proper_cross(a, b, c, d) -> bool:
    d1, d2, d3, d4 = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
    return d1 * d2 < 0 and d3 * d4 < 0


def _touch(a, b, c, d) -> bool:
    return _proper_cross(a, b, c, d) or any(_on_segment(*t) for t in ((c, a, b), (d, a, b), (a, c, d), (b, c, d)))


def validate_polygon(poly, width, height, name="polygon"):
    if not isinstance(poly, list) or len(poly) < 3:
        raise ValidationError(f"{name}: at least three vertices required")
    pts = []
    for v in poly:
        if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(c, (int, float)) for c in v)):
            raise ValidationError(f"{name}: invalid vertex {v!r}")
        if not (0 <= v[0] <= width and 0 <= v[1] <= height):
            raise ValidationError(f"{name}: vertex {v} outside the image")
        pts.append((float(v[0]), float(v[1])))
    if len(set(pts)) != len(pts):
        raise ValidationError(f"{name}: repeated vertex")
    es = edges(pts)
    for i in range(len(es)):
        for j in range(i + 2, len(es)):
            if not (i == 0 and j == len(es) - 1) and _touch(*es[i], *es[j]):
                raise ValidationError(f"{name}: self-intersecting polygon")
    if area(pts) <= 0:
        raise ValidationError(f"{name}: zero area")
    return pts


def _strictly_inside(poly, p):
    return contains(poly, p) and not any(_on_segment(p, a, b) for a, b in edges(poly))


def overlaps(p, q) -> bool:
    """True when two polygons share interior area. Shared borders are allowed."""
    if any(_proper_cross(*e, *f) for e in edges(p) for f in edges(q)):
        return True
    for one, two in ((p, q), (q, p)):
        probes = list(one) + [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in edges(one)]
        c = (sum(v[0] for v in one) / len(one), sum(v[1] for v in one) / len(one))
        probes += [(v[0] * .99 + c[0] * .01, v[1] * .99 + c[1] * .01) for v in probes]
        if any(_strictly_inside(two, v) and contains(one, v) for v in probes):
            return True
    return False
