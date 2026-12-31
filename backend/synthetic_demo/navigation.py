"""Frame navigation and schematic drawing, independent of Streamlit."""

from __future__ import annotations

from html import escape

SEVERITY_COLORS = {"HIGH": "#c62828", "MEDIUM": "#e07b00", "LOW": "#1565c0", "INFO": "#607d8b"}
CLASS_COLORS = {"person": "#263238", "car": "#37474f"}


def clamp(frame, total: int) -> int:
    try:
        return max(1, min(total, int(frame)))
    except (TypeError, ValueError):
        return 1


def step(frame, delta: int, total: int) -> int:
    return clamp(clamp(frame, total) + delta, total)


def raised_by(events, frame: int) -> list[dict]:
    return [e for e in events if e["trigger_frame"] <= frame]


def next_alert(events, frame: int):
    return next((e for e in events if e["trigger_frame"] > frame), None)


def _rect(z):
    xs, ys = [p[0] for p in z["polygon"]], [p[1] for p in z["polygon"]]
    return min(xs), min(ys), max(xs), max(ys)


def schematic(tools, frame: int, highlight=()) -> str:
    """SVG of one simulated frame with zones, trails, boxes and track IDs."""
    total, w, h = tools.meta["frames"], tools.meta["width"], tools.meta["height"]
    frame = clamp(frame, total)
    f = tools.frames[frame - 1]
    tel = f["telemetry"]
    now = [e for e in tools.events if e["trigger_frame"] == frame]
    alerted = {}
    for e in now:
        for t in e["related_track_ids"] or [e["pred_track_id"]]:
            alerted[t] = SEVERITY_COLORS[e["severity"]]
    hot = {e["zone_id"] for e in now}
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' "
           "font-family='Segoe UI, Arial, sans-serif'>",
           f"<rect width='{w}' height='{h}' fill='#eef1f4'/>",
           f"<rect width='{w}' height='48' fill='#7a4b00'/>",
           f"<text x='20' y='31' font-size='20' font-weight='700' fill='#fff'>SIMULATED FRAME {frame} / {total}</text>",
           f"<text x='{w-20}' y='31' text-anchor='end' font-size='17' fill='#fff'>{escape(tel['drone_id'])} · "
           f"{escape(tel['flight_status'])} · {escape(tel['monitoring_status'])}</text>"]
    gate = tools.zones.get("SIM-ZONE-GATE")
    if gate:
        x1, _, x2, y2 = _rect(gate)
        out.append(f"<rect x='{x1+20}' y='{y2}' width='{x2-x1-40}' height='{h-40-y2}' fill='#cfd6dc'/>"
                   f"<text x='{(x1+x2)/2}' y='{h-48}' text-anchor='middle' font-size='13' fill='#455a64'>Approach road</text>")
    for zid, z in tools.zones.items():
        x1, y1, x2, y2 = _rect(z)
        c = z["color"]
        dash = " stroke-dasharray='10 6'" if z["kind"] == "restricted" else ""
        out.append(f"<rect x='{x1}' y='{y1}' width='{x2-x1}' height='{y2-y1}' rx='6' fill='{c}' "
                   f"fill-opacity='{0.26 if zid in hot else 0.11}' stroke='{c}' stroke-width='{5 if zid in hot else 2.5}'{dash}/>")
        out.append(f"<text x='{x1+12}' y='{y1+26}' font-size='18' font-weight='700' fill='{c}'>{escape(z['name'])}</text>"
                   f"<text x='{x1+12}' y='{y1+45}' font-size='13' fill='#455a64'>{escape(zid)}</text>")
        if zid == f["focus_zone_id"]:
            cx, cy = x2 - 24, y1 + 24
            out.append(f"<g stroke='#6a1b9a' stroke-width='4'><path d='M{cx-10} {cy-10}L{cx+10} {cy+10}M{cx+10} {cy-10}L{cx-10} {cy+10}'/>"
                       + "".join(f"<circle cx='{cx+a}' cy='{cy+b}' r='6' fill='#fff'/>" for a in (-11, 11) for b in (-11, 11)) + "</g>")
    for o in f["objects"]:
        t = o["pred_track_id"]
        color = alerted.get(t) or ("#6a1b9a" if t in highlight else CLASS_COLORS[o["class_name"]])
        trail = [p["center"] for g in tools.frames[:frame] for p in g["objects"] if p["pred_track_id"] == t]
        if len(trail) > 1:
            pts = " ".join(f"{x:g},{y:g}" for x, y in trail)
            out.append(f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='2.5' stroke-dasharray='5 5' opacity='0.6'/>")
    for o in f["objects"]:
        t = o["pred_track_id"]
        color = alerted.get(t) or ("#6a1b9a" if t in highlight else CLASS_COLORS[o["class_name"]])
        x1, y1, x2, y2 = o["bbox"]
        cx, cy = o["center"]
        shape = (f"<circle cx='{cx}' cy='{cy}' r='10' fill='{color}'/>" if o["class_name"] == "person"
                 else f"<rect x='{x1+8}' y='{y1+8}' width='{x2-x1-16}' height='{y2-y1-16}' rx='7' fill='{color}'/>")
        label = f"{o['track_id']} {o['object_type']}"
        lw = 7.6 * len(label) + 10
        lx = max(4, min(w - lw - 4, cx - lw / 2))
        ly = y1 - 24 if y1 > 80 else y2 + 3
        out.append(f"<g data-track='{o['track_id']}'>{shape}<rect x='{x1}' y='{y1}' width='{x2-x1}' height='{y2-y1}' "
                   f"fill='none' stroke='{color}' stroke-width='{4 if t in alerted or t in highlight else 2.5}'/>"
                   f"<rect x='{lx}' y='{ly}' width='{lw}' height='21' rx='3' fill='{color}'/>"
                   f"<text x='{lx+lw/2}' y='{ly+15.5}' text-anchor='middle' font-size='14' font-weight='600' textLength='{lw-10}' lengthAdjust='spacingAndGlyphs' fill='#fff'>{escape(label)}</text></g>")
    out.append(f"<rect y='{h-40}' width='{w}' height='40' fill='#fdecc8'/>"
               f"<text x='{w/2}' y='{h-14}' text-anchor='middle' font-size='16' font-weight='700' fill='#7a4b00'>"
               "SIMULATED DATA · fictional schematic · no real footage</text></svg>")
    return "".join(out)
