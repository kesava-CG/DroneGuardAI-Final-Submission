"""Standalone HTML results viewer for the KIOS pilot (the Streamlit dashboard is untouched)."""

from __future__ import annotations

import json
from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Any

import cv2

from backend.kios import config as C
from backend.kios.config import KiosConfig


def _table(head: list[str], rows: list[list[Any]]) -> str:
    cell = lambda v: "" if v is None else escape(str(v))
    return ("<table><tr>" + "".join(f"<th>{cell(h)}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>" for r in rows) + "</table>")


def _det_rows(label, ev, perf=None):
    rows = []
    for scope, m in [*ev["per_class"].items(), ("overall", ev["overall"])]:
        row = [label, scope, m["precision"], m["recall"], m["f1"], m.get("ap50", m.get("map50")), m["fp"], m["fn"]]
        if perf:
            row += [perf["mean_inference_ms"], perf["processing_fps"]]
        rows.append(row)
    return rows


DET_HEAD = ["Run", "Class", "Precision", "Recall", "F1", "(m)AP@0.5", "FP", "FN"]
TRK_KEYS = ["gt_tracks", "gt_tracks_matched", "idf1", "mota", "id_switches", "fragmentations",
            "mean_coverage", "mostly_tracked", "mostly_lost", "fp", "fn"]

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>KIOS pilot results</title>
<style>body{font-family:system-ui,sans-serif;margin:0 auto;max-width:1280px;padding:16px;background:#111;color:#eee}
.notice{background:#5a4300;border:1px solid #e0b000;padding:10px 14px;font-weight:600}
.note{color:#bbb}canvas{width:100%;height:auto;background:#000}input[type=range]{width:60%}
table{border-collapse:collapse;margin:8px 0;display:block;overflow-x:auto}td,th{border:1px solid #444;padding:4px 8px;text-align:left}
a{color:#8cf}label{margin-right:12px}.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}</style></head><body>
<h1>KIOS pilot: YOLO11n and ByteTrack evaluation</h1>
<p class="notice" id="fps-notice">__NOTICE__</p>
<p>__TIME__</p><p class="note">__SCENE__</p>
<div class="bar"><button id="play">Play</button><button id="prev">Prev</button><button id="next">Next</button>
<input id="slider" type="range" min="0" value="0" aria-label="Frame"><strong id="label"></strong></div>
<div class="bar"><label><input type="checkbox" id="gt" checked> Ground truth (white, dashed)</label>
<label><input type="checkbox" id="tr" checked> Predicted tracks (person yellow, car green)</label>
<label><input type="checkbox" id="err"> Detection errors (FP red, FN magenta)</label></div>
<canvas id="cv" width="__W__" height="__H__"></canvas>
<p class="note">__IDNOTE__ The viewer shows every __STEP__th frame. Playback steps at the equivalent of the assumed rate.</p>
__BODY__
<script>
const D=__DATA__;const $=i=>document.getElementById(i);const cv=$('cv'),ctx=cv.getContext('2d');
let i=0,timer=null;const img=new Image();$('slider').max=D.frames.length-1;
function box(b,c,dash,t,below){ctx.strokeStyle=c;ctx.lineWidth=2;ctx.setLineDash(dash?[6,4]:[]);
ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);if(t){ctx.fillStyle=c;ctx.font='14px sans-serif';ctx.fillText(t,b[0],below?b[3]+14:Math.max(b[1]-3,12));}}
function draw(){const f=D.frames[i];ctx.drawImage(img,0,0,cv.width,cv.height);
if($('gt').checked)f.gt.forEach(b=>box(b,'#fff',true,'GT '+b[4],true));
if($('tr').checked)f.tr.forEach(b=>box(b,b[5]?'#3d3':'#fd0',false,'P '+b[4]));
if($('err').checked)f.err.forEach(b=>box(b,b[4]?'#f3f':'#f33',false,b[4]?'FN':'FP'));}
function show(k){i=(k+D.frames.length)%D.frames.length;const f=D.frames[i];$('slider').value=i;
$('label').textContent='Frame '+f.n+' / '+D.total+' (source '+f.src+')';img.src=f.img;}
img.onload=draw;$('slider').oninput=e=>show(+e.target.value);$('prev').onclick=()=>show(i-1);$('next').onclick=()=>show(i+1);
['gt','tr','err'].forEach(k=>$(k).onchange=draw);
$('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('play').textContent='Play';}
else{timer=setInterval(()=>show(i+1),1000*D.step/D.fps);$('play').textContent='Pause';}};show(0);
</script></body></html>"""


def build_viewer(config: KiosConfig, report, frames, gt, tracks, comparison, step: int = 6) -> Path:
    folder = Path(config.output_dir) / "viewer"
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    picks = frames[::step]
    keep = {f["frame_number"] for f in picks}
    layers = {k: defaultdict(list) for k in ("gt", "tr", "err")}
    xy = lambda r: [round(r[k]) for k in ("x1", "y1", "x2", "y2")]
    for r in gt:
        if r["frame_number"] in keep:
            layers["gt"][r["frame_number"]].append([*xy(r), r["gt_track_id"]])
    for r in tracks:
        if r["frame_number"] in keep:
            layers["tr"][r["frame_number"]].append([*xy(r), r["track_id"], int(r["class_name"] == "car")])
    for r in comparison:
        if r["frame_number"] in keep and r["outcome"] != "TP":
            layers["err"][r["frame_number"]].append([*xy(r), int(r["outcome"] == "FN")])
    data = []
    for f in picks:
        name = f"frames/{f['image_file']}"
        cv2.imwrite(str(folder / name), cv2.resize(cv2.imread(str(f["image_path"])), (1280, 720), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
        n = f["frame_number"]
        data.append({"n": n, "src": f["source_frame_index"], "img": name, **{k: v.get(n, []) for k, v in layers.items()}})

    cmp_, trk, att = report["comparison"], report["tracking"], C.ATTRIBUTION
    head = DET_HEAD + ["Inference ms", "Processing FPS"]
    gap_keys = list(trk["gaps"][0]) if trk["gaps"] else []
    car_keys = ["gt_track_id", "first_frame", "last_frame", "gt_frames", "matched_frames", "coverage",
                "id_switches", "fragmentations", "assigned_pred_track_id"]
    body = "".join([
        f"<h2>Resolution comparison</h2><p>{escape(cmp_['sampling'])}. Selected: <b>{cmp_['selected_imgsz']}</b>. "
        f"{escape(cmp_['selection_rule'])}</p>",
        _table(head, [row for r in cmp_["runs"] for row in _det_rows(r["imgsz"], r["metrics"], r["performance"])]),
        f"<h2>Full detection evaluation ({report['detection']['frames']} frames)</h2>",
        _table(head, _det_rows(report["selected_imgsz"], report["detection"], report["detection_performance"])),
        "<h2>Tracking evaluation</h2>",
        _table(["Scope", *TRK_KEYS], [[k, *(m.get(c) for c in TRK_KEYS)] for k, m in trk["summary"].items()]),
        "<ul>" + "".join(f"<li><b>{escape(k)}</b>: {escape(v)}</li>" for k, v in trk["definitions"].items()) + "</ul>",
        "<h3>Moving cars</h3>", _table(car_keys, [[t[k] for k in car_keys] for t in trk["moving_cars"]]),
        "<h3>Person-track gaps in the ground truth</h3>",
        _table(gap_keys, [[g[k] for k in gap_keys] for g in trk["gaps"]]),
        "<h2>Runtime</h2>", f"<p>{escape(str(report['environment'].get('cpu', '')))}</p>",
        _table(["Stage", "Wall-clock seconds"], list(report["stage_seconds"].items())),
        "<h2>Simulated components</h2>",
        f"<p>{escape(C.TELEMETRY_DISCLAIMER)}</p><p>{escape(C.ALERT_DISCLAIMER)} {escape(C.ALERT_POLICY_NOTE)}</p>",
        _table(["Demo alert type", "Count"], sorted(report["demo_alerts"]["by_type"].items())),
        "<h2>Dataset attribution</h2>",
        f"<p>{escape(att['citation'])} {escape(att['affiliation'])}. License: "
        f"<a href=\"{att['license_url']}\">{att['license']}</a>. <a href=\"{att['url']}\">{att['doi']}</a>. "
        f"Funding: {escape(att['funding'])}.</p><p>Changes: {escape(att['modifications'])}</p>",
    ])
    payload = json.dumps({"total": len(frames), "step": step, "fps": config.playback_fps, "frames": data},
                         separators=(",", ":")).replace("<", "\\u003c")
    page = PAGE
    for k, v in {"NOTICE": escape(C.FPS_NOTICE), "TIME": escape(C.TIME_REFERENCE_NOTE), "SCENE": escape(C.SCENE_NOTE),
                 "IDNOTE": escape(C.ID_NOTE), "W": str(config.width), "H": str(config.height), "STEP": str(step),
                 "BODY": body, "DATA": payload}.items():
        page = page.replace(f"__{k}__", v)
    path = folder / "index.html"
    path.write_text(page, encoding="utf-8")
    return path
