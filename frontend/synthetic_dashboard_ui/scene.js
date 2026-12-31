// Procedural camera view for the Synthetic Drone Demo.
// Scenery and in-between positions are presentation only and never become records.
const FW = 1280, FH = 720;

// ------------------------------------------------------------------ motion (pure)
export function buildTracks(frames) {
  const tracks = {};
  for (const f of frames) for (const o of f.objects) (tracks[o.track_id] ||= { id: o.track_id, type: o.object_type, at: {}, list: [] }).at[f.frame_number] = o;
  for (const tr of Object.values(tracks)) {
    tr.list = Object.values(tr.at).sort((a, b) => a.frame_number - b.frame_number);
    tr.head = {};
    const min = tr.type === "vehicle" ? 8 : 20;
    const dir = (a, b) => { const dx = b.center[0] - a.center[0], dy = b.center[1] - a.center[1]; return Math.hypot(dx, dy) >= min ? Math.atan2(dy, dx) : null; };
    let h = null;
    for (let i = 1; i < tr.list.length && h === null; i++) h = dir(tr.list[i - 1], tr.list[i]);
    if (h === null) h = tr.type === "vehicle" ? -Math.PI / 2 : Math.PI / 2;
    tr.list.forEach((o, i) => {
      const d = i ? dir(tr.list[i - 1], o) : null;
      if (d !== null) h = d;
      tr.head[o.frame_number] = h;
    });
    if (tr.type === "vehicle") { // settle square to the bay once parked
      const last = tr.list[tr.list.length - 1], sq = Math.round(h / (Math.PI / 2)) * (Math.PI / 2);
      for (let i = tr.list.length - 1; i >= 0; i--) {
        const o = tr.list[i];
        if (o.center[0] !== last.center[0] || o.center[1] !== last.center[1]) break;
        tr.head[o.frame_number] = sq;
      }
    }
  }
  return tracks;
}
const lerp = (a, b, u) => a + (b - a) * u;
const turn = (a, b, u) => a + ((((b - a) % (2 * Math.PI)) + 3 * Math.PI) % (2 * Math.PI) - Math.PI) * u;

// Visual pose between authoritative frames f and f+1. `obs` is always an existing record.
export function poseAt(tracks, f, u = 0) {
  const out = [];
  for (const tr of Object.values(tracks)) {
    const a = tr.at[f], b = u > 0 ? tr.at[f + 1] : null;
    if (!a && !b) continue;
    const o = a || b, h = tr.head[o.frame_number];
    const p = { id: tr.id, type: tr.type, obs: o, x: o.center[0], y: o.center[1], w: o.bbox[2] - o.bbox[0], h: o.bbox[3] - o.bbox[1], head: h, alpha: 1, moving: 0, ghost: !a };
    if (a && b) {
      const dist = Math.hypot(b.center[0] - a.center[0], b.center[1] - a.center[1]);
      p.x = lerp(a.center[0], b.center[0], u); p.y = lerp(a.center[1], b.center[1], u);
      p.head = turn(h, tr.head[f + 1], Math.min(1, u * 2.5));
      p.moving = dist > 15 ? 1 : 0.15;
    } else if (u > 0) p.alpha = a ? 1 - u : u;
    out.push(p);
  }
  return out.sort((a, b) => a.obs.pred_track_id - b.obs.pred_track_id);
}

// ------------------------------------------------------------------ projection
function makeView(D) {
  const rs = D.scene.areas.map((a) => a.rect);
  const x0 = Math.min(...rs.map((r) => r[0])), x1 = Math.max(...rs.map((r) => r[2]));
  const y0 = Math.min(...rs.map((r) => r[1])) - 75, y1 = Math.max(...rs.map((r) => r[3])) + 45;
  const cx = (x0 + x1) / 2, ky = FH / (y1 - y0), kx = Math.min(ky * 1.22, (FW * 0.86) / (x1 - x0));
  const depth = (y) => 0.9 + 0.14 * ((y - y0) / (y1 - y0));
  return { x0, x1, y0, y1, ky, kx, depth,
    p: (x, y) => [FW / 2 + (x - cx) * kx * depth(y), (y - y0) * ky],
    s: (y) => kx * depth(y) };
}

function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
function segDist(px, py, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], l = dx * dx + dy * dy || 1;
  const u = Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / l));
  return Math.hypot(px - a[0] - u * dx, py - a[1] - u * dy);
}
function routeDist(D, x, y, kind) {
  let d = 1e9;
  for (const r of D.scene.routes) if (!kind || r.kind === kind) for (let i = 1; i < r.points.length; i++) d = Math.min(d, segDist(x, y, r.points[i - 1], r.points[i]));
  if (!kind) for (const o of D.scene.occupied) d = Math.min(d, Math.hypot(x - o[0], y - o[1]));
  return d;
}
const rectFree = (D, [a, b, c, d], m) => {
  for (let x = a; x <= c; x += 10) for (let y = b; y <= d; y += 10) if (routeDist(D, x, y) < m) return false;
  return true;
};
// Largest free rectangle among candidates along the edges of an area.
function freeSpot(D, r, w, h, m, order) {
  const [a, b, c, d] = r, i = 14;
  const spots = { tl: [a + i, b + i], tr: [c - i - w, b + i], tc: [(a + c - w) / 2, b + i], bl: [a + i, d - i - h], br: [c - i - w, d - i - h], bc: [(a + c - w) / 2, d - i - h], ml: [a + i, (b + d - h) / 2], mr: [c - i - w, (b + d - h) / 2] };
  for (const k of order) { const [x, y] = spots[k], q = [x, y, x + w, y + h]; if (rectFree(D, q, m)) return q; }
  return null;
}

function painter(g, V) {
  const P = V.p;
  const poly = (pts, fill, stroke, lw = 1) => {
    g.beginPath(); pts.forEach((q, i) => (i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]))); g.closePath();
    if (fill) { g.fillStyle = fill; g.fill(); }
    if (stroke) { g.strokeStyle = stroke; g.lineWidth = lw; g.stroke(); }
  };
  const quad = (a, b, c, d, z = 0) => [P(a, b), P(c, b), P(c, d), P(a, d)].map((q) => [q[0], q[1] - z]);
  const rect = (a, b, c, d, fill, stroke, lw) => poly(quad(a, b, c, d), fill, stroke, lw);
  const line = (pts, color, lw, dash) => {
    g.beginPath(); pts.forEach((q, i) => { const s = P(q[0], q[1]); i ? g.lineTo(s[0], s[1]) : g.moveTo(s[0], s[1]); });
    g.strokeStyle = color; g.lineWidth = lw; g.setLineDash(dash || []); g.stroke(); g.setLineDash([]);
  };
  const clip = (r, fn) => { g.save(); const q = quad(...r); g.beginPath(); q.forEach((s, i) => (i ? g.lineTo(...s) : g.moveTo(...s))); g.closePath(); g.clip(); fn(); g.restore(); };
  const noise = (r, n, R, alpha = 0.08, size = 2) => clip(r, () => {
    for (let i = 0; i < n; i++) {
      const s = P(lerp(r[0], r[2], R()), lerp(r[1], r[3], R()));
      g.fillStyle = R() > 0.5 ? `rgba(255,255,255,${alpha})` : `rgba(0,0,0,${alpha * 1.3})`;
      g.fillRect(s[0], s[1], size * (0.5 + R()), size * (0.5 + R()));
    }
  });
  const shadow = (a, b, c, d, h) => { const o = h * 0.55; poly([P(a, b), P(c, b), P(c + o, b + o * 0.6), P(c + o, d + o * 0.6), P(a + o, d + o * 0.6), P(a, d)], "rgba(8,14,24,.32)"); };
  // Extruded block with front and side walls.
  const block = ([a, b, c, d], h, top, front, side) => {
    shadow(a, b, c, d, h);
    const g0 = quad(a, b, c, d), g1 = quad(a, b, c, d, h);
    const mid = (a + c) / 2, left = P(mid, d)[0] > FW / 2;
    poly(left ? [g0[0], g0[3], g1[3], g1[0]] : [g0[1], g0[2], g1[2], g1[1]], side || front);
    poly([g0[3], g0[2], g1[2], g1[3]], front);
    poly(g1, top, "rgba(0,0,0,.25)");
    return g1;
  };
  const windows = ([a, , c, d], h, n, color = "#2b3a4a", glow) => {
    for (let i = 0; i < n; i++) {
      const x = lerp(a, c, (i + 0.5) / n), w = ((c - a) / n) * 0.26, s1 = P(x - w, d), s2 = P(x + w, d);
      g.fillStyle = glow && i % 3 === 1 ? glow : color; g.fillRect(s1[0], s1[1] - h * 0.72, s2[0] - s1[0], h * 0.36);
    }
  };
  const house = (r, h, roof, wall, R) => {
    const [a, b, c, d] = r;
    block(r, h, roof[0], wall, "rgba(60,60,64,1)");
    windows(r, h, Math.max(2, Math.round((c - a) / 34)), "#33465a", "#e8c27a");
    const m = (b + d) / 2, k = (d - b) * 0.4, top = quad(a - 4, b - 4, c + 4, d + 4, h);
    const r1 = P(a + k, m), r2 = P(c - k, m); r1[1] -= h + 16; r2[1] -= h + 16;
    poly([top[0], top[1], r2, r1], roof[1]); poly([top[1], top[2], r2], roof[2]); poly([top[0], top[3], r1], roof[1]); poly([top[3], top[2], r2, r1], roof[0], "rgba(0,0,0,.2)");
    for (let i = 1; i < 6; i++) { const u = i / 6; g.strokeStyle = "rgba(0,0,0,.12)"; g.lineWidth = 1; g.beginPath(); g.moveTo(lerp(top[3][0], r1[0], u), lerp(top[3][1], r1[1], u)); g.lineTo(lerp(top[2][0], r2[0], u), lerp(top[2][1], r2[1], u)); g.stroke(); }
    if (R() > 0.4) { const x = lerp(a, c, 0.7); block([x, m - 6, x + 12, m + 6], h + 24, "#6b5a52", "#8a6f62", "#5c4a43"); }
  };
  const shed = (r, h) => {
    const [a, b, c, d] = r;
    block(r, h, "#7d8791", "#9aa3ab", "#5f6871");
    for (let x = a + 6; x < c; x += 9) { const s1 = P(x, b), s2 = P(x, d); g.strokeStyle = "rgba(30,40,50,.28)"; g.lineWidth = 2; g.beginPath(); g.moveTo(s1[0], s1[1] - h); g.lineTo(s2[0], s2[1] - h); g.stroke(); }
    const n = Math.max(1, Math.floor((c - a) / 70));
    for (let i = 0; i < n; i++) {
      const x = lerp(a, c, (i + 0.5) / n), s1 = P(x - 20, d), s2 = P(x + 20, d);
      g.fillStyle = "#3c4650"; g.fillRect(s1[0], s1[1] - h * 0.7, s2[0] - s1[0], h * 0.7);
      g.fillStyle = "rgba(255,255,255,.1)"; for (let k = 4; k < h * 0.7; k += 5) g.fillRect(s1[0], s1[1] - k, s2[0] - s1[0], 1.5);
      g.fillStyle = "#d6a21e"; g.fillRect(s1[0] - 3, s1[1] - h * 0.7 - 4, s2[0] - s1[0] + 6, 3);
    }
  };
  const tree = (x, y, r, R, tone = 0) => {
    const [sx, sy] = P(x, y), k = V.s(y), rr = r * k;
    g.fillStyle = "rgba(8,16,12,.35)"; g.beginPath(); g.ellipse(sx + rr * 0.6, sy + rr * 0.35, rr * 1.05, rr * 0.8, 0, 0, 7); g.fill();
    const cols = tone ? ["#2c4a2c", "#3b5f35", "#55793f"] : ["#27432f", "#355a3a", "#4c7447"];
    cols.forEach((col, j) => {
      g.fillStyle = col;
      for (let i = 0; i < 6; i++) {
        const an = R() * 7, dd = rr * (0.45 - j * 0.12);
        g.beginPath(); g.arc(sx + Math.cos(an) * dd - j * rr * 0.14, sy - rr * 0.5 + Math.sin(an) * dd * 0.8 - j * rr * 0.14, rr * (0.62 - j * 0.17), 0, 7); g.fill();
      }
    });
  };
  const fence = (pts, h, color, gap = 45) => {
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1], b = pts[i], n = Math.max(1, Math.round(Math.hypot(b[0] - a[0], b[1] - a[1]) / 22));
      for (let j = 0; j < n; j++) {
        const u0 = j / n, u1 = (j + 1) / n, A = [lerp(a[0], b[0], u0), lerp(a[1], b[1], u0)], B = [lerp(a[0], b[0], u1), lerp(a[1], b[1], u1)];
        if (gap && routeDist(fence.D, (A[0] + B[0]) / 2, (A[1] + B[1]) / 2) < gap) continue;
        const s = P(...A), e = P(...B);
        poly([s, e, [e[0], e[1] - h], [s[0], s[1] - h]], "rgba(190,200,210,.16)");
        g.strokeStyle = color; g.lineWidth = 1.6; g.beginPath(); g.moveTo(s[0], s[1]); g.lineTo(s[0], s[1] - h); g.lineTo(e[0], e[1] - h); g.moveTo(s[0], s[1] - h / 2); g.lineTo(e[0], e[1] - h / 2); g.stroke();
      }
    }
  };
  const lamp = (x, y) => {
    const [sx, sy] = P(x, y);
    const gl = g.createRadialGradient(sx, sy, 2, sx, sy, 60); gl.addColorStop(0, "rgba(255,214,150,.22)"); gl.addColorStop(1, "rgba(255,214,150,0)");
    g.fillStyle = gl; g.fillRect(sx - 60, sy - 60, 120, 120);
    g.strokeStyle = "#2a3038"; g.lineWidth = 2.5; g.beginPath(); g.moveTo(sx, sy); g.lineTo(sx, sy - 42); g.lineTo(sx + 9, sy - 44); g.stroke();
    g.fillStyle = "#ffe2a8"; g.fillRect(sx + 6, sy - 45, 8, 3);
  };
  return { poly, quad, rect, line, clip, noise, shadow, block, windows, house, shed, tree, fence, lamp };
}

const ROOFS = [["#8a4b3c", "#a35d4a", "#6a382e"], ["#4f5a66", "#636f7c", "#3c454f"], ["#7a6650", "#8f7a61", "#5e4e3d"], ["#5d4a5a", "#715c6e", "#483845"]];

function drawGround(D, V) {
  const c = document.createElement("canvas"); c.width = FW; c.height = FH;
  const g = c.getContext("2d"), R = rng(20261), T = painter(g, V);
  T.fence.D = D;
  const S = D.scene, area = (k) => S.areas.find((a) => a.kind === k);
  const W = [V.x0 - 400, V.y0 - 20, V.x1 + 400, V.y1 + 20];
  const bottom = Math.max(...S.areas.map((a) => a.rect[3])), topY = Math.min(...S.areas.map((a) => a.rect[1]));
  const later = []; // [depth, fn]

  // terrain
  const sky = g.createLinearGradient(0, 0, 0, FH); sky.addColorStop(0, "#4d5f45"); sky.addColorStop(1, "#56693f");
  g.fillStyle = sky; g.fillRect(0, 0, FW, FH);
  for (let i = 0; i < 260; i++) { const [x, y] = V.p(lerp(W[0], W[2], R()), lerp(W[1], W[3], R())); g.fillStyle = R() > 0.5 ? "rgba(120,130,70,.10)" : "rgba(20,40,25,.12)"; g.beginPath(); g.ellipse(x, y, 20 + R() * 60, 10 + R() * 30, 0, 0, 7); g.fill(); }
  T.noise(W, 9000, R, 0.07, 2.5);

  // surrounding property
  const asphalt = "#474c53", edge = "#8d8f8a";
  const gate = area("gate");
  const roads = S.routes.filter((r) => r.kind === "road");
  const streetY = bottom + 22;
  T.rect(W[0], streetY - 8, W[2], W[3], "#7f827c");
  T.rect(W[0], streetY, W[2], W[3], asphalt); T.noise([W[0], streetY, W[2], W[3]], 1500, R, 0.08);
  T.line([[W[0], streetY + 16], [W[2], streetY + 16]], "rgba(230,230,220,.55)", 2.5, [22, 18]);
  for (const side of [-1, 1]) {
    const bx = side < 0 ? V.x0 - 150 : V.x1 + 40;
    T.rect(bx - 25, topY - 60, bx + 135, bottom, "rgba(90,110,60,.5)", "rgba(200,200,190,.25)", 2);
    for (let y = topY - 10, i = 0; y < bottom - 80; y += 175, i++) {
      const r = [bx, y + 20, bx + 110, y + 105];
      T.rect(bx + 40, y + 105, bx + 70, y + 150, "#77786f");
      later.push([r[3], () => T.house(r, 30, ROOFS[(i + (side > 0 ? 2 : 0)) % 4], "#b9b2a4", R)]);
      for (let k = 0; k < 3; k++) { const tx = bx + (k === 1 ? 105 : 5) + R() * 15, ty = y + 125 + R() * 30; later.push([ty, () => T.tree(tx, ty, 16 + R() * 8, R, k % 2)]); }
    }
  }
  for (let x = V.x0 - 100; x < V.x1 + 100; x += 34 + R() * 20) { const tx = x, ty = topY - 22 - R() * 30; later.push([ty, () => T.tree(tx, ty, 18 + R() * 10, R, R() > 0.5)]); }

  // ground surfaces
  const pave = (r, col, step) => {
    T.rect(...r, col); T.noise(r, ((r[2] - r[0]) * (r[3] - r[1])) / 30, R, 0.07);
    if (step) { for (let x = r[0] + step; x < r[2]; x += step) T.line([[x, r[1]], [x, r[3]]], "rgba(0,0,0,.13)", 1.2); for (let y = r[1] + step; y < r[3]; y += step) T.line([[r[0], y], [r[2], y]], "rgba(0,0,0,.13)", 1.2); }
    T.rect(...r, null, edge, 3);
  };
  for (const a of S.areas) {
    const r = a.rect;
    if (a.kind === "entrance") { T.rect(...r, "#5d7444"); T.noise(r, 2500, R, 0.08, 3); }
    if (a.kind === "walkway") { T.rect(...r, "#587240"); for (let x = r[0]; x < r[2]; x += 40) T.rect(x, r[1], x + 20, r[3], "rgba(255,255,255,.035)"); T.noise(r, 3000, R, 0.08, 3); }
    if (a.kind === "yard") pave(r, "#7b7c78", 45);
    if (a.kind === "depot") pave(r, "#62656a", 60);
    if (a.kind === "parking") pave(r, "#4a4f56");
    if (a.kind === "gate") pave(r, asphalt);
  }
  // access roads
  g.lineCap = "round"; g.lineJoin = "round";
  const full = roads.map((r) => { const p = r.points[0]; return p[1] > bottom - 80 ? [[p[0], W[3] + 20], ...r.points] : r.points; });
  const lanes = gate ? full.filter((r) => r[0][1] > gate.rect[3]).map((r) => r[0][0]) : [];
  if (lanes.length) {
    const L = Math.min(...lanes) - 44, Rr = Math.max(...lanes) + 44, ap = [L, gate.rect[3] - 4, Rr, streetY + 4];
    T.rect(L - 5, ap[1], Rr + 5, streetY, edge); T.rect(...ap, asphalt); T.noise(ap, 1500, R, 0.08);
    if (lanes.length > 1) { const m = (L + Rr) / 2; T.line([[m, ap[1] + 40], [m, streetY]], "rgba(235,200,90,.6)", 3, [14, 12]); }
  }
  g.save(); g.beginPath(); g.rect(0, 0, FW, FH);
  for (const a of S.areas) if (a.kind === "gate") { const q = T.quad(...a.rect); g.moveTo(...q[0]); for (const v of q.slice(1)) g.lineTo(...v); g.closePath(); }
  g.clip("evenodd");
  for (const r of roads) T.line(r.points, asphalt, 70 * V.kx);
  g.restore();
  for (const a of S.areas) if (a.kind === "yard" || a.kind === "depot") { const r = a.rect; T.clip(r, () => { T.rect(...r, a.kind === "yard" ? "#7b7c78" : "#62656a"); for (let x = r[0] + 45; x < r[2]; x += 45) T.line([[x, r[1]], [x, r[3]]], "rgba(0,0,0,.13)", 1.2); for (let y = r[1] + 45; y < r[3]; y += 45) T.line([[r[0], y], [r[2], y]], "rgba(0,0,0,.13)", 1.2); T.noise(r, 2000, R, 0.07); }); }

  // footpaths
  const walks = S.routes.filter((r) => r.kind === "path");
  const foot = (pts, w = 30) => { T.line(pts, "#8c8473", (w + 6) * V.kx); T.line(pts, "#b3a992", w * V.kx); T.line(pts, "rgba(90,80,65,.25)", w * V.kx, [1.5, 9]); };
  const ent = area("entrance"), wk = area("walkway");
  let home = null;
  if (ent) {
    const r = ent.rect;
    home = freeSpot(D, r, 250, 70, 40, ["tc", "tr", "tl"]) || freeSpot(D, r, 190, 85, 40, ["tr", "tc", "tl"]) || freeSpot(D, r, 140, 70, 35, ["tr", "tl", "tc"]);
    if (home) {
      T.rect(home[0] - 8, home[3], home[2] + 8, home[3] + 22, "#a59d8c");
      const dx = (home[0] + home[2]) / 2, inside = S.occupied.filter((o) => o[0] > r[0] && o[0] < r[2] && o[1] > r[1] && o[1] < r[3]);
      for (const w of walks) { const e = w.points[w.points.length - 1]; if (e[1] < r[3]) foot([e, [e[0], home[3] + 20], [dx, home[3] + 12]], 26); }
      if (inside[0]) foot([inside[0], [inside[0][0], home[3] + 12], [dx, home[3] + 12]], 24);
      for (const o of inside) { const [x, y] = V.p(...o); g.fillStyle = "#b3a992"; g.beginPath(); g.ellipse(x, y, 38 * V.kx, 32 * V.ky, 0, 0, 7); g.fill(); }
    }
  }
  for (const w of walks) { const p = w.points[0]; foot(p[1] > bottom - 100 ? [[p[0], streetY - 6], ...w.points] : w.points); }
  if (wk) {
    const r = wk.rect, o = S.occupied.find((q) => q[0] > r[0] && q[0] < r[2] && q[1] > r[1] && q[1] < r[3]);
    if (o) {
      const link = walks[0] ? walks[0].points[0][0] : r[2];
      foot([[r[0] - 10, o[1]], o, [link, o[1]]], 26);
      const [x, y] = V.p(...o); g.fillStyle = "#8c8473"; g.beginPath(); g.ellipse(x, y, 46 * V.kx, 40 * V.ky, 0, 0, 7); g.fill();
      g.fillStyle = "#b3a992"; g.beginPath(); g.ellipse(x, y, 43 * V.kx, 37 * V.ky, 0, 0, 7); g.fill();
      g.strokeStyle = "rgba(90,80,65,.3)"; g.lineWidth = 1.5; g.beginPath(); g.ellipse(x, y, 28 * V.kx, 24 * V.ky, 0, 0, 7); g.stroke();
      later.push([o[1] - 40, () => T.block([o[0] - 18, o[1] - 52, o[0] + 18, o[1] - 44], 7, "#8a5a36", "#5e3c24", "#4a2f1c")]);
    }
  }
  g.lineCap = "butt";

  // structures per area
  let barrier = null;
  for (const a of S.areas) {
    const r = a.rect, [x0, y0, x1, y1] = r, ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]];
    const scatter = (n, m, avoid) => {
      const placed = [];
      for (let i = 0, k = 0; i < 200 && k < n; i++) {
        const x = lerp(x0 + 18, x1 - 18, R()), y = lerp(y0 + 22, y1 - 12, R());
        if (routeDist(D, x, y) < m || placed.some((q) => Math.hypot(q[0] - x, q[1] - y) < 55) || (avoid && avoid(x, y))) continue;
        placed.push([x, y]); k++; const s = 13 + R() * 9, tone = R() > 0.5;
        later.push([y, () => T.tree(x, y, s, R, tone)]);
      }
    };
    if (a.kind === "entrance") {
      if (home) later.push([home[3], () => {
        T.house(home, 38, ROOFS[0], "#cfc6b4", R);
        const dx = (home[0] + home[2]) / 2, s1 = V.p(dx - 9, home[3]), s2 = V.p(dx + 9, home[3]);
        g.fillStyle = "#4a2e22"; g.fillRect(s1[0], s1[1] - 24, s2[0] - s1[0], 24);
        g.fillStyle = "#e9e2d2"; g.fillRect(s1[0] - 8, s1[1] - 29, s2[0] - s1[0] + 16, 5);
      }]);
      scatter(7, 62, (x, y) => home && x > home[0] - 25 && x < home[2] + 25 && y < home[3] + 45);
      for (let i = 0; i < 4; i++) later.push([Math.max(ring[i][1], ring[i + 1][1]), () => T.fence([ring[i], ring[i + 1]], 10, "#d8d2c4", 30)]);
    }
    if (a.kind === "walkway") {
      const o = S.occupied.find((q) => q[0] > x0 && q[0] < x1 && q[1] > y0 && q[1] < y1);
      scatter(11, 48, (x, y) => o && Math.abs(y - o[1]) < 40 && x < (walks[0] ? walks[0].points[0][0] : x1));
      if (o) later.push([o[1] + 40, () => T.lamp(o[0] + 60, o[1] + 30)]);
    }
    if (a.kind === "yard") {
      T.line([[x0 + 12, y0 + 12], [x1 - 12, y0 + 12], [x1 - 12, y1 - 12], [x0 + 12, y1 - 12], [x0 + 12, y0 + 12]], "rgba(230,190,60,.55)", 2.5);
      const s = freeSpot(D, r, 80, 45, 55, ["tl", "tr", "bl", "br"]);
      if (s) later.push([s[3], () => { T.block([s[0], s[1], s[0] + 36, s[1] + 22], 16, "#9c7b52", "#7a5e3e", "#5f4930"); T.block([s[0] + 42, s[1], s[2], s[1] + 22], 16, "#9c7b52", "#7a5e3e", "#5f4930"); T.block([s[0] + 10, s[1] + 26, s[0] + 50, s[3]], 12, "#a8855a", "#7a5e3e", "#5f4930"); }]);
      later.push([y0 + 8, () => { T.lamp(x0 + 8, y0 + 8); T.lamp(x1 - 14, y0 + 8); }]);
    }
    if (a.kind === "depot") {
      const s = freeSpot(D, r, 230, 62, 55, ["tc", "tr", "bc"]) || freeSpot(D, r, 140, 60, 50, ["tr", "tl", "br"]);
      if (s) later.push([s[3], () => T.shed(s, 40)]);
      const k = freeSpot(D, r, 110, 26, 70, ["br", "bl", "bc", "tr"]);
      if (k) later.push([k[3], () => { T.block([k[0], k[1], k[0] + 52, k[3]], 20, "#3f6f8f", "#335b75", "#27465b"); T.block([k[0] + 58, k[1], k[2], k[3]], 20, "#9a5a3a", "#7d482e", "#603722"); }]);
      for (let i = 0; i < 4; i++) later.push([Math.max(ring[i][1], ring[i + 1][1]), () => T.fence([ring[i], ring[i + 1]], 16, "#c3cad1", 48)]);
    }
    if (a.kind === "parking") {
      const ends = roads.map((q) => q.points[q.points.length - 1]).filter((q) => q[0] > x0 && q[0] < x1 && q[1] > y0 && q[1] < y1);
      for (const e of ends) {
        const q = roads.find((z) => z.points[z.points.length - 1] === e).points, pv = q[q.length - 2];
        if (Math.abs(e[0] - pv[0]) >= Math.abs(e[1] - pv[1])) { for (const dy of [-96, -32, 32, 96]) if (e[1] + dy < y1 - 4 && e[1] + dy > y0 + 4) T.line([[e[0] - 52, e[1] + dy], [e[0] + 52, e[1] + dy]], "rgba(235,235,230,.7)", 2.5); }
        else for (const dx of [-96, -32, 32, 96]) if (e[0] + dx < x1 - 4 && e[0] + dx > x0 + 4) T.line([[e[0] + dx, e[1] - 52], [e[0] + dx, e[1] + 52]], "rgba(235,235,230,.7)", 2.5);
      }
      for (let x = x0 + 20; x + 50 <= x1 - 10; x += 52) {
        if (rectFree(D, [x, y1 - 85, x + 50, y1 - 10], 70) && !ends.some((e) => Math.abs(e[0] - x - 25) < 85)) T.line([[x, y1 - 10], [x, y1 - 85]], "rgba(235,235,230,.6)", 2.5);
        if (rectFree(D, [x, y0 + 10, x + 50, y0 + 80], 70)) T.line([[x, y0 + 10], [x, y0 + 80]], "rgba(235,235,230,.6)", 2.5);
      }
      later.push([y1 - 6, () => T.lamp(x1 - 12, y1 - 8)]);
    }
    if (a.kind === "gate") {
      const by = y1 + 14, xs = full.filter((q) => q[0][1] > y1).map((q) => q[0][0]);
      const L = xs.length ? Math.min(...xs) - 48 : x0 + 20, Rr = xs.length ? Math.max(...xs) + 48 : x1 - 20;
      T.line([[L + 10, by + 12], [Rr - 10, by + 12]], "rgba(240,240,235,.75)", 4);
      for (let x = L + 14; x < Rr - 14; x += 16) T.rect(x, y0 + 14, x + 8, y0 + 34, "rgba(235,235,230,.5)");
      const booth = freeSpot(D, [x0 - 10, y0, x1 + 10, y1 + 10], 34, 34, 50, ["tl", "tr", "bl", "br", "bc", "tc"]);
      if (booth) later.push([booth[3], () => { T.block(booth, 28, "#3d4a57", "#c9c3b5", "#8d887c"); T.windows(booth, 30, 1, "#2f4a63"); }]);
      later.push([by, () => {
        T.block([x0 - 30, by - 5, L, by + 5], 14, "#a8a294", "#8a8477", "#6c675d");
        T.block([Rr, by - 5, x1 + 30, by + 5], 14, "#a8a294", "#8a8477", "#6c675d");
        for (const x of [L, Rr]) T.block([x - 8, by - 8, x + 8, by + 8], 34, "#5a5048", "#9b7b63", "#735a48");
      }]);
      barrier = { L: L + 8, R: Rr - 8, y: by };
    }
  }
  later.sort((a, b) => a[0] - b[0]).forEach((l) => l[1]());

  // grade toward a cool dusk look
  g.globalCompositeOperation = "multiply"; g.fillStyle = "#b4c2d6"; g.fillRect(0, 0, FW, FH);
  g.globalCompositeOperation = "source-over";
  const haze = g.createLinearGradient(0, 0, 0, 160); haze.addColorStop(0, "rgba(40,60,90,.45)"); haze.addColorStop(1, "rgba(40,60,90,0)");
  g.fillStyle = haze; g.fillRect(0, 0, FW, 160);
  return { canvas: c, barrier };
}

function drawFinish() {
  const c = document.createElement("canvas"); c.width = FW; c.height = FH;
  const g = c.getContext("2d"), R = rng(7);
  const v = g.createRadialGradient(FW / 2, FH / 2, FH * 0.45, FW / 2, FH / 2, FW * 0.68);
  v.addColorStop(0, "rgba(5,10,20,0)"); v.addColorStop(1, "rgba(5,10,20,.6)");
  g.fillStyle = v; g.fillRect(0, 0, FW, FH);
  for (let i = 0; i < 5000; i++) { g.fillStyle = R() > 0.5 ? "rgba(255,255,255,.035)" : "rgba(0,0,0,.05)"; g.fillRect(R() * FW, R() * FH, 1.5, 1.5); }
  return c;
}

const CAR_COLORS = ["#c9d1d9", "#8e2f35", "#2f5d8a", "#b08a3e"];
const SHIRTS = ["#e07a3f", "#d9c34a", "#c7508a", "#e8e8e8"];

function drawCar(g, V, p, color) {
  const [x, y] = V.p(p.x, p.y), k = V.s(p.y), L = 66 * k, Wd = 32 * k, sq = V.ky / k;
  const body = (lift, len, wid, off, fill) => {
    g.save(); g.translate(x, y - lift); g.scale(1, sq); g.rotate(p.head);
    g.fillStyle = fill; g.beginPath(); g.roundRect(-len / 2 + off, -wid / 2, len, wid, wid * 0.28); g.fill(); g.restore();
  };
  g.save(); g.translate(7, 6); body(0, L, Wd, 0, "rgba(0,0,0,.4)"); g.restore();
  for (let i = 0; i < 8; i += 2) body(i, L, Wd, 0, i ? color : "#15181c");
  for (let i = 2; i < 7; i += 2) body(i, L, Wd, 0, "rgba(0,0,0,.25)");
  body(8, L, Wd, 0, color);
  body(8, L * 0.9, Wd * 0.5, 0, "rgba(255,255,255,.08)");
  body(11, L * 0.52, Wd * 0.8, -L * 0.04, "#1d2833");
  body(15, L * 0.3, Wd * 0.7, -L * 0.06, color);
  body(15, L * 0.3, Wd * 0.7, -L * 0.06, "rgba(255,255,255,.12)");
  g.save(); g.translate(x, y - 6); g.scale(1, sq); g.rotate(p.head);
  g.fillStyle = "#fff6d5"; g.fillRect(L / 2 - 4, -Wd / 2 + 4, 4, 7); g.fillRect(L / 2 - 4, Wd / 2 - 11, 4, 7);
  g.fillStyle = "#ff3b30"; g.fillRect(-L / 2, -Wd / 2 + 4, 3, 7); g.fillRect(-L / 2, Wd / 2 - 11, 3, 7);
  g.restore();
}
function drawPerson(g, V, p, color, t) {
  const [x, y] = V.p(p.x, p.y), k = V.s(p.y) * 1.05, sw = Math.sin(t * 11) * 4 * p.moving * k, bob = Math.abs(Math.sin(t * 11)) * 1.2 * p.moving;
  g.save(); g.translate(x, y + 10 * k);
  g.fillStyle = "rgba(0,0,0,.38)"; g.beginPath(); g.ellipse(7 * k, 2, 12 * k, 5 * k, 0.2, 0, 7); g.fill();
  g.lineCap = "round"; g.strokeStyle = "#1f2630"; g.lineWidth = 4.5 * k;
  g.beginPath(); g.moveTo(-2.5 * k, -12 * k); g.lineTo(-3 * k - sw * 0.6, 0 - Math.max(0, sw) * 0.5); g.moveTo(2.5 * k, -12 * k); g.lineTo(3 * k + sw * 0.6, 0 - Math.max(0, -sw) * 0.5); g.stroke();
  g.translate(0, -bob);
  g.strokeStyle = color; g.lineWidth = 3.5 * k; g.beginPath(); g.moveTo(-6 * k, -22 * k); g.lineTo(-8 * k, -13 * k + sw * 0.5); g.moveTo(6 * k, -22 * k); g.lineTo(8 * k, -13 * k - sw * 0.5); g.stroke();
  g.fillStyle = color; g.beginPath(); g.roundRect(-6.5 * k, -25 * k, 13 * k, 15 * k, 4 * k); g.fill();
  g.fillStyle = "rgba(0,0,0,.2)"; g.fillRect(1.5 * k, -24 * k, 4.5 * k, 13 * k);
  g.fillStyle = "#c99a78"; g.beginPath(); g.arc(0, -29.5 * k, 5 * k, 0, 7); g.fill();
  g.fillStyle = "#2a211c"; g.beginPath(); g.arc(0, -30.5 * k, 5.2 * k, Math.PI * 0.9, Math.PI * 2.1); g.fill();
  g.restore();
}

function createFeed(D, canvas) {
  canvas.width = FW; canvas.height = FH;
  const V = makeView(D), g = canvas.getContext("2d"), ground = drawGround(D, V), finish = drawFinish();
  const tracks = buildTracks(D.frames), tint = {};
  let nc = 0, np = 0;
  for (const tr of Object.values(tracks)) tint[tr.id] = tr.type === "vehicle" ? CAR_COLORS[nc++ % 4] : SHIRTS[np++ % 4];
  // Screen-space box around a pose, sized from the scenario box.
  const box = (p) => {
    const [x, y] = V.p(p.x, p.y), k = V.s(p.y);
    if (p.type === "vehicle") {
      const c = Math.abs(Math.cos(p.head)), s = Math.abs(Math.sin(p.head)), L = p.w * k, Wd = p.h * k;
      const hw = (c * L + s * Wd) / 2 + 1, hh = ((s * L + c * Wd) * V.ky) / k / 2 + 6;
      return [x - hw, y - hh - 6, hw * 2, hh * 2];
    }
    const hw = (p.w * k) / 2, hh = (p.h * k) / 2 + 6;
    return [x - hw, y - hh - 8, hw * 2, hh * 2];
  };
  function render(poses, t, dim) {
    g.globalAlpha = 1; g.drawImage(ground.canvas, 0, 0);
    const b = ground.barrier;
    const items = poses.map((p) => [p.y, () => { g.globalAlpha = p.alpha * (dim(p) ? 0.45 : 1); (p.type === "vehicle" ? drawCar : drawPerson)(g, V, p, tint[p.id], t); g.globalAlpha = 1; }]);
    if (b) {
      let near = 1e9;
      for (const p of poses) if (p.type === "vehicle" && p.x > b.L - 20 && p.x < b.R + 20) near = Math.min(near, Math.abs(p.y - b.y));
      const open = Math.max(0, Math.min(1, (150 - near) / 60)), mid = (b.L + b.R) / 2;
      items.push([b.y, () => {
        for (const [from, to] of [[b.L, mid - 2], [b.R, mid + 2]]) {
          const s = V.p(from, b.y), e = V.p(to, b.y), len = e[0] - s[0], an = open * 1.35;
          const ex = s[0] + len * Math.cos(an), ey = s[1] - 16 - Math.abs(len) * Math.sin(an) * 0.8;
          g.lineWidth = 5; g.strokeStyle = "#f1f1ee"; g.beginPath(); g.moveTo(s[0], s[1] - 16); g.lineTo(ex, ey); g.stroke();
          g.setLineDash([9, 9]); g.strokeStyle = "#d23b32"; g.stroke(); g.setLineDash([]);
        }
      }]);
    }
    items.sort((a, c) => a[0] - c[0]).forEach((i) => i[1]());
    g.drawImage(finish, 0, 0);
  }
  return { V, tracks, box, render };
}
