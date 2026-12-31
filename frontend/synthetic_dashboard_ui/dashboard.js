// Operations dashboard for the Synthetic Drone Demo. All text is inserted with textContent.
const SEV = { HIGH: "#f05252", MEDIUM: "#f5a524", LOW: "#3b82f6", INFO: "#8b9bb4" };
const CLS = { person: "#22d3ee", vehicle: "#34d399" };
const CAT = { simulated_security: "#3b82f6", simulated_observation: "#22d3ee", tracking_diagnostic: "#a78bfa" };
const NS = "http://www.w3.org/2000/svg";

// ------------------------------------------------------------------ pure logic
export const clamp = (f, n) => Math.max(1, Math.min(n, Math.round(Number(f) || 1)));
export const emptyFilter = () => ({ severity: "", type: "", cls: "", zone: "", category: "" });
export function filterEvents(events, f) {
  return events.filter((e) => (!f.severity || e.severity === f.severity) && (!f.type || e.event_type === f.type)
    && (!f.cls || e.object_type === f.cls) && (!f.zone || e.zone_id === f.zone) && (!f.category || e.category === f.category));
}
export const nextAlert = (events, frame) => events.find((e) => e.trigger_frame > frame) || null;
export const advance = (frame, n) => (frame >= n ? { frame: n, playing: false } : { frame: frame + 1, playing: frame + 1 < n });
// Split a continuous playback position into the authoritative frame and the visual fraction after it.
export function clock(pos, n) {
  const q = Math.max(1, Math.min(n, pos)), frame = Math.floor(q + 1e-9);
  return { frame, u: frame >= n ? 0 : Math.max(0, q - frame), playing: frame < n };
}
export function kpiFilter(id) {
  const f = emptyFilter();
  if (id === "high") f.severity = "HIGH";
  if (id === "person" || id === "vehicle") f.cls = id;
  return f;
}

// ------------------------------------------------------------------ helpers
function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k === "style") n.style.cssText = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  n.append(...kids.flat().filter((k) => k !== null && k !== undefined && k !== false));
  return n;
}
function sv(tag, attrs = {}, ...kids) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (k === "text") n.textContent = v; else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v);
  n.append(...kids.flat().filter(Boolean));
  return n;
}
const ICONS = {
  events: "M12 3l9 16H3zM12 10v4M12 17v.5", person: "M12 12a4 4 0 100-8 4 4 0 000 8zM4 21c0-4 4-6 8-6s8 2 8 6",
  vehicle: "M3 16v-4l2-5h14l2 5v4zM3 12h18M6 16v3M18 16v3", zones: "M3 6l6-3 6 3 6-3v15l-6 3-6-3-6 3zM9 3v15M15 6v15",
  high: "M12 2l8 4v6c0 5-4 8-8 10-4-2-8-5-8-10V6zM12 8v5M12 16v.5",
  play: "M7 4l13 8-13 8z", pause: "M7 4h4v16H7zM13 4h4v16h-4z", prev: "M15 5l-7 7 7 7", next: "M9 5l7 7-7 7",
  restart: "M4 12a8 8 0 108-8H8M11 1L8 4l3 3", last: "M18 5v14M6 5l9 7-9 7z", skip: "M5 5l10 7-10 7zM18 5v14",
  full: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5", gear: "M12 15a3 3 0 100-6 3 3 0 000 6zM19 12l2-1-2-4-2 1-2-1V4h-6v3L7 8 5 7 3 11l2 1v0l-2 1 2 4 2-1 2 1v3h6v-3l2-1 2 1 2-4z",
  info: "M12 22a10 10 0 100-20 10 10 0 000 20zM12 11v6M12 7v.5", send: "M3 11l18-8-8 18-2-8z",
  spark: "M12 3l2 6 6 3-6 2-2 7-2-7-6-2 6-3z", intrusion: "M14 3h6v18h-6M3 12h11M10 8l4 4-4 4",
  occupancy: "M9 11a3 3 0 100-6 3 3 0 000 6zM3 20c0-3 3-5 6-5s6 2 6 5M16 5a3 3 0 010 6M18 15c2 1 3 3 3 5",
  loitering: "M12 22a10 10 0 100-20 10 10 0 000 20zM12 7v5l3 2", drone: "M5 5l14 14M19 5L5 19M5 8a3 3 0 100-6 3 3 0 000 6zM19 8a3 3 0 100-6 3 3 0 000 6zM5 22a3 3 0 100-6 3 3 0 000 6zM19 22a3 3 0 100-6 3 3 0 000 6z",
};
const icon = (n, s = 16) => sv("svg", { viewBox: "0 0 24 24", width: s, height: s, class: "ic", "aria-hidden": "true" },
  sv("path", { d: ICONS[n], fill: n === "play" || n === "pause" ? "currentColor" : "none", stroke: "currentColor", "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round" }));
const sim = (t = "SIMULATED") => el("span", { class: "sim", text: t });
const sevTag = (s) => el("span", { class: "sev", style: `--c:${SEV[s]}`, text: s });
const btn = (label, onclick, o = {}) => el("button", { type: "button", class: "btn " + (o.cls || ""), title: o.title || label, "aria-label": o.title || label, "data-a": o.a, onclick },
  o.icon ? icon(o.icon) : null, o.bare ? null : el("span", { text: label }));
const kv = (o) => Object.entries(o).filter(([, v]) => v !== null).map(([k, v]) => [k.replaceAll("_", " "), v]);
const pretty = (s) => s.replaceAll("_", " ");

export default function (component) {
  const root = component.parentElement.querySelector(".dg");
  if (root._dg) root._dg.update(component); else root._dg = start(root, component);
  return () => { if (root._dg) { root._dg.destroy(); delete root._dg; } };
}

function start(root, comp) {
  let C = comp;
  const D = comp.data, N = D.frames.length;
  const byId = Object.fromEntries(D.events.map((e) => [e.event_id, e]));
  const zones = Object.fromEntries(D.zones.map((z) => [z.zone_id, z]));
  const paths = {};
  for (const f of D.frames) for (const o of f.objects) (paths[o.track_id] ||= []).push(o);
  let st = comp.data.state, frame = clamp(st.frame, N), sel = byId[st.event] ? st.event : D.events[0]?.event_id;
  let filter = emptyFilter(), kpi = null, timer = null, pos = frame, speed = 1600, focus = null, syncT = null, waiting = null, tab = "ops", askedFor = sel;
  const layers = { boxes: true, paths: true, zones: false };

  const view = () => ({ frame, event: sel });
  const act = (a) => { clearTimeout(syncT); C.setTriggerValue("action", { ...a, view: view(), n: Date.now() }); };
  // Every action carries the view; this only remembers it across Streamlit reruns. Never interrupt a pending answer.
  const sync = () => {
    clearTimeout(syncT);
    syncT = setTimeout(() => { if (waiting === null) C.setStateValue("view", view()); }, 500);
  };
  const cur = () => D.frames[frame - 1];
  const jump = (node) => { const r = node.getBoundingClientRect(); if (r.top < 110 || r.bottom > innerHeight) node.scrollIntoView({ behavior: "smooth", block: "start" }); node.classList.remove("flash"); void node.offsetWidth; node.classList.add("flash"); };
  const panel = (id, title, ...extra) => {
    const body = el("div", { class: "pb" });
    const head = el("div", { class: "ph" }, el("h3", { text: title }), sim(), el("div", { class: "sp" }), ...extra);
    return { node: el("section", { class: "panel", id, "data-panel": id }, head, body), body, head };
  };

  // ---------------------------------------------------------------- header
  const logo = sv("svg", { viewBox: "0 0 40 40", width: 36, height: 36, class: "logo", "aria-hidden": "true" },
    sv("path", { d: "M20 2l15 6v11c0 9-6 16-15 19C11 35 5 28 5 19V8z", fill: "#12305a", stroke: "#38bdf8", "stroke-width": 2 }),
    sv("path", { d: "M13 13l14 14M27 13L13 27", stroke: "#7dd3fc", "stroke-width": 2.4, "stroke-linecap": "round" }),
    [[13, 13], [27, 13], [13, 27], [27, 27]].map(([x, y]) => sv("circle", { cx: x, cy: y, r: 3.4, fill: "#0b1b33", stroke: "#34d399", "stroke-width": 2 })),
    sv("circle", { cx: 20, cy: 20, r: 3, fill: "#e0f2fe" }));
  const status = el("span", { class: "pill", "data-k": "status" });
  const gem = el("span", { class: "pill", "data-k": "gemini" });
  const tabs = el("nav", { class: "tabs", "aria-label": "Dashboard sections" });
  const tabBtn = (id, label, fn) => el("button", { type: "button", "data-tab": id, text: label, onclick: fn });
  tabs.append(tabBtn("ops", "Operations", () => setTab("ops")), tabBtn("analyst", "AI Analyst", () => { setTab("ops"); jump(analyst.node); input.focus({ preventScroll: true }); }),
    tabBtn("data", "Frames & Rules", () => setTab("data")));
  const pop = el("div", { class: "pop", hidden: true, role: "dialog" });
  const togglePop = (kind) => {
    if (!pop.hidden && pop.dataset.kind === kind) { pop.hidden = true; return; }
    pop.dataset.kind = kind; pop.hidden = false; fillPop();
  };
  function fillPop() {
    if (pop.hidden) return;
    if (pop.dataset.kind === "info") {
      pop.replaceChildren(el("h4", { text: "About this demonstration" }), el("p", { text: D.disclaimer }), ...D.notes.map((n) => el("p", { class: "mut", text: n })),
        el("p", { class: "mut", text: "Follows the assignment's simulated-frame approach. It is separate from any benchmark on real footage." }),
        el("p", { class: "mut", text: "Keyboard: ← → step frames, Space plays or pauses while the monitor has focus." }));
    } else {
      const fb = el("input", { type: "checkbox", "data-a": "fallback", onchange: (e) => act({ type: "fallback", value: e.target.checked }) });
      fb.checked = st.forced;
      pop.replaceChildren(el("h4", { text: "Settings" }), el("label", { class: "chk" }, fb, "Deterministic answers only"),
        el("p", { class: "mut", text: `Model: ${st.model}` }),
        btn("Open classic view", () => act({ type: "classic" }), { a: "classic" }));
    }
  }
  const header = el("header", { class: "top" },
    el("div", { class: "brand" }, logo, el("div", {}, el("b", { text: "DroneGuard AI" }), el("small", { text: "Synthetic Security Monitoring" }))),
    tabs, el("div", { class: "sp" }),
    el("label", { class: "scn" }, el("small", { text: "Scenario" }), el("select", { "aria-label": "Current scenario" }, el("option", { value: D.scenario.id, text: `${D.scenario.id} · ${D.scenario.property}` }))),
    status, gem,
    el("div", { class: "popwrap" }, btn("Info", () => togglePop("info"), { icon: "info", bare: true, title: "About this demonstration", a: "info" }),
      btn("Settings", () => togglePop("settings"), { icon: "gear", bare: true, title: "Settings", a: "settings" }), pop));
  const banner = el("div", { class: "banner", role: "note" }, icon("events", 14), el("span", { text: D.banner }));

  // ---------------------------------------------------------------- KPIs
  const KC = { events: "#3b82f6", person: CLS.person, vehicle: CLS.vehicle, zones: "#a78bfa", high: SEV.HIGH };
  const kpis = el("div", { class: "kpis" }, D.kpis.map((k) => el("button", { type: "button", class: "kpi", "data-kpi": k.id, style: `--c:${KC[k.id]}`, title: k.action, onclick: () => onKpi(k.id) },
    el("span", { class: "kic" }, icon(k.id, 20)),
    el("span", { class: "ktx" }, el("span", { class: "kl", text: k.label }), el("span", { class: "kv", text: k.value }), el("span", { class: "kn", text: k.note })),
    el("span", { class: "kgo" }, icon("next", 14)))));
  function onKpi(id) {
    setTab("ops");
    if (id === "zones") { kpi = id; drawKpis(); jump(map.node); return; }
    const off = kpi === id && id !== "events";
    kpi = off ? null : id; filter = off ? emptyFilter() : kpiFilter(id); focus = null;
    applyFilter(); jump(alerts.node);
  }
  const drawKpis = () => kpis.querySelectorAll(".kpi").forEach((b) => { b.classList.toggle("on", b.dataset.kpi === kpi); b.setAttribute("aria-pressed", b.dataset.kpi === kpi); });

  // ---------------------------------------------------------------- scene drawing
  const bounds = (z) => { const xs = z.polygon.map((p) => p[0]), ys = z.polygon.map((p) => p[1]); return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]; };
  const pts = (a) => a.map((p) => p.join(",")).join(" ");
  const VB = `0 56 ${D.width} ${D.height - 92}`;
  const active = () => D.events.filter((e) => e.trigger_frame <= frame && frame <= e.end_frame);
  const fired = () => D.events.filter((e) => e.trigger_frame === frame);
  const dimmed = (o) => (filter.cls && o.object_type !== filter.cls) || (focus && o.track_id !== focus);
  function base(svg, id, mapMode) {
    svg.append(sv("defs", {}, sv("pattern", { id, width: 40, height: 40, patternUnits: "userSpaceOnUse" }, sv("path", { d: "M40 0H0V40", fill: "none", stroke: "#16233a", "stroke-width": 1 }))),
      sv("rect", { x: 0, y: 0, width: D.width, height: D.height, fill: "#0b1322" }), sv("rect", { x: 0, y: 0, width: D.width, height: D.height, fill: `url(#${id})` }));
    if (D.road) {
      const [x1, y1, x2, y2] = D.road;
      svg.append(sv("rect", { x: x1, y: y1, width: x2 - x1, height: y2 - y1, fill: "#17233a" }),
        sv("line", { x1: (x1 + x2) / 2, y1: y1 + 8, x2: (x1 + x2) / 2, y2: y2 - 30, stroke: "#33445f", "stroke-width": 3, "stroke-dasharray": "14 12" }),
        sv("text", { x: (x1 + x2) / 2, y: y2 - 10, "text-anchor": "middle", class: "zt2", text: "Approach road" }));
    }
    if (!mapMode && !layers.zones) return;
    const hot = new Map(fired().map((e) => [e.zone_id, SEV[e.severity]]));
    for (const z of D.zones) {
      const [x1, y1] = bounds(z), h = hot.get(z.zone_id), chosen = filter.zone === z.zone_id;
      const g = sv("g", { class: "zone", "data-zone": z.zone_id, opacity: filter.zone && !chosen ? 0.45 : 1 });
      g.append(sv("polygon", { points: pts(z.polygon), fill: h || z.color, "fill-opacity": h ? 0.2 : chosen ? 0.2 : 0.08, stroke: h || z.color, "stroke-width": h || chosen ? 4 : 2, "stroke-dasharray": z.kind === "restricted" ? "12 7" : "none", "stroke-linejoin": "round" }),
        sv("text", { x: x1 + 12, y: y1 + (mapMode ? 32 : 27), class: mapMode ? "zt big" : "zt", fill: z.color, text: z.name }));
      if (!mapMode) g.append(sv("text", { x: x1 + 12, y: y1 + 47, class: "zt2", text: z.zone_id }));
      if (mapMode) {
        g.setAttribute("tabindex", 0); g.setAttribute("role", "button"); g.setAttribute("aria-label", `Filter by ${z.name}`);
        const pick = () => setFilter({ zone: chosen ? "" : z.zone_id });
        g.addEventListener("click", pick); g.addEventListener("keydown", (e) => { if (e.key === "Enter") pick(); });
      }
      svg.append(g);
    }
  }
  function drone(svg, zid) {
    const z = zones[zid]; if (!z) return;
    const [, y1, x2] = bounds(z), x = x2 - 26, y = y1 + 26;
    svg.append(sv("g", { class: "drone", transform: `translate(${x},${y})` }, sv("circle", { r: 21, fill: "#38bdf8", "fill-opacity": 0.12 }),
      sv("path", { d: "M-10-10L10 10M10-10L-10 10", stroke: "#e0f2fe", "stroke-width": 3 }),
      [[-11, -11], [11, -11], [-11, 11], [11, 11]].map(([a, b]) => sv("circle", { cx: a, cy: b, r: 6, fill: "#0b1322", stroke: "#7dd3fc", "stroke-width": 2.5 }))));
  }
  const feedC = el("canvas", { class: "feedc", "aria-hidden": "true" });
  const feed = createFeed(D, feedC);
  const monitor = sv("svg", { viewBox: `0 0 ${FW} ${FH}`, class: "scene feedo", "data-k": "monitor", role: "img", "aria-label": "Simulated video feed" });
  const zoneL = sv("g"), pathL = sv("g"), objL = sv("g");
  monitor.append(zoneL, pathL, objL);
  const proj = (q) => feed.V.p(q[0], q[1]).map((v) => v.toFixed(1));
  let hot = new Map(), nodes = {};
  const toggleFocus = (id) => { focus = focus === id ? null : id; draw(); };
  function drawMonitor() {
    monitor.dataset.frame = frame;
    hot = new Map();
    for (const e of active()) for (const t of e.tracks) if (e.severity !== "INFO" || e.trigger_frame === frame) hot.set(t, SEV[e.severity]);
    for (const e of fired()) for (const t of e.tracks) hot.set(t, SEV[e.severity]);
    zoneL.replaceChildren(); pathL.replaceChildren(); objL.replaceChildren(); nodes = {};
    const zhot = new Map(fired().map((e) => [e.zone_id, SEV[e.severity]]));
    for (const z of D.zones) {
      const h = zhot.get(z.zone_id), chosen = filter.zone === z.zone_id;
      if (!layers.zones && !h && !chosen) continue;
      const c = h || z.color, [x1, y1] = bounds(z), [tx, ty] = feed.V.p(x1, y1);
      zoneL.append(sv("g", { class: "zone", "data-zone": z.zone_id },
        sv("polygon", { points: pts(z.polygon.map(proj)), fill: c, "fill-opacity": h ? 0.16 : 0.08, stroke: c, "stroke-width": h || chosen ? 3.5 : 2, "stroke-dasharray": z.kind === "restricted" ? "12 8" : "none" }),
        sv("text", { x: tx + 10, y: ty + 22, class: "fz", fill: c, text: z.name.toUpperCase() })));
    }
    const e = byId[sel];
    if (e && e.event_type === "TRACKING_CONTINUITY_LOST" && frame > e.start_frame && layers.boxes) {
      const o = feed.tracks[e.tracks[0]].at[e.evidence[e.evidence.length - 1].frame_number];
      const [x, y, w, h] = feed.box({ type: o.object_type, x: o.center[0], y: o.center[1], w: o.bbox[2] - o.bbox[0], h: o.bbox[3] - o.bbox[1], head: 0 });
      objL.append(sv("g", {}, sv("rect", { x, y, width: w, height: h, fill: "none", stroke: "#cbd5e1", "stroke-width": 2, "stroke-dasharray": "6 5" }),
        sv("rect", { x: x + w / 2 - 85, y: y - 28, width: 170, height: 24, rx: 3, fill: "#cbd5e1" }), sv("text", { x: x + w / 2, y: y - 11, "text-anchor": "middle", class: "tt", text: `${e.tracks[0]} last seen` })));
    }
    for (const { id } of poseAt(feed.tracks, frame, 0.5).sort((a, b) => a.ghost - b.ghost)) {
      const tr = feed.tracks[id], o = tr.at[frame] || tr.at[frame + 1];
      const c = hot.get(tr.id) || CLS[tr.type], op = dimmed(o) ? 0.25 : 1;
      const past = tr.list.filter((q) => q.frame_number <= frame).map((q) => proj(q.center));
      const path = sv("polyline", { class: "path", fill: "none", stroke: c, "stroke-width": 3, "stroke-linecap": "round", "stroke-linejoin": "round", opacity: op * 0.75 });
      if (layers.paths) pathL.append(path);
      const label = `${tr.id} · ${tr.type.toUpperCase()} ${o.confidence.toFixed(2)}`, lw = label.length * 9.1 + 14;
      const box = sv("rect", { fill: c, "fill-opacity": focus === tr.id ? 0.22 : 0.06, stroke: c, "stroke-width": 1.5 });
      const corner = sv("path", { fill: "none", stroke: c, "stroke-width": 4 });
      const tagG = sv("g", {}, sv("rect", { width: lw, height: 24, rx: 3, fill: c }), sv("text", { x: lw / 2, y: 17, "text-anchor": "middle", class: "tt", textLength: lw - 14, lengthAdjust: "spacingAndGlyphs", text: label }));
      const g = sv("g", { class: tr.at[frame] ? "obj" : "objin", "data-track": tr.id, onclick: () => toggleFocus(tr.id) },
        sv("title", { text: `${tr.id} · ${tr.type} · simulated confidence ${o.confidence}` }), box, layers.boxes ? [corner, tagG] : null);
      if (!layers.boxes) { box.setAttribute("fill-opacity", 0); box.setAttribute("stroke", "none"); }
      objL.append(g);
      nodes[tr.id] = { g, box, corner, tagG, path, past, lw, op };
    }
    paint();
  }
  function paint(t = 0) {
    const u = timer ? Math.max(0, pos - frame) : 0;
    const poses = poseAt(feed.tracks, frame, u);
    feed.render(poses, t, (p) => dimmed(p.obs));
    monitor.dataset.pos = (frame + u).toFixed(3);
    const placed = [];
    for (const p of poses.slice().sort((a, b) => a.y - b.y)) {
      const n = nodes[p.id]; if (!n) continue;
      const [x, y, w, h] = feed.box(p), k = 11;
      n.g.style.display = ""; n.g.setAttribute("opacity", n.op * p.alpha);
      n.g.dataset.x = p.x; n.g.dataset.y = p.y;
      for (const [a, v] of [["x", x], ["y", y], ["width", w], ["height", h]]) n.box.setAttribute(a, v.toFixed(1));
      n.corner.setAttribute("d", `M${x} ${y + k}V${y}H${x + k}M${x + w - k} ${y}H${x + w}V${y + k}M${x + w} ${y + h - k}V${y + h}H${x + w - k}M${x + k} ${y + h}H${x}V${y + h - k}`);
      let lx = Math.max(6, Math.min(FW - n.lw - 6, x + w / 2 - n.lw / 2)), ly = Math.max(78, y - 29);
      for (const q of placed) if (lx < q[0] + q[2] && lx + n.lw > q[0] && Math.abs(ly - q[1]) < 26) ly = q[1] + 27 < y + 4 ? q[1] + 27 : y + h + 5;
      placed.push([lx, ly, n.lw]);
      n.tagG.setAttribute("transform", `translate(${lx.toFixed(1)},${ly.toFixed(1)})`);
      const tr = u > 0 && !p.ghost ? [...n.past, proj([p.x, p.y])] : n.past;
      n.path.setAttribute("points", pts(tr));
    }
    for (const id in nodes) if (!poses.some((p) => p.id === id)) nodes[id].g.style.display = "none";
    prog.style.width = `${((frame - 1 + u) / Math.max(1, N - 1)) * 100}%`;
  }

  // ---------------------------------------------------------------- monitor panel
  const hudL = el("div", { class: "hud l" }), hudR = el("div", { class: "hud r" }), toast = el("div", { class: "toast" });
  const playB = btn("Play", () => { if (!timer) play(); }, { icon: "play", cls: "pri", a: "play" });
  const pauseB = btn("Pause", () => stop(), { icon: "pause", a: "pause" });
  const restartB = btn("Restart", () => { stop(true); frame = 1; play(); }, { icon: "restart", bare: true, title: "Restart playback", a: "restart" });
  const prevB = btn("Prev", () => seek(frame - 1), { icon: "prev", bare: true, title: "Previous frame", a: "prev" });
  const nextB = btn("Next", () => seek(frame + 1), { icon: "next", bare: true, title: "Next frame", a: "next" });
  const skipB = btn("Next alert", () => { const e = nextAlert(D.events, frame); if (e) select(e.event_id); }, { icon: "skip", title: "Jump to next alert", a: "skip" });
  const fullB = btn("Full screen", fullscreen, { icon: "full", bare: true, title: "Full screen", a: "full" });
  const rate = el("select", { "aria-label": "Playback speed", "data-a": "rate", onchange: (e) => { speed = Number(e.target.value); } },
    [[3200, "0.5×"], [1600, "1×"], [800, "2×"]].map(([v, t]) => el("option", { value: v, text: t, selected: v === 1600 })));
  const range = el("input", { type: "range", min: 1, max: N, "aria-label": "Simulated frame", "data-a": "range", oninput: (e) => seek(e.target.value) });
  const prog = el("i", { class: "prog" });
  const counter = el("span", { class: "count", "data-k": "counter" });
  const desc = el("div", { class: "desc", "data-k": "desc" });
  const dets = el("div", { class: "dets", "data-k": "dets" });
  const LN = { boxes: "Boxes", paths: "Paths", zones: "Zones" };
  const layerBox = el("div", { class: "layers" }, Object.keys(layers).map((k) => {
    const i = el("input", { type: "checkbox", "data-layer": k, onchange: (e) => { layers[k] = e.target.checked; drawMonitor(); } }); i.checked = layers[k];
    return el("label", { class: "chk" }, i, LN[k]);
  }));
  const mon = panel("monitor", "Live Video Monitoring", layerBox);
  mon.node.tabIndex = 0;
  const marks = el("div", { class: "smarks" }, D.events.map((e) => el("i", { style: `left:${((e.trigger_frame - 1) / Math.max(1, N - 1)) * 100}%;background:${SEV[e.severity]}`, title: `${e.event_id} · frame ${e.trigger_frame}` })));
  mon.body.append(el("div", { class: "stage" },
    el("div", { class: "screen feed" }, el("div", { class: "vp" }, feedC, monitor,
      el("div", { class: "fhud" }, hudL, hudR), el("div", { class: "reticle" }), el("i", { class: "cn a" }), el("i", { class: "cn b" }), el("i", { class: "cn c" }), el("i", { class: "cn d" }),
      el("div", { class: "fdisc", "data-k": "disclaimer", text: D.scene.disclaimer }))),
    el("div", { class: "scrub" }, el("div", { class: "bar2" }, el("div", { class: "rail" }, prog), marks, range), counter),
    el("div", { class: "ctrl" }, restartB, prevB, playB, pauseB, nextB, skipB, el("div", { class: "sp" }), rate, fullB),
    el("div", { class: "hudbar foot" }, toast)), desc, dets);
  mon.node.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT"].includes(e.target.tagName)) return;
    if (e.key === "ArrowRight") { e.preventDefault(); seek(frame + 1); }
    if (e.key === "ArrowLeft") { e.preventDefault(); seek(frame - 1); }
    if (e.key === " " && e.target === mon.node) { e.preventDefault(); timer ? stop() : play(); }
    if (e.key === "Escape") unmax();
  });
  function fullscreen() {
    const n = mon.node;
    if (document.fullscreenElement) return document.exitFullscreen();
    if (n.classList.contains("max")) return unmax();
    const max = () => { n.classList.add("max"); root.classList.add("maxed"); n.focus(); };
    if (n.requestFullscreen && document.fullscreenEnabled) n.requestFullscreen().catch(max);
    else max();
  }
  function unmax() { mon.node.classList.remove("max"); root.classList.remove("maxed"); }
  function setPlay() {
    playB.disabled = !!timer; pauseB.disabled = !timer;
    mon.node.classList.toggle("playing", !!timer); monitor.dataset.playing = timer ? "1" : "0";
  }
  function play() {
    if (frame >= N) frame = 1;
    pos = frame; let last = performance.now();
    const tick = (now) => {
      pos += Math.min(250, Math.max(0, now - last)) / speed; last = now;
      const c = clock(pos, N);
      if (!c.playing) { frame = c.frame; stop(); return; }
      timer = requestAnimationFrame(tick);
      if (c.frame !== frame) { frame = c.frame; draw(); }
      paint(now / 1000);
    };
    timer = requestAnimationFrame(tick);
    setPlay(); draw();
  }
  // Pausing settles on the authoritative frame so every panel shows the same record.
  function stop(quiet) { if (!timer) return; cancelAnimationFrame(timer); timer = null; pos = frame; setPlay(); if (!quiet) { draw(); sync(); } }
  function seek(f) { stop(true); frame = pos = clamp(f, N); draw(); sync(); }
  function select(id, scroll) {
    const e = byId[id]; if (!e) return;
    stop(true); setTab("ops");
    sel = id; frame = pos = e.trigger_frame; focus = null;
    if (!filterEvents([e], filter).length) { filter = emptyFilter(); kpi = null; applyFilter(); }
    draw(); drawEvidence(); sync();
    const item = list.querySelector(".al.on");
    if (item) list.scrollTop = Math.max(0, item.offsetTop - 8);
    if (scroll === "evidence") { unmax(); if (document.fullscreenElement) document.exitFullscreen(); }
    if (scroll) jump(scroll === "evidence" ? evid.node : mon.node);
  }

  // ---------------------------------------------------------------- overview
  const over = panel("overview", "AI Detection Overview");
  const series = {};
  function classBlock(c, title) {
    const d = D.charts[c], max = Math.max(1, ...d.zones.map((z) => z.value)), top = Math.max(1, ...d.series);
    const now = el("b", { "data-k": `now-${c}` });
    const bars = el("div", { class: "spark" }, d.series.map((v, i) => el("button", { type: "button", style: `--h:${(v / top) * 100}%;--c:${CLS[c]}`, title: `Frame ${i + 1}: ${v} ${c} track${v === 1 ? "" : "s"}`, "aria-label": `Frame ${i + 1}: ${v} ${c}`, onclick: () => seek(i + 1) })));
    series[c] = { bars, now, d };
    return el("div", { class: "chart", "data-chart": c }, el("div", { class: "ch" }, el("h4", {}, el("i", { style: `background:${CLS[c]}` }), title), el("span", { class: "mut" }, now, " in frame")),
      bars, el("div", { class: "axis" }, el("span", { text: "F1" }), el("span", { text: "Tracks per frame" }), el("span", { text: `F${N}` })),
      el("div", { class: "rows" }, d.zones.map((z) => el("button", { type: "button", class: "row", disabled: !z.key, "data-f": `${c}:${z.key}`, title: z.key ? `Filter ${c} alerts in ${z.label}` : "Outside any zone", onclick: () => setFilter({ ...emptyFilter(), cls: c, zone: z.key }) },
        el("span", { text: z.label }), el("span", { class: "bar" }, el("i", { style: `width:${(z.value / max) * 100}%;background:${CLS[c]}` })), el("b", { text: z.value })))),
      el("small", { class: "mut", text: "Distinct tracks seen in each zone" }));
  }
  function donut(key, title, data, colors) {
    const total = data.reduce((a, b) => a + b.value, 0), R = 34, L = 2 * Math.PI * R;
    let off = 0;
    const svg = sv("svg", { viewBox: "0 0 90 90", class: "donut", role: "img", "aria-label": title }, sv("circle", { cx: 45, cy: 45, r: R, fill: "none", stroke: "#1b2840", "stroke-width": 13 }));
    const pick = (k) => setFilter({ ...emptyFilter(), [key]: filter[key] === k ? "" : k });
    for (const d of data) {
      if (!d.value) continue;
      const len = (d.value / total) * L;
      svg.append(sv("circle", { cx: 45, cy: 45, r: R, fill: "none", stroke: colors[d.key], "stroke-width": 13, "stroke-dasharray": `${Math.max(0, len - 2)} ${L}`, "stroke-dashoffset": -off, transform: "rotate(-90 45 45)", class: "seg", onclick: () => pick(d.key) }, sv("title", { text: `${d.label}: ${d.value}` })));
      off += len;
    }
    svg.append(sv("text", { x: 45, y: 49, "text-anchor": "middle", class: "dn", text: total }), sv("text", { x: 45, y: 62, "text-anchor": "middle", class: "dl", text: "events" }));
    return el("div", { class: "chart", "data-chart": key }, el("div", { class: "ch" }, el("h4", { text: title })), el("div", { class: "dwrap" }, svg,
      el("div", { class: "legend" }, data.map((d) => el("button", { type: "button", class: "lg", "data-f": `${key}:${d.key}`, onclick: () => pick(d.key) }, el("i", { style: `background:${colors[d.key]}` }), el("span", { text: d.label }), el("b", { text: d.value }))))));
  }
  over.body.append(classBlock("person", "Person tracks"), classBlock("vehicle", "Vehicle tracks"),
    el("div", { class: "donuts" }, donut("category", "Event category", D.charts.category, CAT), donut("severity", "Event severity", D.charts.severity, SEV)));

  // ---------------------------------------------------------------- alerts
  const shown = el("span", { class: "mut num", "data-k": "shown" });
  const alerts = panel("alerts", "Recent Security Alerts", shown);
  const sels = {};
  const mkSel = (k, label, opts) => (sels[k] = el("select", { "aria-label": label, "data-filter": k, onchange: (e) => setFilter({ [k]: e.target.value }) },
    el("option", { value: "", text: label }), opts.map(([v, t]) => el("option", { value: v, text: t }))));
  const types = [...new Set(D.events.map((e) => e.event_type))];
  const list = el("div", { class: "list", "data-k": "list" });
  const chips = el("div", { class: "chips" });
  alerts.body.append(el("div", { class: "filters" }, mkSel("severity", "All severities", D.severities.map((s) => [s, s])),
    mkSel("type", "All event types", types.map((t) => [t, D.labels[t]])), mkSel("cls", "All objects", [["person", "Person"], ["vehicle", "Vehicle"]]),
    mkSel("zone", "All zones", D.zones.map((z) => [z.zone_id, z.name]))), chips, list);
  function setFilter(p) { filter = { ...filter, ...p }; kpi = null; applyFilter(); }
  function applyFilter() {
    for (const k in sels) { sels[k].value = filter[k]; sels[k].classList.toggle("set", !!filter[k]); }
    const any = Object.values(filter).some(Boolean);
    chips.replaceChildren(...(any ? [filter.category ? el("span", { class: "chip", text: D.charts.category.find((c) => c.key === filter.category).label }) : null,
      el("button", { type: "button", class: "link", "data-a": "reset", text: "Clear filters", onclick: () => setFilter(emptyFilter()) })].filter(Boolean) : []));
    over.body.querySelectorAll("[data-f]").forEach((b) => { const [a, v] = b.dataset.f.split(":"); b.classList.toggle("on", a === "person" || a === "vehicle" ? filter.cls === a && filter.zone === v : filter[a] === v); });
    const evs = filterEvents(D.events, filter).slice().reverse();
    shown.textContent = `${evs.length} / ${D.events.length}`;
    list.replaceChildren(...(evs.length ? evs.map((e) => el("button", { type: "button", class: "al", "data-ev": e.event_id, style: `--c:${SEV[e.severity]}`, onclick: () => select(e.event_id) },
      el("div", { class: "a1" }, sevTag(e.severity), el("b", { text: e.label }), el("span", { class: "sp" }), el("span", { class: "fr", text: `F${e.trigger_frame}` })),
      el("div", { class: "a2" }, el("span", { class: "mono", text: e.tracks.join(", ") }), el("span", { text: e.zone_name }), el("span", { class: "mono mut", text: e.event_id })),
      el("p", { text: e.short }))) : [el("div", { class: "empty", text: "No simulated alerts match these filters." })]));
    drawKpis(); draw();
  }

  // ---------------------------------------------------------------- timeline
  const tl = panel("timeline", "Event Timeline", el("span", { class: "tkey" }, el("i", { class: "k1" }), "Start", el("i", { class: "k2" }), "Trigger", el("i", { class: "k3" }), "Current frame"));
  const X = (f) => `${((f - 0.5) / N) * 100}%`;
  const marker = el("div", { class: "marker", "data-k": "marker" });
  const lanes = el("div", { class: "lanes" });
  for (const e of D.events) {
    lanes.append(el("div", { class: "lane", "data-ev": e.event_id, style: `--c:${SEV[e.severity]}` },
      el("button", { type: "button", class: "lname", onclick: () => select(e.event_id) }, el("i"), el("span", { text: e.label })),
      el("div", { class: "track", onclick: (ev) => { const r = ev.currentTarget.getBoundingClientRect(); seek(Math.floor(((ev.clientX - r.left) / r.width) * N) + 1); } },
        el("span", { class: "span", style: `left:${X(e.start_frame)};width:${((e.end_frame - e.start_frame) / N) * 100}%` }),
        el("button", { type: "button", class: "ms", style: `left:${X(e.start_frame)}`, title: `${e.event_id} starts at frame ${e.start_frame}`, "aria-label": `${e.event_id} start frame ${e.start_frame}`, onclick: (ev) => { ev.stopPropagation(); select(e.event_id); seek(e.start_frame); } }),
        el("button", { type: "button", class: "mt", "data-mark": e.event_id, style: `left:${X(e.trigger_frame)}`, title: `${e.event_id} · ${e.severity} · triggered at frame ${e.trigger_frame}`, "aria-label": `${e.event_id} ${e.label}, frame ${e.trigger_frame}`, onclick: (ev) => { ev.stopPropagation(); select(e.event_id); } }))));
  }
  lanes.append(el("div", { class: "lane ax" }, el("span", { class: "mut", text: "Simulated frame" }), el("div", { class: "ticks" }, D.frames.map((f) => el("button", { type: "button", text: f.frame_number, "data-tick": f.frame_number, onclick: () => seek(f.frame_number) })))));
  lanes.append(el("div", { class: "overlay" }, marker));
  tl.body.append(lanes, el("div", { class: "tkey" }, D.severities.map((s) => el("span", {}, el("i", { style: `background:${SEV[s]}` }), s)), el("span", { class: "sp" }), "Click a marker to open the alert, or the track to seek"));

  // ---------------------------------------------------------------- map
  const mapInfo = el("span", { class: "mut num", "data-k": "mapinfo" });
  const map = panel("map", "Site Activity Map", mapInfo);
  const mapSvg = sv("svg", { viewBox: VB, class: "scene map", "data-k": "map", role: "group", "aria-label": "Site activity map" });
  map.body.append(el("div", { class: "screen" }, mapSvg), el("div", { class: "tkey wrap" },
    el("span", {}, el("i", { style: `background:${CLS.person}` }), "Person"), el("span", {}, el("i", { style: `background:${CLS.vehicle}` }), "Vehicle"),
    el("span", {}, el("i", { class: "k2", style: `background:${SEV.HIGH}` }), "Event raised"), el("span", {}, el("i", { class: "k1" }), "Waypoint"), el("span", { class: "mut", text: "Click a marker to seek or a zone to filter" })));
  const spots = {};
  { const used = {};
    for (const e of D.events) { const n = (used[e.zone_id] = (used[e.zone_id] || 0) + 1) - 1; const [, , x2, y2] = bounds(zones[e.zone_id]); spots[e.event_id] = [x2 - 26 - n * 40, y2 - 26]; } }
  function drawMap() {
    mapSvg.replaceChildren(); mapSvg.dataset.frame = frame;
    base(mapSvg, "g2", true);
    drone(mapSvg, cur().focus_zone_id);
    for (const [id, p] of Object.entries(paths)) {
      const c = CLS[p[0].object_type], dim = dimmed(p[0]);
      mapSvg.append(sv("polyline", { points: pts(p.map((q) => q.center)), fill: "none", stroke: c, "stroke-width": 2, opacity: 0.15 }));
      const done = p.filter((q) => q.frame_number <= frame);
      if (done.length > 1) mapSvg.append(sv("polyline", { class: "mpath", "data-track": id, points: pts(done.map((q) => q.center)), fill: "none", stroke: c, "stroke-width": 5, "stroke-linejoin": "round", opacity: dim ? 0.2 : 0.85 }));
    }
    for (const [id, p] of Object.entries(paths)) {
      const c = CLS[p[0].object_type], dim = dimmed(p[0]);
      let prev = null;
      for (const q of p) {
        if (prev && Math.hypot(q.center[0] - prev[0], q.center[1] - prev[1]) < 40) continue;
        prev = q.center;
        if (q.frame_number === frame) continue;
        mapSvg.append(sv("circle", { class: "mwp", "data-go": q.frame_number, cx: q.center[0], cy: q.center[1], r: 8, fill: "#0b1322", stroke: c, "stroke-width": 3, opacity: dim ? 0.2 : 0.9, onclick: () => seek(q.frame_number) }, sv("title", { text: `${id} · go to frame ${q.frame_number}` })));
      }
    }
    for (const [id, p] of Object.entries(paths)) {
      const c = CLS[p[0].object_type], dim = dimmed(p[0]), last = p.find((q) => q.frame_number === frame);
      if (last) {
        const [cx, cy] = last.center;
        mapSvg.append(sv("g", { class: "mobj", "data-track": id, "data-x": cx, "data-y": cy, opacity: dim ? 0.25 : 1, onclick: () => toggleFocus(id) }, sv("title", { text: `${id} · ${last.object_type}` }),
          sv("circle", { cx, cy, r: 22, fill: c, "fill-opacity": focus === id ? 0.45 : 0.2 }),
          last.object_type === "person" ? sv("circle", { cx, cy, r: 11, fill: c, stroke: "#0b1322", "stroke-width": 3 }) : sv("rect", { x: cx - 15, y: cy - 10, width: 30, height: 20, rx: 5, fill: c, stroke: "#0b1322", "stroke-width": 3 })));
      }
    }
    const raised = D.events.filter((e) => e.trigger_frame <= frame);
    for (const e of raised) {
      const [x, y] = spots[e.event_id];
      mapSvg.append(sv("g", { class: "mev", "data-ev": e.event_id, transform: `translate(${x},${y})`, tabindex: 0, role: "button", "aria-label": `${e.event_id} ${e.label}`, onclick: () => select(e.event_id), onkeydown: (k) => { if (k.key === "Enter") select(e.event_id); } },
        sv("title", { text: `${e.event_id} · ${e.label} · frame ${e.trigger_frame}` }),
        sv("rect", { x: -13, y: -13, width: 26, height: 26, rx: 4, transform: "rotate(45)", fill: SEV[e.severity], stroke: e.event_id === sel ? "#fff" : "#0b1322", "stroke-width": 3 }),
        sv("text", { y: 6, "text-anchor": "middle", class: "tt", text: Number(e.event_id.slice(-4)) })));
    }
    mapInfo.textContent = `Frame ${frame} · ${cur().objects.length} tracks · ${raised.length} events`;
  }

  // ---------------------------------------------------------------- evidence
  const evid = panel("evidence", "Evidence Inspector");
  const pairs = (o) => el("div", { class: "pairs" }, kv(o).map(([k, v]) => el("span", {}, el("small", { text: k }), el("b", { text: v }))));
  function drawEvidence() {
    const e = byId[sel];
    if (!e) { evid.body.replaceChildren(el("div", { class: "empty", text: "Select an alert." })); return; }
    evid.node.dataset.ev = e.event_id;
    const f = (k, v) => el("div", {}, el("small", { text: k }), el("b", { text: v }));
    const p = e.provenance;
    evid.body.replaceChildren(
      el("div", { class: "evhead", style: `--c:${SEV[e.severity]}` }, el("div", { class: "a1" }, sevTag(e.severity), el("b", { text: e.label }), el("span", { class: "mono mut", text: e.event_id }), el("span", { class: "sp" }),
        btn("Ask analyst", () => { jump(analyst.node); ask(`Show evidence for ${e.event_id}.`); }, { icon: "spark", a: "askev" })),
        el("p", { text: e.explanation }), el("small", { class: "mut", text: e.meaning })),
      el("div", { class: "facts" }, f("Event type", e.event_type), f("Demo track", e.tracks.join(", ")), f("Zone", `${e.zone_id}`), f("Trigger frame", e.trigger_frame),
        f("Span", `${e.start_frame}–${e.end_frame}`), f("Rule", `${e.rule_id} v${e.rule_version}`), e.authorization ? f("Simulated authorization", e.authorization.status) : null),
      el("div", { class: "two" }, el("div", {}, el("h5", { text: "Thresholds" }), pairs(e.thresholds)), el("div", {}, el("h5", { text: "Measured" }), pairs(e.measured))),
      table(["Evidence", "Role", "Frame", "Track", "Observation", "Box", "Conf."], e.evidence.map((v) => [v.evidence_id, pretty(v.role),
        el("button", { type: "button", class: "link", "data-go": v.frame_number, text: `Frame ${v.frame_number}`, onclick: () => { seek(v.frame_number); jump(mon.node); } }), v.track_id, v.obs_id, v.bbox.join(", "), v.confidence.toFixed(2)])),
      el("div", { class: "prov" }, el("span", { class: "mut", text: `Provenance: frames ${p.footage} · evidence ${p.evidence} · zone ${p.zone} · event ${p.event} · ${p.origin}` }),
        el("details", {}, el("summary", { text: "Full event record" }), el("pre", { text: JSON.stringify(e.record, null, 2) }))));
  }
  function table(cols, rows) {
    return el("div", { class: "tw" }, el("table", {}, el("thead", {}, el("tr", {}, cols.map((c) => el("th", { text: c })))),
      el("tbody", {}, rows.map((r) => el("tr", {}, r.map((c) => el("td", {}, c instanceof Node ? c : String(c))))))));
  }

  // ---------------------------------------------------------------- lower cards
  const tele = el("div", { class: "mc", "data-card": "telemetry" });
  const cards = el("div", { class: "cards" }, D.cards.map((c) => el("div", { class: "mc", "data-card": c.id },
    el("div", { class: "mh" }, icon(c.id), el("h4", { text: c.title })),
    el("div", { class: "mv" }, el("b", { text: c.value }), el("span", { class: "mut", text: c.unit })),
    el("dl", {}, c.rows.map(([k, v]) => [el("dt", { text: k }), el("dd", { text: v })]).flat()),
    el("div", { class: "links" }, c.events.length ? c.events.map(evLink) : el("small", { class: "mut", text: c.empty })))), tele);
  function evLink(id) { const e = byId[id]; return el("button", { type: "button", class: "evl", "data-link": id, style: `--c:${SEV[e.severity]}`, title: e.label, text: `${id} · F${e.trigger_frame}`, onclick: () => select(id, "monitor") }); }
  function drawTele() {
    const t = cur().telemetry, all = D.frames.map((f) => f.telemetry.battery_percent), lo = Math.min(...all), hi = Math.max(...all);
    const line = all.map((v, i) => [(i / Math.max(1, N - 1)) * 200, 4 + ((hi - v) / Math.max(1, hi - lo)) * 24]);
    tele.replaceChildren(el("div", { class: "mh" }, icon("drone"), el("h4", { text: "Drone Telemetry" }), el("span", { class: "sp" }), el("span", { class: "mono mut", text: t.drone_id })),
      el("div", { class: "tg" }, [["Battery", `${t.battery_percent}%`], ["Altitude", `${t.altitude_m} m`], ["Link", `${t.link_quality_percent}%`], ["GPS sats", t.gps_satellites]].map(([k, v]) => el("div", {}, el("small", { text: k }), el("b", { text: v })))),
      sv("svg", { viewBox: "0 0 200 32", preserveAspectRatio: "none", class: "bl", role: "img", "aria-label": "Battery across frames" }, sv("polyline", { points: pts(line), fill: "none", stroke: "#34d399", "stroke-width": 2, "vector-effect": "non-scaling-stroke" }), sv("circle", { cx: line[frame - 1][0], cy: line[frame - 1][1], r: 3.5, fill: "#fff" })),
      el("small", { class: "mut", text: `${t.flight_status} · ${t.monitoring_status} · ${zones[t.focus_zone_id]?.name || ""} · F${frame}` }));
  }

  // ---------------------------------------------------------------- analyst
  const mode = el("span", { class: "pill", "data-k": "mode" });
  const analyst = panel("analyst", "AI Security Analyst", mode, btn("Clear", () => act({ type: "clear" }), { a: "clear", title: "Clear conversation" }));
  const log = el("div", { class: "log", "data-k": "log", "aria-live": "polite" });
  const input = el("input", { type: "text", placeholder: "Ask about the simulated patrol…", "aria-label": "Ask the analyst", maxlength: st.max_chars, autocomplete: "off" });
  const sendB = el("button", { type: "submit", class: "btn pri", "data-a": "send" }, icon("send"), el("span", { text: "Ask" }));
  const err = el("div", { class: "err", role: "alert" });
  const ctxSel = el("select", { "aria-label": "Alert meant by this alert", "data-a": "ctx", onchange: (e) => { sel = e.target.value; draw(); drawEvidence(); sync(); } }, D.events.map((e) => el("option", { value: e.event_id, text: `${e.event_id} · ${e.label}` })));
  const ctx = el("label", { class: "mut ctx" }, el("span", { text: "“This alert” refers to" }), ctxSel);
  const sugg = el("div", { class: "sugg" }, el("h5", { text: "Suggested questions" }), st.questions.map((q, i) => el("button", { type: "button", "data-q": i, text: q, onclick: () => ask(q) })), ctx);
  analyst.body.append(el("div", { class: "chat" }, sugg, el("div", { class: "conv" }, log, err,
    el("form", { onsubmit: (e) => { e.preventDefault(); const q = input.value.trim(); if (q && ask(q)) input.value = ""; } }, input, sendB))));
  function ask(q) {
    if (waiting !== null) return false;
    waiting = st.seq; askedFor = sel; drawChat(q); act({ type: "ask", question: q }); return true;
  }
  const REASON = { forced: "deterministic mode on", llm_unavailable: "Gemini not configured", grounding_failed: "Gemini text failed grounding", no_data: "no records to explain", llm_failed: "Gemini unavailable", llm_rate_limited: "Gemini rate limited" };
  const reason = (r) => REASON[r] || (String(r).startsWith("limit_") ? "request limit reached" : pretty(String(r || "unavailable")));
  function facts(text) {
    const box = el("div", { class: "ft" }); let ul = null;
    for (const ln of text.split("\n")) {
      if (!ln.trim()) continue;
      if (ln.startsWith("- ")) { if (!ul) box.append((ul = el("ul"))); ul.append(el("li", { text: ln.slice(2) })); } else { ul = null; box.append(el("p", { text: ln })); }
    }
    return box;
  }
  function drawChat(pending) {
    const live = st.gemini && !st.forced;
    mode.className = "pill " + (live ? "ok" : "warn"); mode.replaceChildren(el("i"), live ? "Gemini + grounding" : "Deterministic fallback");
    sendB.disabled = waiting !== null; sugg.querySelectorAll("button").forEach((b) => (b.disabled = waiting !== null));
    const items = [];
    if (!st.messages.length && !pending) items.push(el("div", { class: "empty" }, icon("spark", 22), el("p", { text: "Ask about simulated events, tracks, zones, frames or telemetry." }), el("small", { text: "Facts come from read-only tools. Gemini may add one sentence only if it passes grounding checks." })));
    st.messages.forEach((m, i) => {
      const long = m.facts.length > 900, body = facts(m.facts);
      if (long) body.classList.add("clip");
      const more = long ? el("button", { type: "button", class: "link", text: "Show all facts", onclick: () => { body.classList.toggle("clip"); more.textContent = body.classList.contains("clip") ? "Show all facts" : "Show less"; } }) : null;
      items.push(el("div", { class: "msg u", text: m.question }), el("div", { class: "msg a", "data-msg": i },
        el("div", { class: "a1", title: m.disclaimer }, sim(), m.fallback ? el("span", { class: "src fb", text: `Deterministic fallback · ${reason(m.reason)}` }) : el("span", { class: "src ok", text: "Grounded Gemini explanation" })),
        m.explanation ? el("p", { class: "lead", text: m.explanation }) : null, body, more, m.notice ? el("p", { class: "err", text: m.notice }) : null,
        m.events.length || m.frames.length ? el("div", { class: "links" }, m.events.map((e) => evLink(e.id)), m.frames.map((f) => el("button", { type: "button", class: "fl", "data-go": f, text: `Frame ${f}`, onclick: () => { seek(f); jump(mon.node); } }))) : null,
        m.evidence.length || m.tracks.length ? el("details", {}, el("summary", { text: `Evidence references (${m.evidence.length})` }), el("p", { class: "mono", text: `Tracks: ${m.tracks.join(", ") || "none"}` }), el("p", { class: "mono", text: m.evidence.join(", ") || "No evidence records" })) : null,
        el("small", { class: "mut mono", text: `${m.plan} · ${m.latency_ms} ms` })));
    });
    if (pending) items.push(el("div", { class: "msg u", text: pending }), el("div", { class: "msg a wait" }, el("span", { class: "spin" }), "Checking simulated records…"));
    log.replaceChildren(...items); log.scrollTop = log.scrollHeight;
    const lastQ = [...log.querySelectorAll(".msg.u")].pop(); if (lastQ && lastQ.offsetTop < log.scrollTop) log.scrollTop = lastQ.offsetTop - 10;
    err.textContent = st.error || "";
  }

  // ---------------------------------------------------------------- data tab
  const fmt = (o) => kv(o).map(([k, v]) => `${k} = ${v}`).join(", ");
  const raw = el("pre"), rawSel = el("select", { "aria-label": "Frame record", onchange: (e) => (raw.textContent = JSON.stringify(D.frames[e.target.value - 1], null, 2)) }, D.frames.map((f) => el("option", { value: f.frame_number, text: `Frame ${f.frame_number}` })));
  raw.textContent = JSON.stringify(D.frames[0], null, 2);
  const dp = (id, title, ...k) => { const p = panel(id, title); p.body.append(...k); return p.node; };
  const dataTab = el("div", { class: "stack", hidden: true },
    dp("frames", "Simulated Frame Sequence", table(["Frame", "Title", "Description", "Tracks", "Flight", "Status", "Focus", "Battery", "Alerts"], D.frames.map((f) => [
      el("button", { type: "button", class: "link", text: f.frame_number, onclick: () => { setTab("ops"); seek(f.frame_number); jump(mon.node); } }), f.title, f.description, f.objects.map((o) => o.track_id).join(", "),
      f.telemetry.flight_status, f.telemetry.monitoring_status, zones[f.focus_zone_id].name, `${f.telemetry.battery_percent}%`, el("div", { class: "links" }, D.events.filter((e) => e.trigger_frame === f.frame_number).map((e) => evLink(e.event_id)))])),
      el("details", {}, el("summary", { text: "Inspect a full frame record" }), rawSel, raw)),
    dp("zones", "Fictional Zones", table(["Zone ID", "Name", "Kind", "Alerts", "Rules"], D.zones.map((z) => [z.zone_id, z.name, pretty(z.kind), z.event_count, z.rules.map((r) => D.labels[r.event_type]).join(", ") || "none"]))),
    dp("rules", "Rules and Thresholds", el("p", { class: "mut", text: `Zone stay detection: ${fmt(D.stay)}` }), table(["Rule", "Event type", "Severity", "Zones", "Thresholds", "Meaning"], D.rules.map((r) => [r.rule_id, r.event_type, sevTag(r.severity), r.zones.join(", "), fmt(r.thresholds) || "stay settings", r.meaning]))),
    dp("checks", "Authorization Checks", table(["Track", "Zone", "Frame", "Status", "Fictional record"], D.checks.map((c) => [c.track_id, c.zone_id, c.checked_frame, c.status, c.authorization_ref || "none"]))));

  // ---------------------------------------------------------------- assembly
  const ops = el("div", { class: "stack" }, kpis, el("div", { class: "main" }, mon.node, over.node, alerts.node),
    el("div", { class: "mid" }, tl.node, map.node),
    el("div", { class: "sect" }, el("h3", { text: "Monitoring Summary" }), sim(), el("span", { class: "mut", text: "Counts from the simulated scenario records" })), cards,
    el("div", { class: "low" }, evid.node, analyst.node));
  function setTab(t) { tab = t; ops.hidden = t !== "ops"; dataTab.hidden = t !== "data"; tabs.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.tab === t)); }
  root.replaceChildren(el("div", { class: "stick" }, header, banner), ops, dataTab, el("footer", { class: "mut", text: `${D.disclaimer} ${D.notes[1]} ${D.notes[2]}` }));
  const outside = (e) => { if (!pop.hidden && !e.composedPath().some((n) => n.classList && n.classList.contains("popwrap"))) pop.hidden = true; };
  document.addEventListener("click", outside);

  function drawHeader() {
    const t = cur().telemetry;
    status.className = "pill " + (t.monitoring_status === "MONITORING" ? "ok" : "info");
    status.replaceChildren(el("i"), `Simulated · ${t.monitoring_status}`);
    const live = st.gemini && !st.forced;
    gem.className = "pill " + (live ? "ok" : "warn");
    gem.replaceChildren(el("i"), live ? "Gemini available" : st.gemini ? "Gemini off · fallback" : "Gemini unavailable · fallback");
    gem.title = st.model;
  }
  function draw() {
    const f = cur(), t = f.telemetry;
    root.dataset.frame = frame; root.dataset.event = sel || "";
    drawHeader(); drawMonitor(); drawMap(); drawTele();
    hudL.replaceChildren(el("b", { class: "live" }, el("i"), "SIMULATED LIVE"), el("span", { class: "cam", text: D.scene.camera }), el("span", { "data-k": "dstatus", text: `DRONE ${t.monitoring_status}` }));
    hudR.replaceChildren(...[["FRAME", `${frame}/${N}`], ["MODE", t.flight_status], ["BAT", `${t.battery_percent}%`], ["ALT", `${t.altitude_m} m`]].map(([k, v]) => el("span", {}, el("small", { text: k }), v)));
    toast.replaceChildren(el("b", { class: "ftitle", text: f.title }), ...(fired().length ? fired().map((e) => el("button", { type: "button", style: `--c:${SEV[e.severity]}`, onclick: () => select(e.event_id, "evidence") }, sevTag(e.severity), el("span", { text: `${e.label} · ${e.tracks.join(", ")}` }), el("span", { class: "link", text: "Evidence" }))) : [el("span", { class: "mut", text: "No alert fired in this frame" })]));
    range.value = frame; counter.textContent = `${frame} / ${N}`;
    prevB.disabled = frame === 1; nextB.disabled = frame === N; skipB.disabled = !nextAlert(D.events, frame);
    desc.replaceChildren(el("span", { text: f.description.replace(/^\[SIMULATED\]\s*/, "") }), el("small", { class: "mut", text: `${D.events.filter((e) => e.trigger_frame <= frame).length} of ${D.events.length} simulated alerts raised so far` }));
    dets.replaceChildren(...f.objects.map((o) => el("button", { type: "button", class: "det" + (focus === o.track_id ? " on" : ""), style: `--c:${CLS[o.object_type]}`, title: `Box [${o.bbox.join(", ")}] · ${o.obs_id}`, onclick: () => { focus = focus === o.track_id ? null : o.track_id; draw(); } },
      el("i"), el("b", { text: o.track_id }), el("span", { text: `${o.object_type} · ${o.zone_id ? zones[o.zone_id].name : "Outside zones"} · ${o.confidence.toFixed(2)}` }))));
    for (const c in series) { const s = series[c]; s.now.textContent = s.d.series[frame - 1]; [...s.bars.children].forEach((b, i) => b.classList.toggle("on", i === frame - 1)); }
    root.querySelectorAll(".al,.lane[data-ev]").forEach((n) => n.classList.toggle("on", n.dataset.ev === sel));
    const vis = new Set(filterEvents(D.events, filter).map((e) => e.event_id));
    lanes.querySelectorAll(".lane[data-ev]").forEach((n) => n.classList.toggle("dim", !vis.has(n.dataset.ev)));
    lanes.querySelectorAll("[data-tick]").forEach((n) => n.classList.toggle("on", Number(n.dataset.tick) === frame));
    marker.style.left = X(frame); marker.dataset.frame = frame;
    ctxSel.value = sel;
  }
  function update(c) {
    C = c; const prev = st; st = c.data.state;
    const answered = st.seq !== prev.seq;
    if (answered || (waiting !== null && st.seq !== waiting)) waiting = null;
    if (answered && byId[st.event] && sel === askedFor && st.event !== sel) { sel = st.event; drawEvidence(); }
    draw(); fillPop();
    if (waiting === null && (answered || JSON.stringify([st.messages.length, st.forced, st.gemini, st.error]) !== JSON.stringify([prev.messages.length, prev.forced, prev.gemini, prev.error]))) drawChat();
  }
  setTab(tab); setPlay(); applyFilter(); drawEvidence(); drawChat();
  requestAnimationFrame(() => { const i = list.querySelector(".al.on"); if (i) list.scrollTop = Math.max(0, i.offsetTop - 8); });
  return { update, destroy: () => { stop(true); clearTimeout(syncT); document.removeEventListener("click", outside); } };
}
