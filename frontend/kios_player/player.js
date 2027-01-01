const SEV = { HIGH: "#d62728", MEDIUM: "#f08c00", LOW: "#e0c200", INFO: "#4c8bd6" };
const LANE = { HIGH: 0, MEDIUM: 1, LOW: 2, INFO: 3 };
const CLS = ["#00e5ff", "#f5f5f5"];
const CLASS_NAMES = ["person", "car"];

function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") n.className = v; else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v);
  }
  n.append(...kids.filter((k) => k !== null && k !== undefined));
  return n;
}
const badge = (c, t) => el("span", { class: "b " + c, text: t });
const kv = (o) => Object.entries(o).filter(([, v]) => v !== null).map(([k, v]) => `${k} = ${v}`).join(", ") || "none";

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".kp");
  if (root._kp) { root._kp.update(data); return () => root._kp.destroy(); }
  let dead = false, api = null, pending = data;
  root._kp = { update: (d) => (api ? api.update(d) : (pending = d)), destroy: () => { dead = true; if (api) api.destroy(); delete root._kp; } };
  try {
    if (!data.payload || !Array.isArray(data.payload.tracks)) throw new Error("invalid overlay data");
    api = start(root, data.payload, pending);
  } catch (e) {
    root.querySelector(".kp-msg").textContent = "Could not load overlay data: " + e.message;
  }
  return () => { if (root._kp) root._kp.destroy(); };
}

function index(tracks, n) {
  // tracks: [id, cls, [frame, x1, y1, x2, y2, conf*100, ...]]
  const by = Array.from({ length: n + 2 }, () => []);
  for (const [id, c, a] of tracks) for (let i = 0; i < a.length; i += 6)
    by[a[i]].push({ id, c, x1: a[i + 1], y1: a[i + 2], x2: a[i + 3], y2: a[i + 4], conf: a[i + 5] });
  return by;
}

function resolveMediaUrl(raw) {
  if (!raw || /^https?:\/\//i.test(raw) || raw.startsWith("data:") || raw.startsWith("blob:")) return raw;
  const rel = raw.replace(/^\/+/, "");
  const cfg = (typeof window !== "undefined" && window.__streamlit) || {};
  for (const base of [cfg.BACKEND_BASE_URL, cfg.DOWNLOAD_ASSETS_BASE_URL, cfg.MAIN_PAGE_BASE_URL]) {
    if (!base) continue;
    try {
      const u = new URL(base, window.location.href);
      u.pathname = u.pathname.replace(/\/+$/, "") + "/";
      return new URL(rel, u).href;
    } catch {}
  }
  return new URL(rel, document.baseURI || window.location.href).href;
}

function start(root, P, data) {
  const $ = (s) => root.querySelector(s);
  const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d"), msg = $(".kp-msg");
  const N = P.frames, fps = P.fps;
  canvas.width = P.width; canvas.height = P.height;
  const pred = index(P.tracks, N);
  const histories = Object.fromEntries(P.tracks.map(([id, , points]) => [id, points]));
  const events = P.events;
  const zones = Object.fromEntries((P.zones || []).map((z) => [z.zone_id, z]));
  const byId = Object.fromEntries(events.map((e) => [e.event_id, e]));
  let frame = 1, sel = null, focus = null, nonce = null, ready = false, raf = 0, ro = null;
  const range = $(".kp-range"), num = $(".kp-num"), play = $('[data-a="play"]');
  range.max = num.max = N; num.value = 1;
  $(".kp-total").textContent = `/ ${N}`; $(".kp-end").textContent = `frame ${N}`;
  $(".kp-stamp").textContent = P.disclaimer;

  const clamp = (f) => Math.max(1, Math.min(N, Math.round(Number(f) || 1)));
  const toFrame = (t) => clamp(Math.floor(t * fps) + 1);
  const members = (e) => new Set([e.pred_track_id, ...e.related_track_ids]);

  function position(seconds = video.currentTime) {
    const total = Number.isFinite(video.duration) ? video.duration : N / fps;
    $(".kp-position").textContent = `${Math.max(0, seconds).toFixed(2)} / ${total.toFixed(2)} s`;
  }

  function label(text, x, y, color) {
    ctx.font = "bold 20px sans-serif";
    const w = ctx.measureText(text).width + 10;
    x = Math.max(0, Math.min(P.width - w, x)); y = Math.max(24, y);
    ctx.fillStyle = "rgba(0,0,0,.75)"; ctx.fillRect(x, y - 22, w, 24);
    ctx.fillStyle = color; ctx.fillText(text, x + 5, y - 5);
  }
  function box(o, color, w, dash = []) {
    ctx.setLineDash(dash); ctx.strokeStyle = color; ctx.lineWidth = w;
    ctx.strokeRect(o.x1, o.y1, o.x2 - o.x1, o.y2 - o.y1); ctx.setLineDash([]);
  }

  function trail(id, color) {
    const points = histories[id];
    if (!points) return;
    const firstFrame = Math.max(1, frame - 24);
    let previousFrame = null, count = 0;
    ctx.beginPath();
    for (let i = 0; i < points.length; i += 6) {
      const f = points[i];
      if (f < firstFrame) continue;
      if (f > frame) break;
      const x = (points[i + 1] + points[i + 3]) / 2;
      const y = (points[i + 2] + points[i + 4]) / 2;
      if (previousFrame === null || f - previousFrame > 4) ctx.moveTo(x, y);
      else { ctx.lineTo(x, y); count++; }
      previousFrame = f;
    }
    if (count) {
      ctx.globalAlpha = 0.72;
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }

  function draw() {
    ctx.clearRect(0, 0, P.width, P.height);
    if ($(".t-zones").checked) for (const z of P.zones) {
      const on = sel && sel.zone_id === z.zone_id;
      ctx.beginPath(); z.polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
      ctx.globalAlpha = on ? 0.35 : 0.16; ctx.fillStyle = z.color; ctx.fill(); ctx.globalAlpha = 1;
      ctx.setLineDash(on ? [] : [10, 6]); ctx.strokeStyle = z.color; ctx.lineWidth = on ? 5 : 3; ctx.stroke(); ctx.setLineDash([]);
      const top = z.polygon.reduce((a, b) => (b[1] < a[1] ? b : a));
      label("FICTIONAL " + z.zone_id.replace("SIM-ZONE-", ""), top[0], top[1] + 24, z.color);
    }
    const hot = new Map();
    for (const e of events) if (e.start_frame <= frame && frame <= e.end_frame) for (const t of members(e)) hot.set(t, SEV[e.severity]);
    const mine = sel ? members(sel) : new Set();
    if (focus) mine.add(focus);
    const all = $(".t-labels").checked;
    if ($(".t-tracks").checked) {
      for (const o of pred[frame]) trail(o.id, mine.has(o.id) ? "#ffeb3b" : hot.get(o.id) || CLS[o.c]);
      const late = [];
      for (const o of pred[frame]) {
        if (mine.has(o.id) || hot.has(o.id)) { late.push(o); continue; }
        box(o, CLS[o.c], 2);
        if (all) label(`P-${o.id} ${CLASS_NAMES[o.c]} ${o.conf.toFixed(2)}`, o.x1, o.y1, CLS[o.c]);
      }
      late.forEach((o, i) => {
        const c = mine.has(o.id) ? "#ffeb3b" : hot.get(o.id);
        const crowded = late.slice(0, i).filter((p) => Math.abs(p.x1 - o.x1) < 150 && Math.abs(p.y1 - o.y1) < 60).length;
        box(o, c, mine.has(o.id) ? 5 : 4);
        label(`P-${o.id} ${CLASS_NAMES[o.c]} ${o.conf.toFixed(2)}`, o.x1, o.y1 - 2 - crowded * 32, c);
      });
      if (sel && sel.event_type === "TRACKING_CONTINUITY_LOST" && frame > sel.start_frame) {
        const [x1, y1, x2, y2] = sel.evidence[sel.evidence.length - 1].bbox;
        box({ x1, y1, x2, y2 }, "#ffeb3b", 3, [6, 5]);
        label(`P-${sel.pred_track_id} last seen f${sel.start_frame}`, x1, y1 - 2, "#ffeb3b");
      }
    }
    const c = [0, 0]; pred[frame].forEach((o) => c[o.c]++);
    let s = `Frame ${frame}: ${c[0]} predicted person tracks, ${c[1]} predicted car tracks.`;
    const t = P.telemetry[frame - 1];
    s += ` Simulated telemetry: battery ${t[1]}%, altitude ${t[0]} m, link ${t[2]}%.`;
    $(".kp-status").textContent = s;
  }

  function show(f) {
    frame = f; range.value = f; root.dataset.frame = f;
    if (root.getRootNode().activeElement !== num) num.value = f;
    $(".kp-head").style.left = ((f - 1) / (N - 1)) * 100 + "%";
    position();
    draw();
  }
  function seek(f) {
    video.pause(); f = clamp(f); show(f); num.value = f;
    if (ready) { video.currentTime = (f - 0.5) / fps; position(video.currentTime); }
  }

  function tick(_, meta) {
    if (!video.paused) show(toFrame(meta ? meta.mediaTime : video.currentTime));
    loop();
  }
  function loop() { raf = video.requestVideoFrameCallback ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick); }
  loop();
  // Backup sync for when the browser throttles frame callbacks.
  const backup = setInterval(() => {
    if (video.paused || video.seeking) return;
    const f = toFrame(video.currentTime);
    if (f - frame > 2) show(f);
  }, 1000 / fps);
  video.addEventListener("loadedmetadata", () => { ready = true; msg.textContent = ""; position(); seek(frame); });
  video.addEventListener("error", () => { msg.textContent = "The video could not be played in this browser."; });
  video.addEventListener("play", () => (play.textContent = "Pause"));
  video.addEventListener("pause", () => { play.textContent = "Play"; if (video.seeking || video.ended) return;
    // Hold the frame already drawn; currentTime can be a frame off the presented one.
    const f = toFrame(video.currentTime);
    seek(Math.abs(f - frame) <= 3 ? frame : f);
  });
  video.addEventListener("ended", () => {
    if (video.ended && !video.seeking) show(N);
  });
  video.src = resolveMediaUrl(data.video);

  const toggle = () => { if (!ready) return; if (video.paused) { if (frame >= N) video.currentTime = 0; video.play().catch(() => {}); } else video.pause(); };
  root.querySelectorAll("[data-a]").forEach((b) => b.addEventListener("click", () => (b.dataset.a === "play" ? toggle() : seek(frame + Number(b.dataset.a)))));
  range.addEventListener("input", () => seek(range.value));
  num.addEventListener("change", () => seek(num.value));
  $(".kp-rate").addEventListener("change", (e) => (video.playbackRate = Number(e.target.value)));
  root.querySelectorAll('input[type="checkbox"]').forEach((c) => c.addEventListener("change", draw));
  root.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT"].includes(e.target.tagName)) return;
    if (e.key === "ArrowRight") { e.preventDefault(); seek(frame + 1); }
    if (e.key === "ArrowLeft") { e.preventDefault(); seek(frame - 1); }
  });

  function auth(e) {
    const a = e.authorization;
    if (!a) return el("div", { class: "auth" }, badge("sim", "SIMULATED"), el("div", { text: "Authorization: not applicable to person tracks." }));
    return el("div", { class: "auth" }, badge("sim", "SIMULATED"), el("div", {}, el("b", { text: "Authorization: " }), a.status),
      el("div", { text: a.authorization_ref ? `Fixture ${a.authorization_ref} (${a.grant_type})` : "No fictional record is assigned to this track." }),
      el("div", { class: "muted", text: `Checked at frame ${a.checked_frame}. Says nothing about the real vehicle.` }));
  }
  function evidence(e) {
    const dl = el("dl");
    const rows = [["Event", e.event_id], ["Type", e.event_type], ["Category", e.category], ["Severity", e.severity],
      ["Predicted track", [...members(e)].map((t) => "P-" + t).join(", ") + ` (${e.class_name})`],
      ["Zone", `${e.zone_id} · ${zones[e.zone_id].name}`], ["Trigger frame", e.trigger_frame],
      ["Start–end", `${e.start_frame}–${e.end_frame}`], ["Rule", `${e.rule_id} v${e.rule_version} (policy v${e.policy_version})`],
      ["Thresholds", kv(e.thresholds)], ["Measured", kv(e.measured)]];
    for (const [k, v] of rows) dl.append(el("dt", { text: k }), el("dd", { text: v }));
    const p = e.provenance;
    $(".kp-evidence").replaceChildren(badge("sim", "SIMULATED EVENT"), el("p", { text: e.explanation }), el("p", { class: "muted", text: e.meaning }), dl, auth(e),
      badge("pred", "MODEL PREDICTION EVIDENCE"),
      ...e.evidence.map((v) => el("button", { class: "ev", onclick: () => seek(v.frame_number),
        text: `${v.evidence_id} · ${v.role} · P-${v.pred_track_id} · frame ${v.frame_number} · conf ${v.confidence} · [${v.bbox.join(", ")}]` })),
      el("p", { class: "muted", text: `Provenance: footage ${p.footage}; evidence ${p.evidence}; event ${p.event}; zone ${p.zone}; scenario ${p.scenario_id}; predictions ${p.prediction_sha256.slice(0, 12)}.` }));
  }
  function select(id) {
    const e = byId[id]; if (!e) return;
    sel = e; focus = null;
    root.querySelectorAll("[data-ev]").forEach((n) => n.classList.toggle("sel", n.dataset.ev === id));
    const item = $(".al.sel");
    if (item) $(".kp-list").scrollTop = item.offsetTop - 40;
    evidence(e); seek(e.evidence_frame);
  }
  function list() {
    const f = $(".kp-filter").value;
    $(".kp-list").replaceChildren(...events.filter((e) => !f || e.event_type === f).map((e) => {
      const b = el("button", { class: "al" + (sel && sel.event_id === e.event_id ? " sel" : ""), "data-ev": e.event_id, onclick: () => select(e.event_id) },
        el("b", { text: e.event_type }), el("span", { text: `${e.event_id} · ${e.severity} · P-${e.pred_track_id} · frame ${e.trigger_frame}` }));
      b.style.borderLeftColor = SEV[e.severity]; return b;
    }));
    if (!$(".kp-list").children.length) $(".kp-list").append(el("p", { class: "muted", text: " No qualifying events." }));
  }
  {
    $(".kp-legend").append(...P.zones.map((z) => { const i = el("i"); i.style.background = z.color; return el("span", {}, i, `${z.zone_id}: ${z.name}`); }));
    const tl = $(".kp-timeline");
    tl.addEventListener("click", (ev) => { const r = tl.getBoundingClientRect(); seek(1 + ((ev.clientX - r.left) / r.width) * (N - 1)); });
    const marks = events.map((e) => {
      const m = el("button", { class: "mk", "data-ev": e.event_id, title: `${e.event_id} ${e.event_type} (frame ${e.trigger_frame})`,
        "aria-label": `${e.event_id} ${e.event_type}`, onclick: (ev) => { ev.stopPropagation(); select(e.event_id); } });
      Object.assign(m.style, { left: ((e.trigger_frame - 1) / (N - 1)) * 100 + "%", background: SEV[e.severity] });
      tl.append(m);
      return { e, m };
    });
    // Stack markers that would overlap in one lane, keeping their horizontal position exact.
    const layout = () => {
      const w = tl.clientWidth || 600;
      let top = 4;
      for (const sev of Object.keys(LANE)) {
        const ends = [];
        for (const { e, m } of marks) {
          if (e.severity !== sev) continue;
          const x = ((e.trigger_frame - 1) / (N - 1)) * w;
          let row = ends.findIndex((end) => x - end >= 15);
          if (row < 0) row = ends.length;
          ends[row] = x;
          m.style.top = top + row * 15 + "px";
          m.classList.toggle("alt", row % 2 === 1);
        }
        top += Math.max(1, ends.length) * 15;
      }
      tl.style.height = top + 3 + "px";
    };
    layout();
    ro = new ResizeObserver(layout); ro.observe(tl);
    $(".kp-filter").append(el("option", { value: "", text: `All event types (${events.length})` }),
      ...P.types.map((t) => el("option", { value: t, text: `${t} (${events.filter((e) => e.event_type === t).length})` })));
    $(".kp-filter").addEventListener("change", list);
    list();
  }
  canvas.addEventListener("click", (ev) => {
    const r = canvas.getBoundingClientRect(), x = ((ev.clientX - r.left) / r.width) * P.width, y = ((ev.clientY - r.top) / r.height) * P.height;
    const hit = pred[frame].find((o) => x >= o.x1 - 4 && x <= o.x2 + 4 && y >= o.y1 - 4 && y <= o.y2 + 4);
    focus = hit ? hit.id : null; draw();
  });

  function update(d) {
    if (d.nonce && d.nonce !== nonce) { nonce = d.nonce; select(d.jump); }
  }
  show(1); update(data);
  return { update, destroy: () => { clearInterval(backup); if (ro) ro.disconnect(); video.pause(); if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(raf); else cancelAnimationFrame(raf); } };
}
