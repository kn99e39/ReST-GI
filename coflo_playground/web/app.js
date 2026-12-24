// Viewport client of the CoFLO playground. The server sends linear float images with a JSON header; this page tone-maps
// them, draws the movable objects as an overlay, and posts scene / camera / settings commands.
(function () {
  "use strict";
  const M = window.PG;
  const $ = (id) => document.getElementById(id);
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const S = {
    info: null, up: "z", objects: [], cfg: null, camera: null, header: null, status: null,
    image: null, ids: null, patches: null, pointer: null, w: 0, h: 0, frame: 0,
    exposure: 0, filmic: false, autoExposed: false,
    selected: null, hover: null, drag: null,
    seq: 0, sentSeq: 0, dirtyScene: false, dirtyCamera: false, sending: false, adopt: true,
    settingsHold: 0, fps: 0, lastFrameAt: 0, size: 512,
  };
  const image = $("image"), overlay = $("overlay"), wrap = $("wrap"), stage = $("stage");
  const ictx = image.getContext("2d"), octx = overlay.getContext("2d");
  let imageData = null;

  // ------------------------------------------------------------------------------------------------ formatting
  const fmtMs = (v) => (v == null ? "–" : v >= 1000 ? (v / 1000).toFixed(2) + " s" : v >= 100 ? v.toFixed(0) + " ms" : v.toFixed(1) + " ms");
  const fmtGB = (v) => (v == null ? "–" : (v / 1e9).toFixed(2) + " GB");
  const fmtCount = (v) => (v >= 1e6 ? (v / 1e6).toFixed(v >= 1e7 ? 0 : 1) + " M" : v >= 1e3 ? (v / 1e3).toFixed(0) + " k" : String(v));
  const label = (k) => k.replace(/^state_/, "").replace(/_/g, " ");

  function table(el, rows) {
    // rows: [key, value text, {bar: fraction, cls}]
    el.textContent = "";
    for (const [k, v, opt] of rows) {
      const tr = el.insertRow();
      if (opt && opt.cls) tr.className = opt.cls;
      const a = tr.insertCell(); a.className = "k"; a.textContent = k;
      const b = tr.insertCell(); b.className = "v"; b.textContent = v == null ? "" : v;
      if (opt && opt.bar != null) {
        const c = tr.insertCell(); c.className = "b";
        const d = document.createElement("div"); d.className = "bar";
        d.style.width = Math.max(1, Math.round(100 * Math.min(1, opt.bar))) + "%";
        c.appendChild(d);
      } else if (opt && opt.span) { b.colSpan = 2; }
    }
  }

  // ------------------------------------------------------------------------------------------------ server I/O
  async function post(cmd) {
    try {
      await fetch("/cmd", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cmd) });
    } catch (e) { /* the frame loop reports a lost connection */ }
  }

  function pump() {
    if (S.sending) return;
    let cmd = null;
    if (S.dirtyScene) {
      S.dirtyScene = false;
      S.sentSeq = ++S.seq;
      cmd = { type: "scene", config: S.cfg, seq: S.sentSeq };
    } else if (S.dirtyCamera) {
      S.dirtyCamera = false;
      cmd = { type: "camera", camera: S.camera };
    }
    if (cmd) {
      S.sending = true;
      post(cmd).finally(() => { S.sending = false; });
    }
  }

  function sendSettings(values) {
    S.settingsHold = performance.now() + 1500;
    post({ type: "settings", values });
  }

  async function loadInfo() {
    const info = await (await fetch("/info")).json();
    S.info = info;
    S.up = info.scene.up;
    S.objects = info.scene.objects;
    S.cfg = clone(info.config);
    S.camera = clone(info.camera);
    S.adopt = true;
    S.seq = S.sentSeq = 0;
    $("title").textContent = info.scene.title;
    const sc = info.scene;
    const bits = [sc.backend === "mock" ? "mock backend" : sc.partition ? "CoFLO, candidate mesh partition" : "canonical CoFLO"];
    if (sc.patches) bits.push(sc.patches + " patches");
    if (sc.state_bytes) bits.push("state " + fmtGB(sc.state_bytes));
    if (sc.edit_mode) bits.push("edit: " + sc.edit_mode);
    $("subtitle").textContent = bits.join(" · ");
    $("notes").textContent = (sc.notes || []).join(" ");
    buildObjects();
    buildSettings(info);
  }

  // Frames travel as float16; a page opened with ?raw asks for the float32 values instead.
  const RAW = new URLSearchParams(location.search).has("raw");
  let halfTable = null;
  function fromHalf(u16) {
    if (!halfTable) {
      halfTable = new Float32Array(65536);
      for (let i = 0; i < 65536; i++) {
        const s = i & 0x8000 ? -1 : 1, e = (i >> 10) & 31, m = i & 1023;
        halfTable[i] = e === 31 ? (m ? NaN : s * Infinity) : e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * 2 ** -24 * m;
      }
    }
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) out[i] = halfTable[u16[i]];
    return out;
  }

  async function frameLoop() {
    for (;;) {
      try {
        const r = await fetch(`/frame?after=${S.frame}&timeout=10${RAW ? "" : "&enc=f2"}`);
        if (r.status === 200) onFrame(await r.arrayBuffer());
        else if (r.status !== 204) await sleep(500);
      } catch (e) {
        $("hud").textContent = "disconnected – is the playground still running?";
        await sleep(1000);
      }
    }
  }

  async function statusLoop() {
    for (;;) {
      try {
        const st = await (await fetch("/status")).json();
        if (st.frame < S.frame) { S.frame = 0; await loadInfo(); }      // the server was restarted
        S.status = st;
        renderStatus();
      } catch (e) { /* ignore */ }
      await sleep(400);
    }
  }

  function onFrame(buf) {
    const n = new DataView(buf).getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
    const w = header.width, h = header.height, off = 4 + n;
    const half = header.image === "f2";
    S.image = half ? fromHalf(new Uint16Array(buf, off, w * h * 3)) : new Float32Array(buf, off, w * h * 3);
    if (header.ids) { S.ids = new Uint8Array(buf, off + w * h * (half ? 6 : 12), w * h); S.idsW = w; }
    // the patch indices follow the byte-sized ids, so they need an aligned copy
    const at = off + w * h * ((half ? 6 : 12) + (header.ids ? 1 : 0));
    S.patches = header.patches ? new Int32Array(buf.slice(at, at + 4 * w * h)) : null;
    S.header = header;
    S.frame = header.frame;
    S.status = header.status;
    if (header.rejected) {
      const key = `${header.rejected.kind}:${header.scene_seq || 0}:${header.rejected.reason}`;
      if (key !== S.rejKey) { S.rejKey = key; S.rejAt = performance.now(); }
    } else S.rejKey = null;
    if (w !== S.w || h !== S.h) {
      S.w = w; S.h = h;
      image.width = w; image.height = h;
      imageData = ictx.createImageData(w, h);
    }
    const now = performance.now();
    if (S.lastFrameAt) {
      const dt = now - S.lastFrameAt;
      S.fps = S.fps ? 0.8 * S.fps + 0.2 * (1000 / dt) : 1000 / dt;
    }
    S.lastFrameAt = now;
    if (S.adopt) {
      S.cfg = clone(header.config);
      S.camera = clone(header.camera);
      S.adopt = false;
    } else if (!S.drag && !S.dirtyScene && !S.sending && (header.scene_seq || 0) >= S.sentSeq && !objectInputFocused()) {
      S.cfg = clone(header.config);          // the configuration in force (after a rejection it is the last valid one)
    }
    if (!S.autoExposed && header.spp > 0) {
      const ev = M.autoExposure(S.image, 0.9, 0.6);
      if (isFinite(ev)) { S.exposure = Math.max(-8, Math.min(8, Math.round(ev * 10) / 10)); S.autoExposed = true; syncExposure(); }
    }
    paint();
    renderStats();
    if (performance.now() > S.settingsHold) syncSettings(header.settings);
  }

  function paint() {
    if (!S.image || !imageData) return;
    M.tonemap(S.image, imageData.data, S.exposure, S.filmic);
    if (S.patches) M.drawPatches(S.patches, imageData.data, S.w, S.h, S.header.settings.patch_view);
    ictx.putImageData(imageData, 0, 0);
  }

  // ------------------------------------------------------------------------------------------------ panels
  function renderStatus() {
    const st = S.status, h = S.header;
    const tag = $("state-tag");
    let cls = "none", text = "none";
    if (st && st.stage === "build") { cls = "busy"; text = "building: " + (st.detail || ""); }
    else if (h && h.state.present) { cls = h.state.stale ? "warn" : "ok"; text = h.state.stale ? "stale" : "current"; }
    tag.className = "tag " + cls;
    tag.textContent = text;
    const err = $("error");
    if (st && st.error) { err.style.display = "block"; err.textContent = st.error + "\n\n" + (st.trace || ""); }
    else if (!S.scriptError) err.style.display = "none";
    if (h) {
      const f = h.timing.frame || {};
      const lines = [
        `${S.fps ? S.fps.toFixed(1) : "–"} fps   ${fmtMs(f.total)} / frame`,
        `${h.width}×${h.height}   ${h.spp} spp` + (h.state.present ? `   state ${h.state_spp} spp` : ""),
        `state: ${text}`,
      ];
      if (S.patches) lines.push(S.pointer ? M.patchName(patchAt(S.pointer), S.info.scene.patch_surfaces) : "point at a patch for its index");
      $("hud").textContent = lines.join("\n");
    } else if (st) {
      $("hud").textContent = st.stage === "frame" ? "first frame (compiling kernels)…" : `${st.stage} ${st.detail || ""}`;
    }
    const toast = $("toast");
    const rej = h && h.rejected;
    if (rej && performance.now() - (S.rejAt || 0) < 4000) { toast.style.display = "block"; toast.textContent = `${rej.kind} rejected: ${rej.reason}`; }
    else toast.style.display = "none";
  }

  function renderStats() {
    const h = S.header;
    if (!h) return;
    const T = h.timing, f = T.frame || {};
    const rows = [];
    for (const [k, v] of Object.entries(f)) if (typeof v === "number" && k !== "total" && k !== "spp") rows.push([label(k), fmtMs(v)]);
    rows.push(["total (" + (f.kind || "–") + ", " + (f.spp || 0) + " spp)", fmtMs(f.total), { cls: "total" }]);
    rows.push(["arrival rate", S.fps ? S.fps.toFixed(1) + " fps" : "–"]);
    rows.push(["accumulated", `${h.spp} / ${h.settings.target_spp} spp`]);
    table($("t-frame"), rows);

    const e = [];
    for (const [k, v] of Object.entries(T.apply || {})) if (k !== "total") e.push([label(k), typeof v === "number" ? fmtMs(v) : String(v)]);
    e.push(["scene update total", fmtMs((T.apply || {}).total), { cls: "total" }]);
    e.push(["edit → preview frame", fmtMs(h.latency.edit_to_preview_ms)]);
    e.push(["edit → updated state", fmtMs(h.latency.edit_to_state_ms)]);
    e.push(["builds aborted by edits", String(T.build_aborted || 0)]);
    table($("t-edit"), e);

    const b = [], B = T.build || {};
    const total = B.total || 0;
    for (const [k, v] of Object.entries(B)) {
      if (k === "total" || k === "round") continue;
      if (typeof v === "number") b.push([label(k), fmtMs(v), { bar: total ? v / total : 0 }]);
      else b.push([label(k), String(v), { span: true }]);
    }
    if (total) b.push(["total" + (B.round ? ` (round ${B.round + 1})` : ""), fmtMs(total), { cls: "total", span: true }]);
    const st = h.state;
    if (st.budget) b.push(["built with", `${st.budget.launches} × ${fmtCount(st.budget.packets)} packets`, { span: true }]);
    b.push(["rounds averaged", String(st.rounds || 0), { span: true }]);
    table($("t-build"), b);

    const m = h.memory || {}, mr = [];
    if (m.device_total != null) {
      mr.push(["device free / total", `${fmtGB(m.device_free)} / ${fmtGB(m.device_total)}`]);
      mr.push(["torch allocated / reserved", `${fmtGB(m.torch_allocated)} / ${fmtGB(m.torch_reserved)}`]);
      mr.push(["one outgoing state", fmtGB(m.state_bytes)]);
      mr.push(["state summed on", m.state_memory || "–"]);
      mr.push(["scene builds", `${m.scene_builds} (budget ≈ ${m.scene_build_budget} per process)`]);
      mr.push(["edit mode", m.edit_mode || "–"]);
      if (m.edit_fallback) mr.push(["in-place edit failed", m.edit_fallback]);
    } else mr.push(["backend", m.backend || "–"]);
    table($("t-memory"), mr);
    renderStatus();
    refreshObjects();
  }

  // ------------------------------------------------------------------------------------------------ objects panel
  const AX = ["x", "y", "z"];
  function objectInputFocused() {
    const a = document.activeElement;
    return !!(a && a.dataset && a.dataset.obj);
  }

  function buildObjects() {
    const host = $("objects");
    host.textContent = "";
    S.objects.forEach((o, index) => {
      const div = document.createElement("div");
      div.className = "obj"; div.id = "obj-" + o.id;
      const name = document.createElement("div"); name.className = "name";
      const b = document.createElement("b"); b.textContent = o.label;
      const tag = document.createElement("span"); tag.className = "tag none"; tag.id = "range-" + o.id;
      name.append(b, tag);
      name.addEventListener("click", () => { S.selected = index; });
      const grid = document.createElement("div"); grid.className = "xyz";
      const fields = AX.map((a, i) => [a, i]).concat(o.yaw ? [["yaw °", 3]] : []);
      for (const [text, i] of fields) {
        const cell = document.createElement("div");
        const l = document.createElement("label"); l.textContent = text; l.htmlFor = `in-${o.id}-${i}`;
        const input = document.createElement("input");
        input.type = "number"; input.step = i === 3 ? "1" : "0.01"; input.id = `in-${o.id}-${i}`;
        input.dataset.obj = o.id; input.dataset.axis = String(i);
        input.addEventListener("change", () => {
          const v = parseFloat(input.value);
          if (!isFinite(v)) return;
          if (i === 3) S.cfg[o.id].yaw = (v * Math.PI) / 180;
          else S.cfg[o.id].pos[i] = v;
          S.selected = index;
          S.dirtyScene = true;
        });
        cell.append(l, input);
        grid.appendChild(cell);
      }
      div.append(name, grid);
      host.appendChild(div);
    });
  }

  function inRange(o, c) {
    const t = o.trained;
    if (!t) return null;
    for (let i = 0; i < 3; i++) if (c.pos[i] < t.min[i] - 1e-6 || c.pos[i] > t.max[i] + 1e-6) return false;
    if (t.yaw && (c.yaw < t.yaw[0] - 1e-6 || c.yaw > t.yaw[1] + 1e-6)) return false;
    return true;
  }

  function refreshObjects() {
    if (!S.cfg) return;
    S.objects.forEach((o, index) => {
      const c = S.cfg[o.id];
      if (!c) return;
      const div = $("obj-" + o.id);
      div.classList.toggle("sel", S.selected === index);
      for (let i = 0; i < 4; i++) {
        const input = $(`in-${o.id}-${i}`);
        if (!input || document.activeElement === input) continue;
        const text = i === 3 ? ((c.yaw * 180) / Math.PI).toFixed(1) : c.pos[i].toFixed(3);
        if (input.value !== text) input.value = text;
      }
      const tag = $("range-" + o.id), r = inRange(o, c);
      tag.className = "tag " + (r == null ? "none" : r ? "ok" : "warn");
      tag.textContent = r == null ? "no training range" : r ? "in training range" : "outside training range";
      if (o.trained) tag.title = `generator training range: ${JSON.stringify(o.trained)}`;
    });
  }

  // ------------------------------------------------------------------------------------------------ settings
  function buildSettings(info) {
    const sel = $("s-preset");
    sel.textContent = "";
    for (const k of Object.keys(info.presets)) {
      const o = document.createElement("option"); o.value = k;
      o.textContent = `${k} (${info.presets[k].launches} × 2^${Math.log2(info.presets[k].packets)})`;
      sel.appendChild(o);
    }
    const custom = document.createElement("option"); custom.value = "custom"; custom.textContent = "custom";
    sel.appendChild(custom);
    syncSettings(info.settings);
    syncExposure();
  }

  function presetOf(s) {
    for (const [k, p] of Object.entries(S.info.presets)) if (p.launches === s.launches && p.packets === s.packets) return k;
    return "custom";
  }

  function syncSettings(s) {
    if (!s || !S.info) return;
    const active = document.activeElement;
    const set = (id, v) => { const el = $(id); if (el !== active && String(el.value) !== String(v)) el.value = v; };
    set("s-preset", presetOf(s));
    set("s-launches", s.launches); $("v-launches").textContent = s.launches;
    set("s-packets", Math.round(Math.log2(s.packets))); $("v-packets").textContent = "2^" + Math.round(Math.log2(s.packets));
    set("s-refine", s.refine_rounds); $("v-refine").textContent = s.refine_rounds;
    if ($("s-auto") !== active) $("s-auto").checked = !!s.auto_update;
    set("s-channel", s.channel);
    set("s-patch", s.patch_view);
    set("s-res", s.resolution);
    set("s-preview", s.preview_spp); $("v-preview").textContent = s.preview_spp;
    set("s-target", Math.round(Math.log2(s.target_spp))); $("v-target").textContent = s.target_spp;
    $("budget-note").textContent = `${fmtCount(s.launches * s.packets)} packets per sampled pass (Phase D: 134 M). ` +
      `A change rebuilds the state.`;
  }

  function syncExposure() {
    $("s-exposure").value = S.exposure;
    $("v-exposure").textContent = (S.exposure >= 0 ? "+" : "") + S.exposure.toFixed(1) + " EV";
    $("s-filmic").checked = S.filmic;
  }

  function bindSettings() {
    $("s-preset").addEventListener("change", (e) => { if (e.target.value !== "custom") sendSettings({ preset: e.target.value }); });
    const slider = (id, out, show, send) => {
      $(id).addEventListener("input", (e) => { S.settingsHold = performance.now() + 1500; $(out).textContent = show(+e.target.value); });
      $(id).addEventListener("change", (e) => sendSettings(send(+e.target.value)));
    };
    slider("s-launches", "v-launches", (v) => v, (v) => ({ launches: v }));
    slider("s-packets", "v-packets", (v) => "2^" + v, (v) => ({ packets: Math.pow(2, v) }));
    slider("s-refine", "v-refine", (v) => v, (v) => ({ refine_rounds: v }));
    slider("s-preview", "v-preview", (v) => v, (v) => ({ preview_spp: v }));
    slider("s-target", "v-target", (v) => Math.pow(2, v), (v) => ({ target_spp: Math.pow(2, v) }));
    $("s-auto").addEventListener("change", (e) => sendSettings({ auto_update: e.target.checked }));
    $("s-channel").addEventListener("change", (e) => sendSettings({ channel: e.target.value }));
    $("s-patch").addEventListener("change", (e) => sendSettings({ patch_view: e.target.value }));
    $("s-res").addEventListener("change", (e) => sendSettings({ resolution: +e.target.value }));
    $("s-exposure").addEventListener("input", (e) => { S.exposure = +e.target.value; S.autoExposed = true; syncExposure(); paint(); });
    $("s-filmic").addEventListener("change", (e) => { S.filmic = e.target.checked; paint(); });
    $("b-auto-exposure").addEventListener("click", () => {
      if (!S.image) return;
      const ev = M.autoExposure(S.image, 0.9, 0.6);
      if (isFinite(ev)) { S.exposure = Math.max(-8, Math.min(8, Math.round(ev * 10) / 10)); syncExposure(); paint(); }
    });
    $("b-build").addEventListener("click", () => post({ type: "action", name: "build" }));
    $("b-drop").addEventListener("click", () => post({ type: "action", name: "drop_state" }));
    $("b-reset-scene").addEventListener("click", () => { S.cfg = clone(S.info.config); S.dirtyScene = true; });
    $("b-reset-camera").addEventListener("click", () => { S.camera = clone(S.info.camera); S.dirtyCamera = true; });
  }

  // ------------------------------------------------------------------------------------------------ overlay
  function layout() {
    const size = Math.max(64, Math.floor(Math.min(stage.clientWidth, stage.clientHeight) - 24));
    S.size = size;
    wrap.style.width = size + "px"; wrap.style.height = size + "px";
    const dpr = window.devicePixelRatio || 1;
    overlay.width = Math.round(size * dpr); overlay.height = Math.round(size * dpr);
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  const toPx = (p) => [((p.x + 1) / 2) * S.size, ((1 - p.y) / 2) * S.size];

  function handlePx(o, b) {
    const c = S.cfg[o.id];
    const p = c && M.project(c.pos, b);
    return p ? toPx(p) : null;
  }

  function drawOverlay() {
    octx.clearRect(0, 0, S.size, S.size);
    if (!S.cfg || !S.camera) return;
    let b;
    try { b = M.basis(S.camera, S.up); } catch (e) { return; }
    const h = S.header;
    const rejected = !!(h && h.rejected && h.rejected.kind === "scene" && (h.scene_seq || 0) >= S.sentSeq && S.drag && S.drag.type === "object");
    S.objects.forEach((o, index) => {
      const c = S.cfg[o.id];
      if (!c) return;
      const sel = S.selected === index, hov = S.hover === index;
      const color = rejected && sel ? "#f07a6e" : sel ? "#6ea8fe" : hov ? "rgba(255,255,255,.95)" : "rgba(255,255,255,.6)";
      octx.shadowColor = "rgba(0,0,0,.9)"; octx.shadowBlur = 3;      // readable on bright and dark pixels alike
      octx.strokeStyle = color; octx.fillStyle = color;
      octx.lineWidth = sel ? 1.6 : 1;
      octx.setLineDash(rejected && sel ? [5, 4] : []);
      if (o.kind === "box") {
        const pts = M.boxCorners(c.pos, o.half, c.yaw || 0, S.up).map((p) => M.project(p, b));
        if (pts.every((p) => p)) {
          octx.beginPath();
          for (const [i, j] of M.BOX_EDGES) {
            const a = toPx(pts[i]), d = toPx(pts[j]);
            octx.moveTo(a[0], a[1]); octx.lineTo(d[0], d[1]);
          }
          octx.stroke();
        }
      } else if (o.kind === "sphere") {
        const p = M.project(c.pos, b);
        if (p) {
          const [x, y] = toPx(p);
          const r = (o.radius / (p.depth * b.s)) * (S.size / 2);
          octx.beginPath(); octx.arc(x, y, Math.max(2, r), 0, 2 * Math.PI); octx.stroke();
        }
      } else if (o.kind === "light") {
        const p = M.project(c.pos, b);
        if (p) {
          const [x, y] = toPx(p);
          octx.beginPath(); octx.arc(x, y, 5, 0, 2 * Math.PI); octx.stroke();
          octx.beginPath();
          for (let k = 0; k < 8; k++) {
            const a = (k * Math.PI) / 4;
            octx.moveTo(x + 8 * Math.cos(a), y + 8 * Math.sin(a)); octx.lineTo(x + 12 * Math.cos(a), y + 12 * Math.sin(a));
          }
          octx.stroke();
        }
      }
      if (sel || hov) {
        const px = handlePx(o, b);
        if (px) {
          octx.setLineDash([]);
          octx.font = "11px ui-monospace, Consolas, monospace";
          octx.fillText(o.label, px[0] + 14, px[1] - 10);
        }
      }
    });
    octx.setLineDash([]);
    octx.shadowBlur = 0;
  }

  // ------------------------------------------------------------------------------------------------ interaction
  function pointer(e) {
    const r = overlay.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * 2 - 1, y = 1 - ((e.clientY - r.top) / r.height) * 2;
    return { x, y, cx: e.clientX, cy: e.clientY, px: [(e.clientX - r.left), (e.clientY - r.top)] };
  }

  function patchAt(pt) {
    const ix = Math.floor(((pt.x + 1) / 2) * S.w), iy = Math.floor(((1 - pt.y) / 2) * S.h);
    return ix >= 0 && iy >= 0 && ix < S.w && iy < S.h ? S.patches[iy * S.w + ix] : -1;
  }

  function pick(pt) {
    if (!S.cfg || !S.camera) return null;
    const b = M.basis(S.camera, S.up);
    let best = null, bestD = 14;
    S.objects.forEach((o, index) => {            // handles first: lights have no pixels of their own
      if (o.kind !== "light") return;
      const px = handlePx(o, b);
      if (!px) return;
      const d = Math.hypot(px[0] - pt.px[0], px[1] - pt.px[1]);
      if (d < bestD) { bestD = d; best = index; }
    });
    if (best != null) return best;
    if (S.ids && S.idsW === S.w) {
      const ix = Math.floor(((pt.x + 1) / 2) * S.w), iy = Math.floor(((1 - pt.y) / 2) * S.h);
      if (ix >= 0 && iy >= 0 && ix < S.w && iy < S.h) {
        const id = S.ids[iy * S.w + ix];
        if (id !== 255 && id < S.objects.length) return id;
      }
    }
    return null;
  }

  function anchorDrag(d, pt, vertical) {
    const b = M.basis(S.camera, S.up);
    const ray = M.pixelRay(b, pt.x, pt.y);
    const pos = S.cfg[d.id].pos.slice();
    d.vertical = vertical;
    d.startPos = pos;
    d.pt = pt;
    // horizontal moves follow the pointer on the horizontal plane through the object when the view is steep enough;
    // in a flat view that intersection runs away, and the pointer shift is mapped to right / forward instead
    d.plane = !vertical && M.steep(ray, S.up);
    d.grab = vertical ? M.dragVertical(ray, pos, S.up, b) : d.plane ? M.dragHorizontal(ray, pos, S.up) : pos;
  }

  function moveObject(d, pt, e) {
    if (e.shiftKey !== d.vertical) anchorDrag(d, pt, e.shiftKey);
    if (d.grab == null) return;
    const b = M.basis(S.camera, S.up);
    const ray = M.pixelRay(b, pt.x, pt.y);
    const o = S.objects[d.index];
    let pos = d.startPos.slice();
    if (d.vertical) {
      const hgt = M.dragVertical(ray, d.startPos, S.up, b);
      if (hgt == null) return;
      pos[M.AXIS_INDEX[S.up]] += hgt - d.grab;
    } else if (d.plane) {
      const hit = M.dragHorizontal(ray, d.startPos, S.up);
      if (!hit) return;
      const delta = M.sub(hit, d.grab);
      delta[M.AXIS_INDEX[S.up]] = 0;
      pos = M.add(pos, delta);
    } else {
      pos = M.dragScreen(b, d.startPos, pt.x - d.pt.x, pt.y - d.pt.y, S.up);
    }
    S.cfg[d.id].pos = M.clampPosition(pos, o.bounds);
    S.dirtyScene = true;
  }

  function setCamera(origin, target) {
    S.camera = { origin, target, fov_deg: S.camera.fov_deg };
    S.dirtyCamera = true;
  }

  overlay.addEventListener("contextmenu", (e) => e.preventDefault());
  overlay.addEventListener("pointerdown", (e) => {
    if (!S.cfg || !S.camera) return;
    const pt = pointer(e);
    overlay.setPointerCapture(e.pointerId);
    const hit = e.button === 0 && !e.ctrlKey ? pick(pt) : null;
    if (hit != null) {
      S.selected = hit;
      S.drag = { type: "object", index: hit, id: S.objects[hit].id };
      anchorDrag(S.drag, pt, e.shiftKey);
    } else if (e.button === 1 || (e.button === 0 && e.ctrlKey)) {
      S.drag = { type: "pan", x: pt.cx, y: pt.cy, camera: clone(S.camera) };
    } else {
      S.drag = { type: "orbit", x: pt.cx, y: pt.cy, orbit: M.toOrbit(S.camera, S.up) };
    }
    e.preventDefault();
  });
  overlay.addEventListener("pointermove", (e) => {
    const pt = pointer(e);
    const d = S.drag;
    S.pointer = pt;
    if (S.patches) renderStatus();
    if (!d) {
      S.hover = pick(pt);
      overlay.style.cursor = S.hover != null ? "grab" : "default";
      return;
    }
    if (d.type === "object") {
      overlay.style.cursor = "grabbing";
      moveObject(d, pt, e);
    } else if (d.type === "orbit") {
      const orbit = { az: d.orbit.az - (pt.cx - d.x) * 0.006, dist: d.orbit.dist,
        el: Math.max(-1.45, Math.min(1.45, d.orbit.el + (pt.cy - d.y) * 0.006)) };
      setCamera(M.fromOrbit(S.camera.target, orbit, S.up), S.camera.target);
    } else if (d.type === "pan") {
      const b = M.basis(d.camera, S.up);
      const dist = M.norm(M.sub(d.camera.origin, d.camera.target));
      const k = (2 * dist) / S.size;
      const shift = M.add(M.mul(b.r, -(pt.cx - d.x) * k), M.mul(b.u, (pt.cy - d.y) * k));
      setCamera(M.add(d.camera.origin, shift), M.add(d.camera.target, shift));
    }
  });
  const endDrag = (e) => {
    if (S.drag) { S.drag = null; overlay.style.cursor = "default"; }
    try { overlay.releasePointerCapture(e.pointerId); } catch (err) { /* not captured */ }
  };
  overlay.addEventListener("pointerleave", () => { S.pointer = null; if (S.patches) renderStatus(); });
  overlay.addEventListener("pointerup", endDrag);
  overlay.addEventListener("pointercancel", endDrag);
  overlay.addEventListener("wheel", (e) => {
    if (!S.camera) return;
    e.preventDefault();
    const orbit = M.toOrbit(S.camera, S.up);
    orbit.dist = Math.max(0.3, Math.min(40, orbit.dist * Math.exp(e.deltaY * 0.0015)));
    setCamera(M.fromOrbit(S.camera.target, orbit, S.up), S.camera.target);
  }, { passive: false });

  window.addEventListener("keydown", (e) => {
    const a = document.activeElement;
    if (a && (a.tagName === "INPUT" || a.tagName === "SELECT")) return;
    if (e.key === "Escape") { S.selected = null; return; }
    if (e.key === "r" || e.key === "R") { post({ type: "action", name: "build" }); return; }
    if (e.key === "p" || e.key === "P") {
      const views = ["off", "edges", "colors"], now = $("s-patch").value;
      $("s-patch").value = views[(views.indexOf(now) + 1) % views.length];
      sendSettings({ patch_view: $("s-patch").value });
      return;
    }
    if (S.selected == null || !S.cfg) return;
    const o = S.objects[S.selected], c = S.cfg[o.id];
    const [h1, h2] = M.HORIZONTAL[S.up];
    const step = e.shiftKey ? 0.01 : 0.05;
    let move = null;
    if ((e.key === "q" || e.key === "Q") && o.yaw) c.yaw += ((e.shiftKey ? 1 : 5) * Math.PI) / 180;
    else if ((e.key === "e" || e.key === "E") && o.yaw) c.yaw -= ((e.shiftKey ? 1 : 5) * Math.PI) / 180;
    else if (e.key === "ArrowLeft") move = M.mul(h1, -step);
    else if (e.key === "ArrowRight") move = M.mul(h1, step);
    else if (e.key === "ArrowUp") move = M.mul(h2, step);
    else if (e.key === "ArrowDown") move = M.mul(h2, -step);
    else if (e.key === "PageUp") move = M.mul(M.UP[S.up], step);
    else if (e.key === "PageDown") move = M.mul(M.UP[S.up], -step);
    else return;
    if (move) c.pos = M.clampPosition(M.add(c.pos, move), o.bounds);
    S.dirtyScene = true;
    e.preventDefault();
  });

  function tick() {
    pump();
    drawOverlay();
    if (S.drag && S.drag.type === "object") refreshObjects();
    requestAnimationFrame(tick);
  }

  // a script error is shown in the side panel instead of only in the browser console
  window.addEventListener("error", (e) => {
    const err = $("error");
    err.style.display = "block";
    err.textContent = `viewport script error: ${e.message} (${(e.filename || "").split("/").pop()}:${e.lineno})`;
    S.scriptError = true;
  });
  window.addEventListener("resize", layout);
  bindSettings();
  layout();
  loadInfo().then(() => { frameLoop(); statusLoop(); requestAnimationFrame(tick); })
    .catch((e) => { $("hud").textContent = "cannot reach the playground server: " + e; });
})();
