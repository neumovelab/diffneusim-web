// The project page's 3D viewer: recorded policy rollouts drawn in WebGL2 with the paper renderer's look.
// Loaded only when someone opens it (assets/js/site.js); open() builds the dialog's contents on first use.
import { prepareModel, fk, muscleFrame, MuscleBuffer, parseLayer, sampleLayer } from "./kin.js";
import { Renderer, lightVP, lightVPFollow, lookAt, perspective, trs } from "./gl.js";

const DATA = new URL("./data/", import.meta.url);
const FOV = 30, NEAR = 0.05, FAR = 120;
const SPEEDS = [1, 0.5, 0.25];
const CREASE_H = 1080;
const ZMIN = 1.2, ZMAX = 15;      // camera distance bounds (m)

// ------------------------------------------------------------------------------------------------ data
const cache = new Map();
async function fetchBuf(path, onBytes) {
  if (cache.has(path)) return cache.get(path);
  const p = (async () => {
    const r = await fetch(new URL(path, DATA));
    if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
    const reader = r.body.getReader(), parts = [];
    let n = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); n += value.length; if (onBytes) onBytes(value.length);
    }
    const out = new Uint8Array(n);
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out.buffer;
  })();
  cache.set(path, p);
  return p;
}
async function fetchJSON(path, onBytes) { return JSON.parse(new TextDecoder().decode(await fetchBuf(path, onBytes))); }

// ------------------------------------------------------------------------------------------------ a clip on stage
class Stage {
  constructor(info, models, bufs, reachOf) {
    this.info = info;
    this.F = info.frames; this.dt = info.dt;
    this.layers = info.layers.map((l, k) => {
      const m = models[l.body], L = parseLayer(bufs[k]);
      if (L.nq !== m.nq || L.M !== m.mus.M || L.F < this.F) throw new Error(`clip ${info.id}: layer ${k} does not fit its body`);
      return {
        key: `${info.id}:${k}`, m, L, offset: l.offset || null, tint: l.tint || null,
        q: new Float64Array(m.nq), A: new Float64Array(m.mus.M), ratio: new Float64Array(m.mus.M),
        P: new Float64Array(m.nb * 3), R: new Float64Array(m.nb * 4), mb: new MuscleBuffer(),
        geoms: m.geoms.map((g) => ({ ...g, reach: reachOf(g), model: new Float32Array(16) })),
      };
    });
    this._casters();
    this._track();
  }
  // world box of the shadow casters per frame and over the clip (diffneusim.viz.render, Scene._caster_aabb)
  _box(lo, hi) {
    for (const ly of this.layers) for (const g of ly.geoms) for (let i = 0; i < 3; i++) {
      lo[i] = Math.min(lo[i], ly.P[g.b * 3 + i] - g.reach); hi[i] = Math.max(hi[i], ly.P[g.b * 3 + i] + g.reach);
    }
    lo[2] = Math.min(lo[2], 0); hi[2] = Math.max(hi[2], 0);
  }
  _casters() {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], size = [0, 0, 0];
    for (let f = 0; f < this.F; f++) {
      for (const ly of this.layers) { sampleLayer(ly.L, ly.m, f, ly.q, ly.A, ly.ratio, ly.offset); fk(ly.m, ly.q, ly.P, ly.R); }
      const a = [Infinity, Infinity, Infinity], b = [-Infinity, -Infinity, -Infinity];
      this._box(a, b);
      for (let i = 0; i < 3; i++) { lo[i] = Math.min(lo[i], a[i]); hi[i] = Math.max(hi[i], b[i]); size[i] = Math.max(size[i], b[i] - a[i]); }
    }
    const margin = (l, h) => 0.05 * Math.hypot(h[0] - l[0], h[1] - l[1], h[2] - l[2]) + 0.05;
    this.follow = Math.hypot(hi[0] - lo[0], hi[1] - lo[1]) > 6;
    if (!this.follow) {
      const mg = margin(lo, hi);
      this.fixedVP = lightVP(lo.map((v) => v - mg), hi.map((v) => v + mg));
    } else {
      const mg = margin([0, 0, 0], size);
      this.lightSize = size.map((s) => s + 2 * mg);
    }
  }
  // the camera's follow target: the root, low-passed over 0.25 s, as the paper video's follow cameras
  _track() {
    const ly = this.layers[0], F = this.F, nq = ly.L.nq, k = 25;
    const ker = [];
    for (let i = -3 * k; i <= 3 * k; i++) ker.push(Math.exp(-0.5 * (i / k) ** 2));
    const ks = ker.reduce((a, b) => a + b, 0);
    this.root = new Float64Array(F * 3);
    for (let f = 0; f < F; f++) for (let c = 0; c < 3; c++) {
      let s = 0;
      for (let i = -3 * k; i <= 3 * k; i++) {
        const g = Math.min(Math.max(f + i, 0), F - 1);
        s += ker[i + 3 * k] * (ly.L.q[g * nq + c] + (ly.offset && c < 2 ? ly.offset[c] : 0));
      }
      this.root[f * 3 + c] = s / ks;
    }
  }
  target(f) {
    const c = this.info.cam;
    if (!c.follow) return c.target;
    const i = Math.min(Math.max(Math.round(f), 0), this.F - 1);
    return [this.root[i * 3], this.root[i * 3 + 1], c.z ?? 0.9];
  }
  // pose, bones and muscles at fractional frame f
  pose(f, renderer) {
    for (const ly of this.layers) {
      sampleLayer(ly.L, ly.m, f, ly.q, ly.A, ly.ratio, ly.offset);
      fk(ly.m, ly.q, ly.P, ly.R);
      for (const g of ly.geoms) {
        const bp = [ly.P[g.b * 3], ly.P[g.b * 3 + 1], ly.P[g.b * 3 + 2]];
        const bq = [ly.R[g.b * 4], ly.R[g.b * 4 + 1], ly.R[g.b * 4 + 2], ly.R[g.b * 4 + 3]];
        const [w, x, y, z] = bq, [lw, lx, ly2, lz] = g.quat;
        const wq = [w * lw - x * lx - y * ly2 - z * lz, w * lx + x * lw + y * lz - z * ly2, w * ly2 - x * lz + y * lw + z * lx, w * lz + x * ly2 - y * lx + z * lw];
        const lp = g.pos;
        // body rotation of the geom's local position (quat_rotate: v + 2w (u x v) + 2 u x (u x v))
        const cx = y * lp[2] - z * lp[1], cy = z * lp[0] - x * lp[2], cz = x * lp[1] - y * lp[0];
        const wp = [bp[0] + lp[0] + 2 * w * cx + 2 * (y * cz - z * cy), bp[1] + lp[1] + 2 * w * cy + 2 * (z * cx - x * cz), bp[2] + lp[2] + 2 * w * cz + 2 * (x * cy - y * cx)];
        trs(wp, wq, g.scale, g.model);
      }
      muscleFrame(ly.m, ly.q, ly.P, ly.R, ly.A, ly.ratio, ly.mb);
      renderer.upload(renderer.layer(ly.key), ly.mb);
    }
    if (this.follow) {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      this._box(lo, hi);
      return lightVPFollow(lo, hi, this.lightSize);
    }
    return this.fixedVP;
  }
}

// ------------------------------------------------------------------------------------------------ the viewer
class Viewer {
  constructor(canvas) {
    this.r = new Renderer(canvas);
    this.models = {}; this.stages = new Map();
  }
  async init(onBytes) {
    this.index = await fetchJSON("clips.json", onBytes);
    const mb = await fetchBuf(this.index.meshes.file, onBytes);
    this.r.setMeshes(this.index.meshes, mb);
    // dequantised vertices per mesh, for each geom's reach (Scene: max |v * scale|)
    this.meshVerts = {};
    const u16 = new Uint16Array(mb, 0, this.index.meshes.index_offset / 2);
    for (const m of this.index.meshes.meshes) {
      const v = new Float32Array(m.nv * 3);
      for (let i = 0; i < m.nv * 3; i++) v[i] = m.lo[i % 3] + u16[m.v * 3 + i] / 65535 * m.ext[i % 3];
      this.meshVerts[m.name] = v;
    }
    this.reachCache = new Map();
  }
  reachOf(g) {
    const key = `${g.mesh}|${g.scale.join(",")}`;
    if (!this.reachCache.has(key)) {
      const v = this.meshVerts[g.mesh];
      let r = 0;
      for (let i = 0; i < v.length; i += 3) r = Math.max(r, Math.hypot(v[i] * g.scale[0], v[i + 1] * g.scale[1], v[i + 2] * g.scale[2]));
      this.reachCache.set(key, r);
    }
    return this.reachCache.get(key);
  }
  async stage(id, onBytes) {
    if (this.stages.has(id)) return this.stages.get(id);
    const info = this.index.clips.find((c) => c.id === id);
    if (!info) throw new Error(`no clip ${id}`);
    const bodies = [...new Set(info.layers.map((l) => l.body))];
    await Promise.all(bodies.map(async (b) => {
      if (!this.models[b]) { const js = await fetchJSON(this.index.bodies[b], onBytes); this.models[b] = Object.assign(prepareModel(js), { geoms: js.geoms }); }
    }));
    const bufs = await Promise.all(info.layers.map((l) => fetchBuf(l.file, onBytes)));
    const st = new Stage(info, this.models, bufs, (g) => this.reachOf(g));
    this.stages.set(id, st);
    return st;
  }
  // cam: { yaw, pitch (radians), dist, target, shift }; shift moves the target up the image by that much NDC
  draw(st, f, cam, w, h) {
    const lvp = st.pose(f, this.r);
    const tgt = cam.target;
    const e = [Math.cos(cam.pitch) * Math.cos(cam.yaw), Math.cos(cam.pitch) * Math.sin(cam.yaw), Math.sin(cam.pitch)];
    const eye = [tgt[0] + cam.dist * e[0], tgt[1] + cam.dist * e[1], tgt[2] + cam.dist * e[2]];
    const proj = perspective(FOV, w / h, NEAR, FAR);
    proj[6] = -(cam.shift || 0);
    this.r.render({
      bodies: st.layers.map((ly) => ({ geoms: ly.geoms, layer: this.r.layer(ly.key), tint: ly.tint })),
      lightVP: lvp, eye, view: lookAt(eye, tgt, [0, 0, 1]), proj,
      fadeC: [tgt[0], tgt[1]], lim: cam.dist + 0.7,
    });
  }
}

// ------------------------------------------------------------------------------------------------ dialog UI
const deg = Math.PI / 180;
const TAN = Math.tan(FOV / 2 * deg);
const el = (tag, attrs = {}, kids = []) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") e.textContent = v; else if (k === "html") e.innerHTML = v; else e.setAttribute(k, v);
  }
  for (const c of kids) e.append(c);
  return e;
};
const ICON = {
  play: '<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M5 2.8v12.4L15 9z"/></svg>',
  pause: '<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M4.5 3h3v12h-3zM10.5 3h3v12h-3z"/></svg>',
  reset: '<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M9 3.2a5.8 5.8 0 1 1-5.5 4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><path d="M2.2 3.4l1.4 4.1 4-1.6" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  close: '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M2 2l10 10M12 2L2 12" stroke="currentColor" stroke-width="1.6" fill="none"/></svg>',
};

let ui = null;

function cssLoaded() {
  const href = new URL("./viewer.css", import.meta.url).href;
  if (document.querySelector(`link[href="${href}"]`)) return Promise.resolve();
  return new Promise((res, rej) => {
    const l = el("link", { rel: "stylesheet", href });
    l.onload = res; l.onerror = () => rej(new Error("viewer.css did not load"));
    document.head.append(l);
  });
}

function build(dlg) {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const canvas = el("canvas", { class: "vw-canvas", role: "img", "aria-label": "3D view of a recorded rollout" });
  const status = el("p", { class: "vw-status", role: "status", text: "Loading the viewer" });
  const hint = el("p", { class: "vw-hint", text: "Drag to orbit. Scroll or pinch to zoom." });
  const stage = el("div", { class: "vw-stage" }, [canvas, status]);
  const clips = el("div", { class: "vw-clips", role: "group", "aria-label": "Clips" });
  const close = el("button", { class: "vw-x", type: "button", "aria-label": "Close the viewer", html: ICON.close });
  const note = el("p", { class: "vw-note" });
  const top = el("div", { class: "vw-top" }, [el("div", { class: "vw-row" }, [clips, close]), note]);
  const play = el("button", { class: "vw-btn vw-play", type: "button", "aria-label": "Play", html: ICON.play });
  const scrub = el("input", { class: "vw-scrub", type: "range", min: "0", max: "1", step: "any", value: "0", "aria-label": "Time" });
  const time = el("span", { class: "vw-time", text: "0.00 s" });
  const speed = el("button", { class: "vw-btn vw-speed", type: "button", "aria-label": "Playback speed: 1×", text: "1×" });
  const reset = el("button", { class: "vw-btn", type: "button", "aria-label": "Reset the view", html: ICON.reset });
  const bar = el("div", { class: "vw-bar" }, [play, scrub, time, speed, reset]);
  const legend = el("p", { class: "vw-legend" }, [
    el("span", { class: "vw-ramp", "aria-hidden": "true" }), el("span", { text: "Muscle activation, 0 to 1" }),
    el("span", { class: "vw-sw", "aria-hidden": "true" }), el("span", { text: "Tendon" }),
  ]);
  const credit = el("p", { class: "vw-credit", html: `Bodies and meshes from DiffNeuSim, for non-commercial use only. Bone meshes from OpenSim (<a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>), 2nd-Hand and MoBL-ARMS. <a href="${new URL("./data/NOTICE.txt", import.meta.url).href}">Notices and citations</a>` });
  const bottom = el("div", { class: "vw-bottom" }, [hint, bar, el("div", { class: "vw-meta" }, [legend, credit])]);
  const root = el("div", { class: "vw" }, [stage, top, bottom]);
  dlg.replaceChildren(root);

  const s = { dlg, canvas, status, hint, clips, play, scrub, time, speed, reset, note, viewer: null, st: null, id: null,
    t: 0, playing: !reduce, speedIx: 0, cam: null, raf: 0, last: 0, dirty: true, reduce, w: 0, h: 0 };

  const setStatus = (msg) => { status.textContent = msg; status.hidden = !msg; };
  const fmt = (x) => `${x.toFixed(2)} s`;
  const setPlaying = (p) => {
    s.playing = p;
    play.innerHTML = p ? ICON.pause : ICON.play;
    play.setAttribute("aria-label", p ? "Pause" : "Play");
    s.last = 0; kick();
  };
  const camFor = (st) => {
    const c = st.info.cam;
    return { yaw: c.yaw * deg, pitch: c.pitch * deg, zoom: 1, fitd: 1, dist: 0, shift: 0, target: st.target(0) };
  };
  // the stage's free band between the top and bottom controls: the distance that fits the clip's box [width, height] (m)
  // into it, and the lens shift that centres the target in it
  const frameCam = () => {
    const r = canvas.getBoundingClientRect();
    const y0 = Math.max(top.getBoundingClientRect().bottom - r.top, 0);
    const y1 = Math.max(Math.min(bottom.getBoundingClientRect().top - r.top, r.height), y0 + 0.35 * r.height);
    const [fw, fh] = s.st.info.cam.fit;
    const d = Math.max(fh * r.height / (2 * TAN * (y1 - y0)), fw * r.height / (2 * TAN * r.width));
    s.cam.fitd = d;
    s.cam.dist = d * s.cam.zoom;
    s.cam.shift = 1 - (y0 + y1) / r.height;
  };
  const frame = () => s.t / s.st.dt;
  const kick = () => { if (!s.raf && s.dlg.open) s.raf = requestAnimationFrame(tick); };

  function tick(ts) {
    s.raf = 0;
    if (!s.st || !s.dlg.open) return;
    if (s.playing) {
      if (s.last) {
        const dur = (s.st.F - 1) * s.st.dt;
        s.t += Math.min((ts - s.last) / 1000, 0.1) * SPEEDS[s.speedIx];
        if (s.t > dur) s.t = s.t % dur;
      }
      s.last = ts; s.dirty = true;
    }
    if (s.dirty) {
      s.dirty = false;
      const f = frame();
      s.cam.target = s.st.target(f);
      frameCam();
      s.viewer.draw(s.st, f, s.cam, s.w, s.h);
      scrub.value = String(f);
      time.textContent = fmt(s.t);
      scrub.setAttribute("aria-valuetext", fmt(s.t));
    }
    if (s.playing) kick();
  }

  async function select(id) {
    if (s.id === id && s.st) return;
    s.id = id;
    for (const b of clips.children) b.setAttribute("aria-pressed", String(b.dataset.id === id));
    let loaded = 0;
    setStatus("Loading the clip");
    const st = await s.viewer.stage(id, (n) => { loaded += n; setStatus(`Loading the clip, ${(loaded / 1e6).toFixed(1)} MB`); });
    if (s.id !== id) return;
    s.st = st; s.t = 0;
    s.speedIx = SPEEDS.indexOf(st.info.speed ?? 1);
    speed.textContent = `${SPEEDS[s.speedIx]}×`; speed.setAttribute("aria-label", `Playback speed: ${SPEEDS[s.speedIx]}×`);
    s.cam = camFor(st);
    scrub.max = String(st.F - 1);
    // every clip is a recording of a DiffNeuSim rollout; the viewer replays it and simulates nothing
    note.replaceChildren(el("span", { class: "vw-tag", text: "Recorded rollout" }), ` ${st.info.note}`);
    canvas.setAttribute("aria-label", `3D view: ${st.info.label}. ${st.info.note} Muscles coloured by activation.`);
    setStatus("");
    s.dirty = true; s.last = 0; kick();
  }

  function resize() {
    const r = canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (w === s.w && h === s.h) return;
    s.w = w; s.h = h; canvas.width = w; canvas.height = h;
    if (s.viewer) { s.viewer.r.resize(w, h, CREASE_H); s.dirty = true; kick(); }
  }
  new ResizeObserver(resize).observe(stage);

  // orbit, zoom, pinch
  const ptrs = new Map();
  let pinch0 = 0, zoom0 = 1;
  const setZoom = (z) => { s.cam.zoom = Math.min(Math.max(z, ZMIN / s.cam.fitd), ZMAX / s.cam.fitd); };
  const hideHint = () => hint.classList.add("gone");
  canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]); hideHint();
    if (ptrs.size === 2) { const [a, b] = [...ptrs.values()]; pinch0 = Math.hypot(a[0] - b[0], a[1] - b[1]); zoom0 = s.cam.zoom; } });
  canvas.addEventListener("pointermove", (e) => {
    if (!ptrs.has(e.pointerId) || !s.cam) return;
    const [x0, y0] = ptrs.get(e.pointerId);
    ptrs.set(e.pointerId, [e.clientX, e.clientY]);
    if (ptrs.size === 1) {
      s.cam.yaw -= (e.clientX - x0) * 0.35 * deg;
      s.cam.pitch = Math.min(Math.max(s.cam.pitch + (e.clientY - y0) * 0.35 * deg, -2 * deg), 80 * deg);
    } else if (ptrs.size === 2 && pinch0 > 0) {
      const [a, b] = [...ptrs.values()];
      setZoom(zoom0 * pinch0 / Math.max(Math.hypot(a[0] - b[0], a[1] - b[1]), 1));
    }
    s.dirty = true; kick();
  });
  const up = (e) => { ptrs.delete(e.pointerId); if (ptrs.size < 2) pinch0 = 0; };
  canvas.addEventListener("pointerup", up); canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("wheel", (e) => {
    if (!s.cam) return;
    e.preventDefault(); hideHint();
    setZoom(s.cam.zoom * Math.exp(e.deltaY * 0.0015));
    s.dirty = true; kick();
  }, { passive: false });

  play.addEventListener("click", () => setPlaying(!s.playing));
  scrub.addEventListener("input", () => { if (!s.st) return; s.t = Number(scrub.value) * s.st.dt; s.dirty = true; kick(); });
  speed.addEventListener("click", () => {
    s.speedIx = (s.speedIx + 1) % SPEEDS.length;
    speed.textContent = `${SPEEDS[s.speedIx]}×`; speed.setAttribute("aria-label", `Playback speed: ${SPEEDS[s.speedIx]}×`);
  });
  reset.addEventListener("click", () => { if (!s.st) return; s.cam = camFor(s.st); s.dirty = true; kick(); });
  close.addEventListener("click", () => dlg.close());
  dlg.addEventListener("close", () => { if (s.raf) cancelAnimationFrame(s.raf); s.raf = 0; });
  dlg.addEventListener("keydown", (e) => {
    if (!s.st || e.target === scrub && (e.key === "ArrowLeft" || e.key === "ArrowRight")) return;
    if (e.key === " " && e.target.tagName !== "BUTTON") { e.preventDefault(); setPlaying(!s.playing); }
    else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault(); setPlaying(false);
      const dur = (s.st.F - 1) * s.st.dt;
      s.t = Math.min(Math.max(s.t + (e.key === "ArrowRight" ? 1 : -1) * s.st.dt, 0), dur);
      s.dirty = true; kick();
    }
  });

  s.start = async () => {
    try {
      s.viewer = new Viewer(canvas);
      resize();
      s.viewer.r.resize(s.w, s.h, CREASE_H);
      let loaded = 0;
      await s.viewer.init((n) => { loaded += n; setStatus(`Loading the body, ${(loaded / 1e6).toFixed(1)} MB`); });
      for (const c of s.viewer.index.clips) {
        const b = el("button", { class: "vw-chip", type: "button", "aria-pressed": "false", text: c.label });
        b.dataset.id = c.id;
        b.addEventListener("click", () => select(c.id).catch(fail));
        clips.append(b);
      }
      setPlaying(s.playing);
      await select(s.viewer.index.clips[0].id);
    } catch (err) { fail(err); }
  };
  const fail = (err) => { setStatus(`The viewer could not start: ${err.message}`); console.error(err); };
  s.resume = () => { s.dirty = true; s.last = 0; resize(); kick(); };
  return s;
}

export async function open(dlg) {
  await cssLoaded();
  if (!ui) {
    ui = build(dlg);
    dlg.showModal();
    await ui.start();
  } else {
    dlg.showModal();
    ui.resume();
  }
}

// One frame at a fixed camera and size, for checking against the paper video's renderer: returns a PNG data URL.
export async function still({ clip, frame, yaw, pitch, dist, target, width, height, creaseH }) {
  const canvas = document.createElement("canvas");
  canvas.width = width; canvas.height = height;
  const v = new Viewer(canvas);
  await v.init();
  const st = await v.stage(clip);
  v.r.resize(width, height, creaseH);
  v.draw(st, frame, { yaw: yaw * deg, pitch: pitch * deg, dist, target }, width, height);
  return canvas.toDataURL("image/png");
}
