// DiffNeuSim project page: lazy video loops, reveal on scroll, copy buttons, the film dialog, the 3D viewer's loader.
(() => {
  "use strict";
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const phone = matchMedia("(max-width: 734px)");
  const io = "IntersectionObserver" in window;

  // Reveal on scroll
  const rv = document.querySelectorAll(".rv, .vs");
  if (io && !reduce.matches) {
    const ro = new IntersectionObserver((es) => {
      for (const e of es) if (e.isIntersecting) { e.target.classList.add("in"); ro.unobserve(e.target); }
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.08 });
    rv.forEach((el) => ro.observe(el));
  } else {
    rv.forEach((el) => el.classList.add("in"));
  }

  // Video loops: load when near the viewport, play while visible, pause otherwise.
  // With reduced motion they never autoplay; native controls let the viewer start one.
  const loops = [...document.querySelectorAll("video.loop")];
  const userPaused = new WeakSet();

  function pick(v) {
    const sm = phone.matches && v.dataset.srcSm;
    return sm ? v.dataset.srcSm : v.dataset.src;
  }
  function load(v) {
    if (v.dataset.loaded) return;
    v.dataset.loaded = "1";
    if (phone.matches && v.dataset.posterSm) v.poster = v.dataset.posterSm;
    v.src = pick(v);
    v.preload = "auto";
  }
  function play(v) {
    if (reduce.matches || userPaused.has(v)) return;
    const p = v.play();
    if (p && p.catch) p.catch(() => syncBtn(v));
  }
  function syncBtn(v) {
    const b = document.querySelector(`.vbtn[data-for="${v.id}"]`);
    if (!b) return;
    b.classList.toggle("paused", v.paused);
    b.setAttribute("aria-label", v.paused ? "Play the video" : "Pause the video");
  }

  for (const v of loops) {
    v.muted = true;
    v.addEventListener("play", () => syncBtn(v));
    v.addEventListener("pause", () => syncBtn(v));
    if (reduce.matches) v.controls = true;
  }

  const hero = document.getElementById("heroV");
  if (hero && phone.matches && hero.dataset.posterSm) hero.poster = hero.dataset.posterSm;

  if (io) {
    const near = new IntersectionObserver((es) => {
      for (const e of es) if (e.isIntersecting) { load(e.target); near.unobserve(e.target); }
    }, { rootMargin: "400px 0px" });
    const vis = new IntersectionObserver((es) => {
      for (const e of es) {
        const v = e.target;
        if (e.isIntersecting) { load(v); play(v); } else if (!v.paused) v.pause();
      }
    }, { threshold: 0.2 });
    loops.forEach((v) => { near.observe(v); vis.observe(v); });
  } else {
    loops.forEach((v) => { load(v); play(v); });
  }

  for (const b of document.querySelectorAll(".vbtn")) {
    const v = document.getElementById(b.dataset.for);
    if (!v) continue;
    if (reduce.matches) b.classList.add("paused"), b.setAttribute("aria-label", "Play the video");
    b.addEventListener("click", () => {
      load(v);
      if (v.paused) { userPaused.delete(v); const p = v.play(); if (p && p.catch) p.catch(() => {}); }
      else { userPaused.add(v); v.pause(); }
    });
  }

  reduce.addEventListener("change", () => {
    for (const v of loops) { v.controls = reduce.matches; if (reduce.matches) v.pause(); }
  });

  // Copy buttons
  async function copy(text, done) {
    try { await navigator.clipboard.writeText(text); done("Copied"); }
    catch (_) { done("Press Ctrl+C to copy"); }
  }
  for (const b of document.querySelectorAll("[data-copy]")) {
    const out = b.querySelector(".copied");
    b.addEventListener("click", () => copy(b.dataset.copy, (m) => {
      if (!out) return;
      out.textContent = m; setTimeout(() => { out.textContent = ""; }, 1600);
    }));
  }
  for (const b of document.querySelectorAll("[data-copy-from]")) {
    const src = document.getElementById(b.dataset.copyFrom);
    b.addEventListener("click", () => copy(src.innerText.replace(/\s+$/, "") + "\n", (m) => {
      const was = b.textContent; b.textContent = m; setTimeout(() => { b.textContent = was; }, 1600);
    }));
  }

  // Film dialog
  const dlg = document.getElementById("film");
  const film = document.getElementById("filmV");
  if (dlg && film) {
    for (const b of document.querySelectorAll("[data-film]")) {
      b.addEventListener("click", () => {
        if (!film.src) film.src = film.dataset.src;
        if (typeof dlg.showModal === "function") dlg.showModal(); else dlg.setAttribute("open", "");
        const p = film.play(); if (p && p.catch) p.catch(() => {});
      });
    }
    dlg.addEventListener("close", () => film.pause());
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
  }

  // 3D viewer: its code and data load only when it is opened
  const vdlg = document.getElementById("viewer");
  if (vdlg) {
    let mod = null;
    for (const b of document.querySelectorAll("[data-viewer]")) {
      b.addEventListener("click", async () => {
        if (!mod) mod = import(new URL("viewer/viewer.js", document.baseURI).href);
        (await mod).open(vdlg);
      });
    }
  }

  // Phone menu: close after choosing a section
  const menu = document.querySelector(".nav-menu");
  if (menu) {
    menu.addEventListener("click", (e) => { if (e.target.closest("a")) menu.removeAttribute("open"); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") menu.removeAttribute("open"); });
    document.addEventListener("click", (e) => { if (!menu.contains(e.target)) menu.removeAttribute("open"); });
  }

  // Current section in the desktop navigation
  const links = [...document.querySelectorAll(".nav-links a")];
  if (io && links.length) {
    const byId = new Map(links.map((a) => [a.hash.slice(1), a]));
    const so = new IntersectionObserver((es) => {
      for (const e of es) {
        if (!e.isIntersecting) continue;
        links.forEach((a) => a.removeAttribute("aria-current"));
        const a = byId.get(e.target.id); if (a) a.setAttribute("aria-current", "true");
      }
    }, { rootMargin: "-45% 0px -50% 0px" });
    byId.forEach((_, id) => { const s = document.getElementById(id); if (s) so.observe(s); });
  }
})();
