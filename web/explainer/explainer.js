// The explanation above the simulator: drawings, definitions of the symbols, navigation.
// Nothing here moves by itself. MATH holds math rendered at build time (web/explainer/build.mjs):
// it is the only text that goes through innerHTML.
const Explainer = (() => {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);

  function html(tag, attrs = {}, ...children) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) k in n ? (n[k] = v) : n.setAttribute(k, v);
    n.append(...children);
    return n;
  }

  // ---------- drawings ----------
  // A drawing is an SVG with math labels placed over it, in the units of its viewBox.
  function canvas(id, width, height, label) {
    const box = html("div", { className: "canvas" });
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("role", "group");
    svg.setAttribute("aria-label", label);
    box.append(svg);
    $(id).prepend(box);
    const add = (tag, attrs, parent = svg) => {
      const n = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
      parent.append(n);
      return n;
    };
    const api = {
      box, svg, add,
      line: (a, b, color, w = 2, extra = {}, parent) => add("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: color, "stroke-width": w, "stroke-linecap": "round", ...extra }, parent),
      arrow(a, b, color, w = 3, extra = {}, parent) {
        const dx = b[0] - a[0], dy = b[1] - a[1], n = Math.hypot(dx, dy) || 1;
        const s = 3.2 * w, ux = dx / n, uy = dy / n, base = [b[0] - ux * s, b[1] - uy * s];
        const g = add("g", {}, parent);
        api.line(a, base, color, w, { "stroke-linecap": "butt", ...extra }, g);
        add("path", { d: `M${b[0]} ${b[1]}L${base[0] - uy * s * 0.5} ${base[1] + ux * s * 0.5}L${base[0] + uy * s * 0.5} ${base[1] - ux * s * 0.5}Z`, fill: color }, g);
        return g;
      },
      text(x, y, words, className = "", anchor = "middle") {
        const n = add("text", { x, y, class: className, "text-anchor": anchor });
        n.textContent = words;
        return n;
      },
      math(x, y, tex) {
        const span = html("span", { className: "mathlabel" });
        span.innerHTML = MATH.labels[tex];
        span.style.left = `${(100 * x) / width}%`;
        span.style.top = `${(100 * y) / height}%`;
        box.append(span);
        return span;
      },
    };
    return api;
  }

  // Orthographic view of the real geometry: body axes to the page.
  function camera(cx, cy, scale, azimuth = 0.52, elevation = 0.5) {
    const ca = Math.cos(azimuth), sa = Math.sin(azimuth), ce = Math.cos(elevation), se = Math.sin(elevation);
    return ([x, y, z]) => {
      const right = -sa * x + ca * y, away = -ca * x - sa * y;
      return [cx + scale * right, cy - scale * (se * away + ce * z)];
    };
  }
  const plus = (a, b, s = 1) => a.map((v, i) => v + s * b[i]);
  const turn = (R, v) => R.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
  const LEVEL = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

  // Position and thrust axis of each rotor in the body frame, from the allocation of the simulator.
  function rotors(params) {
    const G = Hexa.allocation(params);
    return Array.from({ length: 6 }, (_, i) => ({
      position: [params.arm * Math.cos((i * Math.PI) / 3), params.arm * Math.sin((i * Math.PI) / 3), 0],
      axis: [G[0][i], G[1][i], G[2][i]],
    }));
  }
  function disc(position, axis, radius) {
    const n = axis, helper = Math.abs(n[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const unit = (a) => a.map((v) => v / Math.hypot(...a));
    const e = unit(cross(n, helper)), f = cross(n, e);
    return Array.from({ length: 40 }, (_, k) => {
      const t = (k * Math.PI) / 20;
      return plus(plus(position, e, radius * Math.cos(t)), f, radius * Math.sin(t));
    });
  }
  const path = (points) => "M" + points.map((p) => p.map((v) => v.toFixed(1)).join(" ")).join("L") + "Z";

  function drawDrone(c, view, params, R = LEVEL, parent) {
    const group = c.add("g", {}, parent);
    const parts = rotors(params);
    const at = (v) => view(turn(R, v));
    for (const r of parts) c.line(at([0, 0, 0]), at(r.position), "var(--ink-2)", 5, {}, group);
    c.add("path", { d: path(disc([0, 0, 0.02], [0, 0, 1], 0.1).map(at)), fill: "var(--ink)" }, group);
    const discs = parts.map((r) => c.add("path", { d: path(disc(plus(r.position, r.axis, 0.03), r.axis, 0.135).map(at)), fill: "var(--real)", "fill-opacity": 0.22, stroke: "var(--real)", "stroke-width": 1.5 }, group));
    return { group, parts, discs, at };
  }

  function problemFigure(params) {
    const c = canvas("fig-problem", 560, 430, "Two cases. Above: somebody pushes the drone, and the classical observer reports the push plus a phantom push caused by the error of the model. Below: nobody pushes, and it still reports the phantom push.");
    const row = (y, title, pushed) => {
      c.text(24, y - 74, title, "strong", "start");
      drawDrone(c, camera(150, y + 8, 150), params);
      const scale = 92;
      if (pushed) {
        c.arrow([18, y + 6], [66, y + 6], "var(--real)", 6);
        c.text(42, y + 34, "push", "soft");
      }
      c.text(270, y - 22, "The wrench observer reports", "soft", "start");
      const from = 270;
      if (pushed) c.arrow([from, y + 6], [from + scale, y + 6], "var(--real)", 7);
      const start = pushed ? from + scale + 4 : from;
      c.arrow([start, y + 6], [start + 72, y + 6], "var(--residual)", 7, { "stroke-dasharray": "7 5" });
      if (pushed) c.text(from + scale / 2, y + 34, "push");
      c.text(start + 36, y + 34, "phantom");
      return start + 72;
    };
    row(104, "Somebody pushes", true);
    c.line([24, 206], [536, 206], "var(--line)", 1);
    row(300, "Nobody pushes", false);
    c.text(270, 374, "There is no force here,", "strong", "start");
    c.text(270, 400, "only a wrong model.", "", "start");
  }

  // ---------- six rotors: the switch, and the numbers in the notes ----------
  function allocationFigure(params, dragCoefficient) {
    const drawing = Drawing.allocation($("fig-allocation"), MATH, STILLS, { tilted: true });
    const show = (tilted) => {
      drawing.set({ tilted });
      const G = Hexa.allocation({ ...params, tilt: tilted ? params.tilt : 0, c_t: dragCoefficient, c_f: 1 });
      const table = html("table"), head = html("tr", {}, html("th", {}, "Rotor"));
      for (let i = 1; i <= 6; i++) head.append(html("th", {}, String(i)));
      table.append(head);
      ["force x", "force y", "force z", "torque x (m)", "torque y (m)", "torque z (m)"].forEach((name, k) => {
        const row = html("tr", {}, html("th", { scope: "row" }, name));
        for (const v of G[k]) row.append(html("td", {}, (Math.abs(v) < 5e-4 ? 0 : v).toFixed(2).replace("-", "−")));
        table.append(row);
      });
      $("allocation-table").replaceChildren(table);
    };
    const choice = html("div", { className: "seg choice" });
    choice.setAttribute("role", "radiogroup");
    choice.setAttribute("aria-label", "Rotor geometry");
    for (const [name, tilted] of [["Tilted", true], ["Parallel", false]]) {
      const input = html("input", { type: "radio", name: "tilt", checked: tilted, onchange: () => show(tilted) });
      choice.append(html("label", {}, input, html("span", {}, name)));
    }
    $("fig-allocation").before(choice);
    show(true);
  }

  // ---------- terms: an equation and the vectors of its drawing ----------
  // Pointing at a term, or selecting it, dims every other vector. Terms are marked data-term both
  // in the equations (content.json) and in the drawings (drawing.js).
  const TERMS = {
    gravity: ["Gravity", "newton"], actuation: ["Force of the rotors", "allocation"], thrust: ["Thrust of the six rotors", "allocation"],
    push: ["Push from outside", "newton"], torque: ["Torque of the rotors", "allocation"], twist: ["Torque from outside", "newton"],
    gyro: ["Gyroscopic effect", "newton"],
  };
  const SAME = { thrust: ["thrust", "actuation"], actuation: ["actuation"], gyro: ["gyro", "omega"] };
  function terms(section) {
    const origin = section.querySelector(".origin"), rest = origin?.textContent;
    let chosen = null;
    const light = (term) => {
      const lit = term ? SAME[term] || [term] : [];
      section.classList.toggle("picking", !!term);
      for (const n of section.querySelectorAll("[data-term]")) n.classList.toggle("lit", lit.includes(n.dataset.term));
      if (!origin) return;
      if (!term) return origin.replaceChildren(rest);
      const [name, from] = TERMS[term];
      origin.replaceChildren(`${name}, from `, html("a", { href: `#${from}` }, $(from).querySelector("h2").textContent));
    };
    for (const n of section.querySelectorAll(".katex-html [data-term]")) {
      const term = n.dataset.term;
      n.tabIndex = 0;
      n.setAttribute("role", "button");
      n.setAttribute("aria-label", TERMS[term][0]);
      n.onpointerenter = (e) => e.pointerType === "mouse" && light(term);
      n.onpointerleave = () => light(chosen);
      n.onfocus = () => n.matches(":focus-visible") && light(term);
      n.onblur = () => light(chosen);
      const pick = () => light((chosen = chosen === term ? null : term));
      n.addEventListener("click", pick);
      n.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
    }
  }

  // ---------- definitions ----------
  function details(s) {
    const list = html("dl");
    const row = (name, value, isMath) => {
      if (!value) return;
      const dd = html("dd");
      if (isMath) dd.innerHTML = value;
      else dd.textContent = value;
      list.append(html("dt", {}, name), dd);
    };
    row("Space", s.space, true);
    row("Frame", s.frame);
    row("Unit", s.unit);
    return list;
  }
  function definitions() {
    const tip = html("div", { id: "symtip", hidden: true });
    tip.setAttribute("role", "status");
    document.body.append(tip);
    let current = null;
    const hide = () => {
      current?.classList.remove("on");
      current = null;
      tip.hidden = true;
    };
    const show = (node) => {
      const s = MATH.symbols[node.dataset.s];
      if (!s || node === current) return;
      hide();
      current = node;
      node.classList.add("on");
      const head = html("div", { className: "head" }), sign = html("span");
      sign.innerHTML = s.html;
      head.append(sign, html("b", {}, s.name));
      tip.replaceChildren(head, html("div", {}, s.text), details(s));
      tip.hidden = false;
      const at = node.getBoundingClientRect(), size = tip.getBoundingClientRect();
      const below = at.bottom + 10 + size.height < innerHeight;
      tip.style.left = `${Math.min(Math.max(at.left + at.width / 2 - size.width / 2, 10), innerWidth - size.width - 10)}px`;
      tip.style.top = `${below ? at.bottom + 10 : Math.max(at.top - size.height - 10, 10)}px`;
    };
    const symbol = (target) => target.closest?.(".katex-html [data-s]");
    document.addEventListener("pointerover", (e) => {
      if (e.pointerType !== "mouse") return;
      const node = symbol(e.target);
      node ? show(node) : hide();
    });
    document.addEventListener("click", (e) => { const node = symbol(e.target); node ? show(node) : hide(); });
    addEventListener("scroll", hide, { passive: true });
    // In an equation the arrow keys walk through its symbols.
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") return hide();
      const box = e.target.closest?.(".eqbox");
      if (!box || (e.key !== "ArrowRight" && e.key !== "ArrowLeft")) return;
      e.preventDefault();
      const all = [...box.querySelectorAll(".katex-html [data-s]")];
      const index = all.indexOf(current) + (e.key === "ArrowRight" ? 1 : -1);
      show(all[(index + all.length) % all.length]);
    });
    document.addEventListener("focusin", (e) => {
      const box = e.target.closest?.(".eqbox");
      if (box && box.matches(":focus-visible")) show(box.querySelector(".katex-html [data-s]"));
    });
    document.addEventListener("focusout", hide);
  }
  function key() {
    const dialog = html("dialog", { id: "key" });
    dialog.setAttribute("aria-label", "Symbols");
    const search = html("input", { type: "search", placeholder: "Search a symbol or a word" });
    search.setAttribute("aria-label", "Search the symbols");
    const list = html("div");
    for (const [id, s] of Object.entries(MATH.symbols)) {
      const sign = html("div"), body = html("div", {}, html("b", {}, s.name), html("div", {}, s.text), details(s));
      sign.innerHTML = s.html;
      const item = html("article", {}, sign, body);
      item.dataset.words = `${id} ${s.name} ${s.text}`.toLowerCase();
      list.append(item);
    }
    search.oninput = () => { for (const item of list.children) item.hidden = !item.dataset.words.includes(search.value.trim().toLowerCase()); };
    dialog.append(html("header", {}, search, html("button", { type: "button", onclick: () => dialog.close() }, "Close")), list);
    dialog.onclick = (e) => { if (e.target === dialog) dialog.close(); };
    document.body.append(dialog);
    $("keyopen").onclick = () => dialog.showModal();
  }
  function theme() {
    const root = document.documentElement, button = $("theme");
    const show = () => {
      const dark = root.dataset.theme === "dark";
      button.textContent = dark ? "Light" : "Dark";
      button.setAttribute("aria-label", dark ? "Use the light page" : "Use the dark page");
    };
    button.onclick = () => {
      if (root.dataset.theme === "dark") delete root.dataset.theme;
      else root.dataset.theme = "dark";
      try { localStorage.setItem("theme", root.dataset.theme || "light"); } catch { /* private window */ }
      show();
    };
    show();
  }
  function navigation() {
    const links = [...document.querySelectorAll(".nav a")];
    const sections = links.map((a) => document.querySelector(a.hash));
    const mark = () => {
      let at = 0;
      sections.forEach((s, i) => { if (s.getBoundingClientRect().top < innerHeight * 0.35) at = i; });
      links.forEach((a, i) => (i === at ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")));
    };
    addEventListener("scroll", mark, { passive: true });
    mark();
  }

  function start(params) {
    problemFigure(params);
    Drawing.frames($("fig-frames"), MATH, STILLS);
    Drawing.rotor($("fig-rotor"), MATH, STILLS);
    allocationFigure(params, 0.0203);
    Drawing.freebody($("fig-newton"), MATH, STILLS, { thrusts: false });
    Drawing.freebody($("fig-model"), MATH, STILLS, { thrusts: true });
    document.querySelectorAll(".terms").forEach(terms);
    definitions();
    key();
    navigation();
    theme();
    if (typeof Diagram !== "undefined") Diagram.create($("diagram"), DIAGRAM, MATH, { view: "training" });
  }
  return { start };
})();
