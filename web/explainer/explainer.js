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

  function framesFigure(params) {
    const c = canvas("fig-frames", 560, 420, "The world frame on the ground, the body frame in the centre of the drone, the position p between them, and one rotor with its thrust along its own axis");
    const view = camera(330, 225, 300, 0.3, 0.55);
    const roll = 0.16, pitch = -0.2;
    const R = [
      [Math.cos(pitch), Math.sin(pitch) * Math.sin(roll), Math.sin(pitch) * Math.cos(roll)],
      [0, Math.cos(roll), -Math.sin(roll)],
      [-Math.sin(pitch), Math.cos(pitch) * Math.sin(roll), Math.cos(pitch) * Math.cos(roll)],
    ];
    const world = camera(80, 350, 300, 0.3, 0.55);
    const axes = (at, lengths, color, names, width) => lengths.forEach((length, i) => {
      const tip = [0, 0, 0], out = [0, 0, 0];
      tip[i] = length;
      out[i] = length + 0.06;
      c.arrow(at([0, 0, 0]), at(tip), color, width);
      c.math(...at(out), names[i]);
    });
    const centre = view([0, 0, 0]), origin = world([0, 0, 0]);
    c.arrow(origin, [centre[0] - 12, centre[1] + 9], "var(--ink-2)", 2, { "stroke-dasharray": "6 5" });
    c.math(origin[0] + 0.42 * (centre[0] - origin[0]) - 8, origin[1] + 0.42 * (centre[1] - origin[1]) - 18, "@p");
    axes(world, [0.24, 0.24, 0.24], "var(--ink)", ["x_W", "y_W", "z_W"], 3);
    c.math(origin[0] - 34, origin[1] - 10, "@FW");
    const drone = drawDrone(c, view, params, R);
    axes(drone.at, [0.64, 0.6, 0.36], "var(--real)", ["x_B", "y_B", "z_B"], 3);
    c.math(centre[0] - 34, centre[1] - 34, "@FB");
    const rotor = drone.parts[2];
    const base = plus(rotor.position, rotor.axis, 0.03);
    c.arrow(drone.at(base), drone.at(plus(base, rotor.axis, 0.36)), "var(--physics)", 5);
    const tip = drone.at(plus(base, rotor.axis, 0.36));
    c.math(tip[0] + 4, tip[1] - 16, "@gammai");
    const beside = drone.at(rotor.position);
    c.math(beside[0] + 58, beside[1] - 26, "@FA");
  }

  function rotorFigure() {
    const c = canvas("fig-rotor", 560, 380, "A rotor seen from the side. The thrust points up, the air goes down, the rotor turns counter-clockwise and the reaction torque turns the drone clockwise.");
    const x = 270, y = 170;
    c.add("rect", { x: x - 17, y: y + 6, width: 34, height: 74, rx: 6, fill: "var(--ink-2)" });
    c.line([x, y + 80], [x, y + 112], "var(--ink-2)", 10);
    c.add("ellipse", { cx: x, cy: y, rx: 128, ry: 25, fill: "var(--real)", "fill-opacity": 0.16, stroke: "var(--real)", "stroke-width": 1.5 });
    c.line([x - 126, y + 3], [x + 126, y - 3], "var(--ink)", 6);
    c.add("circle", { cx: x, cy: y, r: 9, fill: "var(--ink)" });
    c.arrow([x, y - 12], [x, 42], "var(--physics)", 6);
    c.math(x + 24, 58, "@gammai");
    c.text(x + 46, 63, "thrust", "", "start");
    for (const dx of [-92, -58, 58, 92]) c.arrow([x + dx, y + 48], [x + dx, y + 118], "var(--ink-2)", 2.5, { "stroke-dasharray": "5 4" });
    c.text(x + 108, y + 92, "air, down", "soft", "start");
    // Seen from above, counter-clockwise: the near side of the rotor moves to the right.
    c.add("path", { d: `M${x - 140} ${y + 14}A152 37 0 0 0 ${x + 118} ${y + 28}`, fill: "none", stroke: "var(--real)", "stroke-width": 3 });
    c.arrow([x + 106, y + 30.5], [x + 130, y + 24], "var(--real)", 3);
    c.math(x + 158, y + 22, "@Omega");
    c.text(x + 176, y + 27, "spin", "", "start");
    const low = y + 142;
    c.add("path", { d: `M${x + 62} ${low + 4}A66 20 0 0 1 ${x - 52} ${low + 13}`, fill: "none", stroke: "var(--physics)", "stroke-width": 4 });
    c.arrow([x - 44, low + 15.5], [x - 68, low + 4], "var(--physics)", 4);
    c.math(x - 92, low + 8, "@taui");
    c.text(x - 110, low + 13, "reaction torque", "", "end");
    c.text(24, 366, "The two turns are opposite, seen from above.", "soft", "start");
  }

  function allocationFigure(params, dragCoefficient) {
    const c = canvas("fig-allocation", 560, 330, "Hexarotor seen from above and the side, one arrow per rotor along its thrust");
    const figure = $("fig-allocation");
    const matrixBox = html("div", { className: "matrixbox" });
    c.box.after(matrixBox);
    let tilted = true, selected = 1;
    const layer = c.add("g", {});
    const caption = html("p", { className: "small", ariaLive: "polite" });
    caption.setAttribute("aria-live", "polite");
    const shown = () => ({ ...params, tilt: tilted ? params.tilt : 0, c_t: dragCoefficient, c_f: 1 });

    function draw() {
      const focus = document.activeElement?.dataset?.rotor, inMatrix = document.activeElement?.tagName === "BUTTON";
      layer.replaceChildren();
      const p = shown(), view = camera(280, 178, 300, 0.3, 0.72), G = Hexa.allocation(p);
      const drone = drawDrone(c, view, p, LEVEL, layer);
      drone.parts.forEach((r, i) => {
        const on = i === selected;
        drone.discs[i].setAttribute("fill-opacity", on ? 0.5 : 0.15);
        const base = plus(r.position, r.axis, 0.03);
        const g = c.add("g", { class: "rotor", tabindex: 0, role: "button", "data-rotor": i, "aria-label": `Rotor ${i + 1}`, "aria-pressed": on }, layer);
        const [x, y] = drone.at(r.position), number = drone.at(plus(r.position, r.position, 0.5));
        c.add("circle", { cx: x, cy: y, r: 44, fill: "transparent", class: "hit" }, g);
        c.arrow(drone.at(base), drone.at(plus(base, r.axis, 0.3)), on ? "var(--physics)" : "var(--ink-2)", on ? 6 : 2.5, {}, g);
        const label = c.add("text", { x: number[0] - (i === 3 || i === 4 ? 24 : 0), y: number[1] + 6, "text-anchor": "middle", class: on ? "strong" : "soft" }, g);
        label.textContent = i + 1;
        g.onclick = () => select(i);
        g.onpointerenter = (e) => { if (e.pointerType === "mouse") select(i); };
        g.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(i); } };
      });
      const grid = html("div", { className: "matrix" });
      grid.setAttribute("role", "table");
      grid.append(html("span", { className: "rowname" }, "Rotor"));
      for (let i = 0; i < 6; i++) {
        const b = html("button", { type: "button", onclick: () => select(i), className: i === selected ? "on" : "" }, String(i + 1));
        b.setAttribute("aria-pressed", i === selected);
        b.setAttribute("aria-label", `Rotor ${i + 1}`);
        b.dataset.column = i;
        grid.append(b);
      }
      ["force x", "force y", "force z", "torque x", "torque y", "torque z"].forEach((name, k) => {
        grid.append(html("span", { className: "rowname" }, name, k < 3 ? "" : html("span", { className: "unit" }, " (m)")));
        for (let i = 0; i < 6; i++) {
          const value = Math.abs(G[k][i]) < 5e-4 ? 0 : G[k][i];
          grid.append(html("span", { className: i === selected ? "on" : "" }, value.toFixed(2).replace("-", "−")));
        }
      });
      matrixBox.replaceChildren(grid);
      caption.textContent = tilted
        ? "Six independent columns: any force and any torque can be asked for, within the limits of the rotors."
        : "The rows of force x and force y are zero: a level drone cannot push sideways.";
      if (focus !== undefined) layer.querySelector(`[data-rotor="${focus}"]`)?.focus();
      else if (inMatrix) grid.querySelector(`[data-column="${selected}"]`)?.focus();
    }
    function select(i) {
      if (i === selected) return;
      selected = i;
      draw();
    }
    const choice = html("div", { className: "seg choice" });
    choice.setAttribute("role", "radiogroup");
    choice.setAttribute("aria-label", "Rotor geometry");
    for (const [name, value] of [["Tilted by 20°", true], ["Parallel", false]]) {
      const input = html("input", { type: "radio", name: "tilt", checked: value, onchange: () => { tilted = value; draw(); } });
      choice.append(html("label", {}, input, html("span", {}, name)));
    }
    c.box.before(choice);
    choice.style.margin = "0 0 10px";
    matrixBox.after(caption);
    figure.style.display = "block";
    draw();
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
    framesFigure(params);
    rotorFigure();
    allocationFigure(params, 0.0203);
    definitions();
    key();
    navigation();
    theme();
    if (typeof Diagram !== "undefined") Diagram.create($("diagram"), DIAGRAM, MATH, { view: "training" });
  }
  return { start };
})();
