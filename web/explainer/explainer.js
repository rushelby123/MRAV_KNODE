// The explanation above the simulator: drawings, definitions of the symbols, navigation.
// Nothing here moves by itself. MATH holds math rendered at build time (web/explainer/build.mjs):
// it is the only text that goes through innerHTML.
const Explainer = (() => {
  "use strict";
  const $ = (id) => document.getElementById(id);

  function html(tag, attrs = {}, ...children) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) k in n ? (n[k] = v) : n.setAttribute(k, v);
    n.append(...children);
    return n;
  }

  // ---------- plots ----------
  // Data of results/talk.json, written by experiments/talk.py.
  function residualPlot() {
    const { true: real, learned, dt } = TALK.residual;
    const points = real.map((v, i) => ({ t: i * dt, real: v, learned: learned[i] }));
    const series = [{ field: "real", color: "--residual", name: "missing" }, { field: "learned", color: "--learned", name: "learned", dash: true }];
    Charts.timeChart($("plot-residual"), { points, series, unit: "m/s²", window: 8, now: 8, floor: 0.1, label: "Missing acceleration along x, and what the network learned" });
  }
  let learnedPart = "mo";
  function pushPlot() {
    const { dt } = TALK.push, points = TALK.push.true.map((v, i) => ({ t: 1 + i * dt, real: v, seen: TALK.push[learnedPart][i] }));
    const series = [{ field: "real", color: "--real", name: "true push" }, { field: "seen", color: learnedPart === "mo" ? "--physics" : "--learned", name: learnedPart === "mo" ? "MO" : "NeMO", dash: true }];
    Charts.timeChart($("plot-push"), { points, series, unit: "N", window: 9, now: 10, floor: 1, label: "True vertical push and the estimate of the wrench observer" });
  }
  function plots() {
    // Drawn again whenever the box changes size, so that lines and text keep their thickness.
    const watch = new ResizeObserver((entries) => entries.forEach((e) => (e.target.id === "plot-push" ? pushPlot : residualPlot)()));
    watch.observe($("plot-residual"));
    watch.observe($("plot-push"));
    $("diagram-observer").addEventListener("diagramswitch", (e) => { learnedPart = e.detail; pushPlot(); });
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
    Drawing.problem($("fig-problem"), MATH, STILLS);
    Drawing.frames($("fig-frames"), MATH, STILLS);
    Drawing.rotor($("fig-rotor"), MATH, STILLS);
    allocationFigure(params, 0.0203);
    Drawing.freebody($("fig-newton"), MATH, STILLS, { thrusts: false });
    Drawing.freebody($("fig-model"), MATH, STILLS, { thrusts: true });
    Drawing.paths($("fig-reality"), MATH, STILLS, TALK, { knode: false });
    Drawing.paths($("fig-knode"), MATH, STILLS, TALK, { knode: true });
    Drawing.data($("fig-data"), MATH, STILLS);
    document.querySelectorAll(".terms").forEach(terms);
    // In a talk the vectors of the model appear together with their terms.
    for (const n of document.querySelectorAll("#fig-model [data-term]")) {
      const term = { actuation: "thrust", omega: "gyro" }[n.dataset.term] || n.dataset.term;
      const step = document.querySelector(`#eq-full [data-term="${term}"]`)?.dataset.step;
      if (step) n.dataset.step = step;
    }
    definitions();
    key();
    navigation();
    theme();
    const diagrams = {};
    for (const view of ["training", "flight", "observer"]) diagrams[view] = Diagram.create($(`diagram-${view}`), DIAGRAM, MATH, { view });
    plots();
    Talk.start({
      allocation: (parallel) => document.querySelectorAll("#allocation input[name=tilt]")[parallel ? 1 : 0].click(),
      observer: (learned) => diagrams.observer.setSwitch(learned ? "nemo" : "mo"),
    });
  }
  return { start };
})();
