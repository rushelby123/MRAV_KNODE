// Talk mode: one screen at a time, full screen, driven by the keys of a presentation remote. The
// talk follows a path, all the screens or those marked data-short; the others are then backup,
// reached from the overview (O) and left again with B or with the arrows.
// An element with data-step=n appears at step n of its screen. Elements with data-part take turns:
// each is alone on the screen for its own steps, counted from 1 inside it, or for a single step
// with data-part="whole". Outside talk mode everything shows.
const Talk = (() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const FORWARD = ["ArrowRight", "PageDown", " "], BACK = ["ArrowLeft", "PageUp"];
  const SHORTCUTS = [
    ["← →", "ArrowLeft ArrowRight", "Previous or next step"],
    ["Space", " ", "Next step forward"],
    ["Page Up, Page Down", "PageUp PageDown", "Step back or forward"],
    ["↑ ↓", "ArrowUp ArrowDown", "Scroll the open notes"],
    ["O", "o", "Overview of all screens"],
    ["B", "b", "Back to the talk"],
    ["N", "n", "Open or close notes"],
    ["D", "d", "Light or dark theme"],
    ["?", "?", "Show these shortcuts"],
    ["Escape", "Escape", "Close, or leave talk"],
  ];
  // Fields where one types text: they keep their keys.
  const FIELD = "textarea, [contenteditable], input:not([type=radio], [type=checkbox], [type=range], [type=button])";
  let screens = [], at = 0, step = 1, on = false, bar, count, home;
  // The screens of the chosen path, by index, and where the last detour from the overview began.
  let path = [], mark = null, escaped = -1e9;
  let choose, overview, help, cells = [], typed = "", shownNumber, picked = 0;
  // The element whose focus a pointer gave or touched: its keys are the talk's, not its own.
  let pointing = false, pointed = null;
  const visited = new Set();
  // What a screen does besides showing its elements: {screen id: {extra, at(step, forward, built),
  // rest()}}. `extra`: steps after `built`, those of its elements. `at` runs at every step, `forward`
  // is true when the presenter has just moved on to it. `rest` runs when the talk is left.
  let acts = {};

  const last = (box) => Math.max(1, ...[...box.querySelectorAll("[data-step]")].map((n) => Number(n.dataset.step)));
  // The parts of a screen, each with its first and last step. The last one stays to the end.
  function parts(screen) {
    let next = 1;
    return [...screen.querySelectorAll("[data-part]")].map((node, i, all) => {
      const whole = node.dataset.part === "whole", from = next;
      next += whole ? 1 : last(node);
      return { node, whole, from, to: i === all.length - 1 ? Infinity : next - 1, length: next - 1 };
    });
  }
  const built = (screen) => parts(screen).at(-1)?.length ?? last(screen);
  const steps = (screen) => built(screen) + (acts[screen.id]?.extra || 0);
  function act(forward) { acts[screens[at].id]?.at(step, forward, built(screens[at])); }
  // Diagrams are drawn again when their size changes: the page calls this after every drawing.
  function reveal() {
    const now = on ? parts(screens[at]) : [];
    for (const n of document.querySelectorAll("[data-part]")) {
      const part = now.find((p) => p.node === n);
      n.classList.toggle("gone", !!part && (step < part.from || step > part.to));
    }
    for (const n of document.querySelectorAll("[data-step]")) {
      const part = now.find((p) => p.node.contains(n));
      const own = part?.whole ? 1 : Number(n.dataset.step) + (part ? part.from - 1 : 0);
      n.classList.toggle("later", on && screens[at].contains(n) && own > step);
    }
  }
  function show(index, first = 1, forward = false) {
    screens[at]?.classList.remove("now");
    for (const n of document.querySelectorAll(".notes[open]")) n.open = false;
    at = index;
    screens[at].classList.add("now");
    visited.add(screens[at]);
    screens[at].scrollTop = 0;
    step = first === "last" ? steps(screens[at]) : first;
    dispatchEvent(new Event("resize"));
    reveal();
    act(forward);
    const place = path.indexOf(at);
    count.textContent = place < 0 ? "Backup" : `${place + 1} / ${path.length}`;
    home.hidden = place >= 0;
  }
  // The next or previous screen of the path. Past the ends of a backup screen: back to the talk.
  function move(by, first) {
    const place = path.indexOf(at);
    if (place < 0) return resume();
    const next = path[place + by];
    if (next === undefined) return;
    if (mark) mark.passed = true;
    show(next, first, by > 0);
  }
  function forward() {
    if (step < steps(screens[at])) { step++; reveal(); act(true); } else move(1, 1);
  }
  function back() {
    if (step > 1) { step--; reveal(); act(false); } else move(-1, "last");
  }
  function resume() {
    if (!mark) return;
    const { screen, step: left } = mark;
    mark = null;
    show(screen, left);
  }
  function jump(index) {
    overview.close();
    if (index === at) return;
    // Jumps in a row are one detour. After a move along the path the next jump begins a new one.
    if (!mark || mark.passed) mark = { screen: at, step };
    document.activeElement?.blur();
    show(index);
  }
  function enter(short) {
    // Start from the screen of the path at, or before, the one the reader is looking at.
    const middle = innerHeight / 2;
    let from = 0;
    screens.forEach((s, i) => { if (s.getBoundingClientRect().top < middle) from = i; });
    path = screens.map((_, i) => i).filter((i) => !short || screens[i].hasAttribute("data-short"));
    mark = null;
    on = true;
    document.body.classList.add("talk");
    bar.hidden = false;
    document.activeElement?.blur();
    show(path.findLast((i) => i <= from) ?? path[0]);
    // Where Chrome allows it, Escape reaches the page in full screen, so that it can close an overlay.
    // A phone may refuse the full screen: the page still fills the window.
    document.documentElement.requestFullscreen?.()?.then(() => navigator.keyboard?.lock?.(["Escape"])).catch(() => {});
  }
  function leave() {
    if (!on) return;
    on = false;
    const shown = screens[at];
    document.body.classList.remove("talk");
    shown.classList.remove("now");
    bar.hidden = true;
    reveal();
    navigator.keyboard?.unlock?.();
    if (document.fullscreenElement) document.exitFullscreen();
    dispatchEvent(new Event("resize"));
    for (const screen of visited) acts[screen.id]?.rest?.();
    visited.clear();
    shown.scrollIntoView({ behavior: "instant" });
    $("present").focus({ preventScroll: true });
  }
  function notes() {
    const box = screens[at].querySelector(".notes");
    if (box) box.open = !box.open;
  }
  const openNotes = () => screens[at].querySelector(".notes[open]");
  // About three lines.
  const scrollNotes = (box, by) => box.scrollBy({ top: by * 3 * parseFloat(getComputedStyle(box).lineHeight), behavior: "instant" });
  const element = (tag, props = {}, ...children) => {
    const n = Object.assign(document.createElement(tag), props);
    n.append(...children);
    return n;
  };
  function dialog(id, label, ...children) {
    const d = element("dialog", { id, className: "talkbox" }, ...children);
    d.setAttribute("aria-label", label);
    // A click beside the box closes it.
    d.onclick = (e) => { if (e.target === d) d.close(); };
    document.body.append(d);
    return d;
  }
  const closer = (words, box) => element("button", { type: "button", textContent: words, onclick: () => box().close() });
  const title = (screen) => screen.querySelector("h1, h2").textContent;

  function makeChoice() {
    const option = (short, name, words) => element("button", { type: "button", autofocus: short, onclick: () => { choose.close(); enter(short); } },
      element("b", { textContent: name }), element("span", { textContent: words }));
    const short = screens.filter((s) => s.hasAttribute("data-short")).length;
    const options = [option(true, "Short, about 5 minutes", `${short} screens, the others as backup`), option(false, "Full, about 15 minutes", `All ${screens.length} screens`)];
    choose = dialog("talkpaths", "Present", element("h2", { textContent: "Present" }), ...options,
      element("p", { textContent: "During the talk: O overview, ? shortcuts." }), closer("Cancel", () => choose));
    // A remote has no Tab.
    choose.onkeydown = (e) => {
      if (!/^(Arrow|Page)/.test(e.key)) return;
      e.preventDefault();
      options[/Down|Right/.test(e.key) ? 1 : 0].focus();
    };
  }
  function makeOverview() {
    cells = screens.map((screen, i) => {
      const picture = typeof THUMBS !== "undefined" && THUMBS?.[screen.id];
      const short = screen.hasAttribute("data-short");
      const b = element("button", { type: "button", onclick: () => jump(i) },
        picture ? element("img", { src: picture, alt: "", width: 384, height: 216 }) : element("span", { className: "blank" }),
        element("span", { className: "name" }, element("b", { textContent: i + 1 }), element("span", { textContent: title(screen) }),
          ...(short ? [element("em", { textContent: "short" })] : [])));
      b.setAttribute("aria-label", `${i + 1}. ${title(screen)}${short ? ", short path" : ""}`);
      b.onfocus = () => select(i);
      return b;
    });
    shownNumber = element("output", { className: "typed" });
    overview = dialog("overview", "All screens",
      element("header", {}, element("h2", { textContent: "All screens" }), element("p", { textContent: "Type a number or use the arrows, then Enter." }), shownNumber, closer("Close", () => overview)),
      element("ol", {}, ...cells.map((b) => element("li", {}, b))));
  }
  function select(i) {
    picked = i;
    cells.forEach((b, k) => (k === i ? b.setAttribute("aria-current", "true") : b.removeAttribute("aria-current")));
  }
  function pick(i) { select(i); cells[i].focus(); }
  function number(digits) {
    typed = digits;
    shownNumber.textContent = typed && `Screen ${typed}`;
  }
  function openOverview() {
    number("");
    overview.showModal();
    pick(at);
  }
  function makeHelp() {
    const rows = SHORTCUTS.flatMap(([shown, keys, words]) => {
      const term = element("dt", {}, element("kbd", { textContent: shown }));
      term.dataset.keys = keys;
      return [term, element("dd", { textContent: words })];
    });
    help = dialog("shortcuts", "Keyboard shortcuts", element("h2", { textContent: "Shortcuts" }), element("dl", {}, ...rows), closer("Close", () => help));
  }
  const openHelp = () => help.showModal();

  // Keys while the overview or the shortcuts are open: nothing reaches the talk.
  function overlayKey(box, key, e) {
    const use = () => { e.preventDefault(); e.stopPropagation(); };
    if (key === "Escape") { use(); escaped = performance.now(); return box.close(); }
    if (key === (box === overview ? "o" : "?")) { use(); return e.repeat || box.close(); }
    if (box !== overview) {
      if (FORWARD.includes(key) || BACK.includes(key)) { if (!(key === " " && e.target.closest("button"))) use(); }
      return;
    }
    const columns = cells.filter((b) => b.parentNode.offsetTop === cells[0].parentNode.offsetTop).length;
    const by = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns, PageUp: -1, PageDown: 1 }[key];
    if (by) {
      use();
      number("");
      if (cells[picked + by]) pick(picked + by);
    } else if (/^\d$/.test(key)) {
      use();
      const fits = (d) => Number(d) >= 1 && Number(d) <= screens.length;
      const digits = fits(typed + key) ? typed + key : fits(key) ? key : "";
      number(digits);
      if (digits) pick(Number(digits) - 1);
    } else if (key === "Backspace") {
      use();
      number(typed.slice(0, -1));
      if (typed) pick(Number(typed) - 1);
    } else if ((key === "Enter" || key === " ") && (cells.includes(e.target) || e.target === box)) {
      use();
      jump(picked);
    }
  }
  function onKey(e) {
    if (!on || e.ctrlKey || e.metaKey || e.altKey) return;
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const open = document.querySelector("dialog[open]");
    if (open) return open === overview || open === help ? overlayKey(open, key, e) : undefined;
    const shortcut = { o: openOverview, b: resume, n: notes, d: () => $("theme").click(), "?": openHelp }[key];
    const text = e.target.matches?.(FIELD), own = e.target !== pointed;
    // A letter in a select chooses an option.
    if (shortcut && (text || (own && e.target.matches?.("select")))) return;
    // In the lab a control reached by keyboard keeps its own keys, apart from those of a remote and the shortcuts.
    const control = screens[at].id === "simulator" && e.target.closest?.("input, select, button, summary, [tabindex]");
    if (control && (text || own) && !shortcut && !e.key.startsWith("Page") && e.key !== "Escape") return;
    const opened = openNotes(), by = { ArrowUp: -1, ArrowDown: 1 }[key];
    const moves = FORWARD.includes(key) ? forward : BACK.includes(key) ? back : null;
    const escape = opened ? () => { escaped = performance.now(); opened.open = false; } : leave;
    const scroll = opened && by && (() => scrollNotes(opened, by));
    const act = moves || (key === "Escape" ? escape : scroll || shortcut);
    if (!act) return;
    e.preventDefault();
    e.stopPropagation();
    // A held key acts once: an arrow would run through the whole talk. Only the notes keep scrolling.
    if (!e.repeat || act === scroll) act();
  }
  function start(own) {
    acts = own;
    screens = [...document.querySelectorAll(".screen, #simulator")];
    const button = (name, words, act) => {
      const b = element("button", { type: "button", textContent: words });
      b.setAttribute("aria-label", name);
      // Blurred first: a dialog gives the focus back to what had it.
      b.onclick = () => { b.blur(); act(); };
      return b;
    };
    bar = element("div", { id: "talkbar", hidden: true });
    count = element("span");
    count.setAttribute("aria-live", "polite");
    home = button("Back to the talk", "Back to the talk", resume);
    home.className = "home";
    bar.append(button("Back", "‹", back), count, home, button("Forward", "›", forward), button("Notes", "Notes", notes),
      button("Overview", "Overview", openOverview), button("Keyboard shortcuts", "?", openHelp), button("Leave the presentation", "Exit", leave));
    document.body.append(bar);
    makeChoice();
    makeOverview();
    makeHelp();
    $("present").onclick = () => choose.showModal();
    addEventListener("keydown", onKey, true);
    addEventListener("keydown", (e) => { pointing = false; if (e.key === "Tab") pointed = null; }, true);
    addEventListener("pointerdown", () => { pointing = true; pointed = document.activeElement; }, true);
    // A dialog gives the focus back to what had it: that element stays as it was.
    addEventListener("focusin", (e) => {
      if (e.target.closest("dialog")) return;
      if (pointing || e.target !== pointed) pointed = pointing ? e.target : null;
    }, true);
    addEventListener("fullscreenchange", () => {
      if (document.fullscreenElement || !on) return;
      // Where the browser keeps Escape for itself, it first closes the overlay and the talk stays.
      const box = document.querySelector("#overview[open], #shortcuts[open]"), opened = openNotes();
      if (box) box.close();
      else if (opened) opened.open = false;
      else if (performance.now() - escaped > 500) leave();
    });
    document.addEventListener("diagramdrawn", reveal, true);
  }
  return { start };
})();
