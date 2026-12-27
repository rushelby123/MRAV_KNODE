// Talk mode: one screen at a time, full screen, driven by the keys of a presentation remote.
// An element with data-step=n appears at step n of its screen. Elements with data-part take turns:
// each is alone on the screen for its own steps, counted from 1 inside it, or for a single step
// with data-part="whole". Outside talk mode everything shows.
const Talk = (() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const FORWARD = ["ArrowRight", "PageDown", " "], BACK = ["ArrowLeft", "PageUp"];
  let screens = [], at = 0, step = 1, on = false, bar, count;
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
    count.textContent = `${at + 1} / ${screens.length}`;
  }
  function forward() {
    if (step < steps(screens[at])) { step++; reveal(); act(true); } else if (at + 1 < screens.length) show(at + 1, 1, true);
  }
  function back() {
    if (step > 1) { step--; reveal(); act(false); } else if (at > 0) show(at - 1, "last");
  }
  function enter() {
    // Start from the screen the reader is looking at.
    const middle = innerHeight / 2;
    let from = 0;
    screens.forEach((s, i) => { if (s.getBoundingClientRect().top < middle) from = i; });
    on = true;
    document.body.classList.add("talk");
    bar.hidden = false;
    document.activeElement?.blur();
    show(from);
    document.documentElement.requestFullscreen?.().catch(() => { /* a phone may refuse: the page still fills the window */ });
  }
  function leave() {
    if (!on) return;
    on = false;
    const shown = screens[at];
    document.body.classList.remove("talk");
    shown.classList.remove("now");
    bar.hidden = true;
    reveal();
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
  function onKey(e) {
    if (!on || e.ctrlKey || e.metaKey || e.altKey || document.querySelector("dialog[open]")) return;
    // In the lab the controls keep their own keys, apart from those of a remote.
    const control = screens[at].id === "simulator" && e.target.closest?.("input, select, button, summary, [tabindex]");
    if (control && !e.key.startsWith("Page") && e.key !== "Escape") return;
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const act = FORWARD.includes(key) ? forward : BACK.includes(key) ? back : { Escape: leave, n: notes, d: () => $("theme").click() }[key];
    if (!act) return;
    e.preventDefault();
    e.stopPropagation();
    act();
  }
  function start(own) {
    acts = own;
    screens = [...document.querySelectorAll(".screen"), $("simulator")];
    const button = (name, words, act) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = words;
      b.setAttribute("aria-label", name);
      b.onclick = () => { act(); b.blur(); };
      return b;
    };
    bar = document.createElement("div");
    bar.id = "talkbar";
    bar.hidden = true;
    count = document.createElement("span");
    count.setAttribute("aria-live", "polite");
    bar.append(button("Back", "‹", back), count, button("Forward", "›", forward), button("Notes", "Notes", notes), button("Leave the presentation", "Exit", leave));
    document.body.append(bar);
    $("present").onclick = enter;
    addEventListener("keydown", onKey, true);
    addEventListener("fullscreenchange", () => { if (!document.fullscreenElement) leave(); });
    document.addEventListener("diagramdrawn", reveal, true);
  }
  return { start };
})();
