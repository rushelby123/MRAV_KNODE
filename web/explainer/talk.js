// Talk mode: one screen at a time, full screen, driven by the keys of a presentation remote.
// An element with data-step=n appears at step n of its screen. Outside talk mode everything shows.
const Talk = (() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const FORWARD = ["ArrowRight", "PageDown", " "], BACK = ["ArrowLeft", "PageUp"];
  let screens = [], at = 0, step = 1, on = false, bar, count;
  let switches = {}; // screen id -> act(turned): a switch that one more step turns, so that no mouse is needed

  const built = (screen) => Math.max(1, ...[...screen.querySelectorAll("[data-step]")].map((n) => Number(n.dataset.step)));
  const steps = (screen) => built(screen) + (switches[screen.id] ? 1 : 0);
  function turn() { switches[screens[at].id]?.(step > built(screens[at])); }
  // Diagrams are drawn again when their size changes: the page calls this after every drawing.
  function reveal() {
    for (const n of document.querySelectorAll("[data-step]")) {
      n.classList.toggle("later", on && screens[at].contains(n) && Number(n.dataset.step) > step);
    }
  }
  function show(index, first = 1) {
    screens[at]?.classList.remove("now");
    for (const n of document.querySelectorAll(".notes[open]")) n.open = false;
    at = index;
    screens[at].classList.add("now");
    screens[at].scrollTop = 0;
    step = first === "last" ? steps(screens[at]) : first;
    dispatchEvent(new Event("resize"));
    reveal();
    turn();
    count.textContent = `${at + 1} / ${screens.length}`;
  }
  function forward() {
    if (step < steps(screens[at])) { step++; reveal(); turn(); } else if (at + 1 < screens.length) show(at + 1);
  }
  function back() {
    if (step > 1) { step--; reveal(); turn(); } else if (at > 0) show(at - 1, "last");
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
    const last = screens[at];
    document.body.classList.remove("talk");
    last.classList.remove("now");
    bar.hidden = true;
    reveal();
    if (document.fullscreenElement) document.exitFullscreen();
    dispatchEvent(new Event("resize"));
    last.scrollIntoView({ behavior: "instant" });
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
  function start(acts) {
    switches = acts;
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
