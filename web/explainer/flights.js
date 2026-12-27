// Screens 12 and 14, the two uses of the model, as two short films. The flights are computed here,
// by the code of the simulator, on its first experiment and with the models the page ships. The
// drones are the 3D scene in the look of the drawings; lines and words are SVG over it. In the page
// a film plays once, when it comes into view, then stands still. In a talk it moves only at a key.
// The video of the README (web/scene/video.html) shows the same two flights in the full 3D scene.
const Flights = (() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const DEG = Math.PI / 180;
  const RUN = 2; // s of free run
  const QUIET = 2.5, PUSHED = 3, PUSH = [4, 0, 0]; // s, s, N along x: the first push of the simulator
  const PER_NEWTON = 0.13; // m of arrow
  const COLOR = { real: "var(--ink)", physics: "var(--physics)", learned: "var(--learned)", gap: "var(--residual)" };
  const TINT = { real: "#1b1f24", physics: "#b4500f", learned: "#1a5fc4" }; // of the 3D drones, in both themes
  const reduced = typeof matchMedia === "undefined" ? { matches: true } : matchMedia("(prefers-reduced-motion: reduce)");
  const talking = () => document.body.classList.contains("talk");
  const size = (v) => Math.hypot(v[0], v[1], v[2]);

  // ---------- the flights ----------
  function start(test, maneuver) {
    const { setup } = DATA.experiments[0], { params, gains, altitude, maneuvers } = DATA[setup.platform];
    const [models] = Lab.shipped(DATA.models, setup);
    return Lab.createRun({
      params, gains, altitude, axes: maneuvers[maneuver], setup, test, duration: RUN, gain: DATA.gains.clean,
      models: { learned: models.paper, linear: models.linear },
    });
  }
  // One picture every 8 ms: {t, drones: {key: state for the scene}, wrenches: {key: body frame, N and
  // N m}, forces: {key: world vector, N}}.
  function record(run, seconds) {
    const { params } = DATA[DATA.experiments[0].setup.platform];
    const drone = (x, thrust) => ({ pos: x.slice(0, 3), quat: x.slice(6, 10), rotors: thrust.map((f) => Math.sqrt(Math.max(f, 0) / params.c_f)) });
    const pictures = [];
    const keep = () => {
      const { state, thrust } = run.real, turn = Drawing.fromQuaternion(state.slice(6, 10));
      const world = (w) => turn.map((row) => row[0] * w[0] + row[1] * w[1] + row[2] * w[2]);
      const wrenches = Object.fromEntries(Object.entries({ real: run.wrench, ...run.estimates }).map(([key, w]) => [key, [...w]]));
      pictures.push({
        t: run.t,
        drones: { real: drone(state, thrust), ...Object.fromEntries(run.ghosts.map((g) => [g.key, drone(g.state, g.command)])) },
        wrenches,
        forces: Object.fromEntries(Object.entries(wrenches).map(([key, w]) => [key, world(w)])),
      });
    };
    keep();
    while (!run.stopped && run.k < Math.round(seconds / run.dt)) {
      run.step();
      if (run.k % 2 === 0 || run.stopped) keep();
    }
    return pictures;
  }
  // From one start, with the same thrusts.
  function flyFree() {
    const run = start("free", "circle");
    return { run, film: record(run, RUN) };
  }
  // Nobody pushes for QUIET seconds, then a steady push for PUSHED: each piece of it begins while the
  // one before ends, and together they are constant.
  function flyPushed() {
    const run = start("wrench", "hover"), end = QUIET + PUSHED;
    for (let t = QUIET; t < end; t += 0.9) run.pushNow({ start: t, duration: 1.2, wrench: [...PUSH, 0, 0, 0] });
    return { run, film: record(run, end) };
  }

  // ---------- the stage and the player ----------
  // A live view under a drawing. at(point) is the place of a world point in the drawing.
  function stage(fig, { drones, points, margin, nearest, azimuth, elevation }) {
    const view = document.createElement("div");
    view.style.cssText = "position:absolute;inset:0;z-index:0";
    fig.svg.before(view);
    const scene = LabScene.create(view, {
      platform: DATA.experiments[0].setup.platform, look: "studio", overlay: false, simple: new URLSearchParams(location.search).has("simple"),
      cameraAzimuth: azimuth * DEG, cameraElevation: elevation * DEG,
    });
    scene.setDrones(drones.map((key) => ({ key, label: "", color: TINT[key], ghost: key !== "real" })));
    scene.frame(points, margin, nearest);
    const { width, height } = fig.svg.viewBox.baseVal;
    const at = (point) => {
      const { x, y } = scene.project(point);
      return [(x * width) / view.clientWidth, (y * height) / view.clientHeight];
    };
    return { view, scene, at };
  }
  // seek shows an instant, play a stretch in real time. Both draw through `draw(t)`, if `view` is on
  // the page: a talk hides the other screens.
  function player(view, draw) {
    let now = 0, id = 0;
    const again = () => { if (view.clientWidth) draw(now); };
    function seek(t) {
      cancelAnimationFrame(id);
      id = 0;
      now = t;
      again();
    }
    function play(from, to) {
      seek(reduced.matches ? to : from);
      if (reduced.matches) return;
      const began = performance.now();
      const frame = (time) => {
        now = Math.min(from + Math.max(time - began, 0) / 1000, to);
        id = now < to ? requestAnimationFrame(frame) : 0;
        again();
      };
      id = requestAnimationFrame(frame);
    }
    return { seek, play, again };
  }
  // The drawing takes its place at once, its film is made when it is about to be seen: one more
  // WebGL view and one flight to compute. `make` returns {view, scene, player}, `whole` plays the
  // film from the first to the last picture.
  function onDemand(host, label, make, whole, size) {
    const fig = Drawing.figure(host, MATH, null, label, size);
    let film = null, seen = false;
    const get = () => {
      if (film) return film;
      film = make(fig, host);
      new ResizeObserver(() => { film.scene.resize(); film.player.again(); }).observe(film.view);
      return film;
    };
    new IntersectionObserver((entries) => { if (entries.some((e) => e.isIntersecting)) get(); }, { rootMargin: "300px" }).observe(host);
    // In view: most of the drawing or, in a low window, most of the window.
    const inView = (e) => e.intersectionRatio >= 0.7 || e.intersectionRect.height >= 0.7 * innerHeight;
    new IntersectionObserver((entries) => {
      if (seen || talking() || !entries.some(inView)) return;
      seen = true;
      whole(get());
    }, { threshold: [0.3, 0.4, 0.5, 0.6, 0.7] }).observe(host);
    return () => { seen = true; return get(); };
  }
  const picture = (film, t) => film[Math.min(film.length - 1, Math.round(t / (film[1].t - film[0].t)))];

  // ---------- use 1: a free run from one start, with the same thrusts ----------
  function makeRun(fig) {
    const { run, film } = flyFree(), end = film[film.length - 1];
    const path = Object.fromEntries(["real", "physics", "learned"].map((key) => [key, film.map((p) => p.drones[key].pos)]));
    const made = stage(fig, { drones: ["real", "physics", "learned"], points: Object.values(path).flat(), margin: 0.72, azimuth: -90, elevation: 14 });
    const { scene, at } = made;
    const gaps = run.numbers(), away = (key) => Lab.length(gaps[key].dist);

    made.player = player(made.view, (t) => {
      const now = picture(film, t), i = film.indexOf(now), done = now === end;
      for (const key of ["real", "physics", "learned"]) scene.setState(key, now.drones[key]);
      scene.render(now.t);
      fig.clear();
      for (const [key, dash] of [["physics"], ["real"], ["learned", "9 8"]]) {
        fig.term(key).line(path[key].slice(0, i + 1).map(at), { color: COLOR[key], width: 1.5, dash });
      }
      const from = at(path.real[0]), origin = fig.term("");
      if (i > film.length / 4) origin.word([from[0] + 6, from[1]], "start", "e", { color: "var(--ink-2)" });
      origin.dot(from, COLOR.real, 3);

      const beside = (key, up) => at(now.drones[key].pos.map((v, k) => v + (k === 2 ? up : 0)));
      const low = beside("real", -0.3);
      if (done) {
        const line = fig.term("gap"), [a, b] = [at(now.drones.real.pos), at(now.drones.physics.pos)];
        line.line([a, b], { color: COLOR.gap });
        line.word([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], away("physics"), "w", { gap: 8, color: COLOR.gap });
      }
      fig.term("physics").word(beside("physics", 0.3), "physics model", "n", { color: COLOR.physics });
      fig.term("real").word(low, "real drone", "s", { gap: 2 });
      const below = (row, words) => fig.term("learned").word([low[0], low[1] + 26 * row], words, "s", { gap: 2, color: COLOR.learned });
      below(1, `learned model (network)${done ? `, ${away("learned")} away` : ""}`);
      if (done) below(2, `linear fit, ${away("linear")} away`);
    });
    return made;
  }

  // ---------- use 2: nobody pushes, then somebody does ----------
  function makePush(fig, host) {
    const { film } = flyPushed(), end = QUIET + PUSHED, centre = film[0].drones.real.pos;
    // In view: the drone, and the arrows of MO, down and to the right.
    const around = [[-0.5, 0, 0.2], [0.62, 0, -0.55]].map((d) => centre.map((v, k) => v + d[k]));
    const made = stage(fig, { drones: ["real"], points: around, margin: 0.12, nearest: 1.4, azimuth: -72, elevation: 20 });
    const { scene, at } = made;
    const curves = film.filter((_, i) => i % 2 === 0).map((p) => ({ t: p.t, real: size(p.forces.real), physics: size(p.forces.physics || [0, 0, 0]), learned: size(p.forces.learned || [0, 0, 0]) }));
    const series = [
      { field: "real", color: "--real", name: "true push" },
      { field: "physics", color: "--physics", name: "MO", model: "physics" },
      { field: "learned", color: "--learned", name: "NeMO", model: "learned", dash: true },
    ];
    // NeMO reads the motion with the mass of the model.
    const share = `${Math.round(100 * (1 + DATA.experiments[0].setup.errors.mass))}%`;
    const reads = `reads ${share}: the model believes ${share} of the mass`;

    made.player = player(made.view, (t) => {
      const now = picture(film, t), { real } = now.drones;
      scene.setState("real", real);
      scene.render(now.t);
      fig.clear();
      // The drone passes behind the names.
      const word = (term, ...rest) => { term.word(...rest).style.textShadow = Array(4).fill("0 0 4px var(--page)").join(","); };
      for (const [key, name, side] of [["physics", "MO", "s"], ["learned", "NeMO", "n"], ["real", "push", "e"]]) {
        const force = now.forces[key], arrow = fig.term(key);
        if (!force || size(force) < 0.1) {
          // An estimate of zero is an answer too.
          if (key === "learned") word(arrow, at(real.pos.map((v, k) => v + (k === 2 ? 0.2 : 0))), `${name}: no force`, "n", { gap: 4, color: COLOR[key] });
          continue;
        }
        const tip = at(real.pos.map((v, k) => v + PER_NEWTON * force[k]));
        arrow.arrow(at(real.pos), tip, { color: COLOR[key], width: 1.5, size: 12 });
        word(arrow, tip, name, side, { gap: 7, color: COLOR[key] });
      }
      fig.term("").dot(at(real.pos), COLOR.real, 3);
      // Somebody will ask why NeMO stays below the push: said at its curve, once the push is full.
      const full = t > QUIET && size(now.forces.real) > 0.99 * size(PUSH);
      const note = full ? { field: "learned", from: QUIET + 0.4, color: "--learned", text: reads } : undefined;
      const says = full ? `. NeMO ${reads}` : "";
      // Where there is room, the model that each observer uses stands beside its name.
      const wide = $("plot-push").clientWidth > 600;
      const named = series.map((s) => (wide && s.model ? { ...s, name: `${s.name}, ${s.model}` } : s));
      Charts.timeChart($("plot-push"), { points: curves.filter((p) => p.t <= now.t + 1e-9), series: named, right: wide ? 134 : undefined, unit: "N", title: "Magnitude of the force", window: end, now: end, floor: 6, positive: true, digits: 1, note, label: `Magnitude of the true push and of the two estimates${says}` });
      host.dispatchEvent(new CustomEvent("moment", { detail: t > QUIET ? 1 : 0 }));
    });
    new ResizeObserver(() => made.player.again()).observe($("plot-push"));
    return made;
  }

  // The films in their places. Returns what each screen does at the steps of a talk.
  function create(choice) {
    const free = onDemand($("fig-predict"), "The real drone and two predictions, from one start and with the same thrusts. After two seconds the physics model is metres away, the learned model is still on the real drone.",
      makeRun, (film) => film.player.play(0, RUN));
    $("again").onclick = () => free().player.play(0, RUN);

    const host = $("fig-wrench"), end = QUIET + PUSHED;
    const pushed = onDemand(host, "The drone with three forces at its centre: the true push, the estimate of the classical observer, MO, and the one of NeMO. When nobody pushes, MO still reports a force.",
      makePush, (film) => film.player.play(0, end), { height: 340, font: "clamp(15px, 3cqw, 26px)" });
    const moments = [() => pushed().player.play(0, QUIET), () => pushed().player.play(QUIET, end)];
    const pick = choice("Moment", "moment", ["Nobody pushes", "Somebody pushes"], (i) => moments[i]());
    host.before(pick.box);
    host.addEventListener("moment", (e) => pick.set(e.detail));

    return {
      // Common start; two seconds of flight; the sentence that leads to the second use.
      predict: {
        at: (step, forward) => (step === 2 && forward ? free().player.play(0, RUN) : free().player.seek(step === 1 ? 0 : RUN)),
        rest: () => free().player.seek(RUN),
      },
      // Nobody pushes; a push; the numbers.
      wrench: {
        at: (step, forward) => (step === 2 && forward ? moments[1]() : pushed().player.seek(step === 1 ? QUIET : end)),
        rest: () => pushed().player.seek(end),
      },
    };
  }
  return { create, flyFree, flyPushed, picture, RUN, QUIET, PUSHED, PUSH };
})();

if (typeof module !== "undefined") module.exports = Flights;
