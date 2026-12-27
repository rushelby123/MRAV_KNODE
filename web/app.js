// The simulator: tabs, fixed experiments, the running test, the 3D scene, the charts. In the first
// two tabs every choice has a trained model. "Train your own" is in train.js, created when its tab
// is opened. Data never goes through innerHTML.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const query = new URLSearchParams(location.search);

  // What differs on screen between the platforms. `quiet` is a missing wrench too small to matter.
  // The still camera of a free run keeps in view what is within `reach` metres of the real drone.
  const SCREEN = {
    hexarotor: {
      name: "Hexarotor",
      rotors: (thrust) => thrust.map((t) => Math.sqrt(Math.max(t, 0) / DATA.hexarotor.params.c_f)),
      ghostRotors: (u) => u.map((t) => Math.sqrt(Math.max(t, 0) / DATA.hexarotor.params.c_f)),
      quiet: { N: 0.05, "N m": 0.01 }, floor: { N: 0.5, "N m": 0.1 }, reach: 4.6, margin: 0.75,
    },
    quadrotor: {
      name: "Quadrotor",
      // Visual only: 800 rad/s at full speed, in the motor order of the scene.
      rotors: (speeds) => [2, 1, 3, 0].map((i) => 800 * Math.max(speeds[i], 0)),
      ghostRotors: (u) => [2, 1, 3, 0].map((i) => 800 * Math.max(u[i], 0)),
      quiet: { N: 0.02, "N m": 0.001 }, floor: { N: 0.2, "N m": 0.01 }, reach: 2.4, margin: 0.4,
    },
  };
  // A learned model is always named with its kind.
  const KINDS = {
    paper: { name: "Network", tag: "network", text: "the learned model (network)" },
    linear: { name: "Linear fit", tag: "linear", text: "the learned model (linear)" },
    "linear+network": { name: "Linear + network", tag: "linear + network", text: "the learned model (linear + network)" },
    thesis: { name: "Thesis network", tag: "thesis network", text: "the learned model (thesis network)" },
  };
  const ABOUT = {
    "wrong-parameters": "Hexarotor. Mass, inertia and rotors wrong by 5 to 20%.",
    "unknown-load": "Hexarotor. An extra 0.4 kg, air drag and rotor friction.",
    "quadrotor-battery": "Quadrotor. The thrust falls as the battery drains.",
    "MG-1": "Hexarotor. Smaller errors, those of the paper (MG-1).",
  };
  const TESTS = {
    free: "All start together with the same commands. After 2 s the picture freezes.",
    short: "At every horizon the ghosts start again from the real drone.",
    closed: "Each one flies with its own copy of the same autopilot.",
  };
  const size = (w) => Math.hypot(w[0], w[1], w[2]);
  const AXES = [["Force x", "N"], ["Force y", "N"], ["Force z", "N"], ["Torque x", "N m"], ["Torque y", "N m"], ["Torque z", "N m"]];
  const SHOWN = [
    ["Force, magnitude", "N", size, true],
    ...AXES.slice(0, 3).map(([name, unit], i) => [name, unit, (w) => w[i], false]),
    ["Torque, magnitude", "N m", (w) => size(w.slice(3)), true],
    ...AXES.slice(3).map(([name, unit], i) => [name, unit, (w) => w[i + 3], false]),
  ];
  const TABS = ["predict", "wrench", "train"];
  const LAPSE = 20;
  const LEAD = 3; // s flown before the wrench tab is shown: the numbers leave out the first one
  const LEAST = 0.01; // cm, the smallest position error drawn

  // ---------- experiments and their models ----------
  const { noiseOf } = Lab;
  const shipped = (setup) => Lab.shipped(DATA.models, setup);
  const experiments = DATA.experiments.map((e) => ({ ...e, about: ABOUT[e.id], models: shipped(e.setup) }));
  const has = (set) => Object.keys(set).length > 0;

  const config = {
    tab: "predict", experiment: experiments[0], kind: "paper", test: "free", horizon: 0.5,
    maneuver: { predict: "circle", wrench: "hover" }, charge: 0.7, noisy: false,
  };
  let run, trainer = null;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const still = reduced.matches || query.has("paused"); // start at the end of a free run, paused
  let playing = !still, budget = 0, previous = null, lastText = 0, lastChart = 0, dirty = true;

  const platform = () => config.experiment.setup.platform;
  const battery = () => !!config.experiment.setup.effects?.battery;
  const wrenchTab = () => config.tab === "wrench";
  function setup() {
    const own = structuredClone(config.experiment.setup);
    if (battery()) own.effects.battery = config.charge;
    return own;
  }
  // With noisy sensors, the models trained with them. The switch needs both kinds.
  const noisy = () => {
    const [clean, withNoise] = config.experiment.models;
    return wrenchTab() && has(withNoise) && (config.noisy || !has(clean));
  };
  function trained() {
    const [clean, withNoise] = config.experiment.models;
    return noisy() || !has(clean) ? withNoise : clean;
  }
  const kind = () => (trained()[config.kind] ? config.kind : Object.keys(KINDS).find((k) => trained()[k]));
  const colourVar = (name) => (name === "linear" ? "--linear" : "--learned");

  // ---------- small helpers, shared with train.js ----------
  function node(tag, text, attrs = {}) {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    Object.assign(n, attrs);
    return n;
  }
  const bold = (text) => ({ b: text });
  // Text with parts in bold: strings and {b: string}.
  const write = (box, parts) => box.replaceChildren(...parts.map((p) => (typeof p === "string" ? document.createTextNode(p) : node("b", p.b))));
  function fillTable(id, head, rows) {
    const line = (cells, tag) => {
      const tr = node("tr");
      for (const c of cells) {
        const cell = node(tag);
        cell.append(c);
        tr.append(cell);
      }
      return tr;
    };
    $(id).replaceChildren(line(head, "th"), ...rows.map((r) => line(r, "td")));
  }
  // Models scored on the same test flights have the same numbers for the physics.
  const sameFlights = (a, b) => ["linear", "angular"].every((q) => a.metrics.free.physics[q].every((v, i) => Math.abs(v - b.metrics.free.physics[q][i]) <= 0.01 * v + 1e-9));

  // ---------- scene ----------
  const scene = LabScene.create($("stage"), { platform: platform(), simple: query.has("simple"), gapPanel: false, wrenchPanel: false });
  // The scene is a sunny field in both themes: its colours are those of the light page.
  const COLOUR = { real: "#1b1f24", physics: "#b4500f", learned: "#1a5fc4" };
  function setDrones() {
    scene.setPlatform(platform());
    scene.setDrones([
      { key: "real", label: "Real drone", color: COLOUR.real, ghost: false },
      { key: "physics", label: "Physics model", color: COLOUR.physics, ghost: true },
      { key: "learned", label: `Learned (${KINDS[kind()].tag})`, color: COLOUR.learned, ghost: true },
    ]);
    $("stage").setAttribute("aria-label", wrenchTab()
      ? `The real ${platform()}, with the applied push and its two estimates drawn as arrows`
      : `The real ${platform()}, solid, with the predictions of the models drawn as translucent ghosts`);
  }

  let realTrail = [];
  function drawScene() {
    const screen = SCREEN[platform()];
    const state = (x, rotors) => ({ pos: x.slice(0, 3), quat: x.slice(6, 10), rotors });
    scene.setState("real", state(run.real.state, screen.rotors(platform() === "quadrotor" ? run.real.speeds : run.real.thrust)));
    scene.setTrail("real", wrenchTab() ? [] : realTrail.map((p) => p.slice(1)));
    for (const key of ["physics", "learned"]) {
      const ghost = run.ghosts.find((g) => g.key === key);
      scene.setVisible(key, !!ghost);
      if (!ghost) continue;
      scene.setState(key, state(ghost.state, screen.ghostRotors(ghost.command)));
      scene.setTrail(key, ghost.trail);
    }
    const arrow = (w, name) => (w ? { force: w.slice(0, 3), torque: w.slice(3, 6), name } : null);
    scene.setWrench("real", wrenchTab() ? arrow(run.wrench, "Push") : null);
    scene.setWrench("physics", arrow(run.estimates.physics, "MO"));
    scene.setWrench("learned", arrow(run.estimates.learned, "NeMO"));
    scene.setGapLabels(run.test === "free" && !!run.stopped);
    scene.render(run.t);
    dirty = false;
  }

  // ---------- the running test ----------
  function step() {
    run.step();
    // The time-lapse stops at the lowest charge of the training flights.
    if (run.real.drainRate > 1 && run.real.soc <= DATA.charges[0]) run.real.drainRate = 0;
    if (run.k % 8 !== 0 && !run.stopped) return;
    realTrail.push([run.t, ...run.real.state.slice(0, 3)]);
    while (run.test !== "free" && realTrail[0][0] < run.t - 1.6) realTrail.shift();
  }
  function restart() {
    const { params, gains, altitude, maneuvers } = DATA[platform()];
    const set = trained(), chosen = kind(), test = wrenchTab() ? "wrench" : config.test;
    const lapse = battery() && $("lapse").checked && (test === "closed" || test === "wrench");
    const options = {
      params, gains, altitude, axes: maneuvers[config.maneuver[config.tab]], setup: setup(), test, horizon: config.horizon,
      models: { learned: set[chosen], linear: chosen === "linear" ? null : set.linear },
      drain: lapse ? LAPSE : 1,
      gain: noisy() ? DATA.gains.noisy : DATA.gains.clean,
      noise: noisy() ? { ...DATA.noise, seed: 1 } : null,
    };
    run = Lab.createRun(options);
    realTrail = [[0, ...run.real.state.slice(0, 3)]];
    budget = 0;
    scene.setView(!wrenchTab() && $("side").checked ? "side" : "overlay");
    if (test === "free") {
      const { reach, margin } = SCREEN[platform()];
      const paths = Lab.preview({ ...options, models: { learned: set[chosen] } });
      const near = (path) => path.filter((p, i) => Math.hypot(...p.map((v, k) => v - paths.real[Math.min(i, paths.real.length - 1)][k])) < reach);
      scene.frame([...paths.real, ...near(paths.physics), ...near(paths.learned)], margin);
    } else scene.frame(null);
    // Fly a moment before showing, so that the first picture already compares something.
    const lead = { short: Math.max(1.5, 3 * config.horizon), closed: 1, free: playing ? 0 : run.duration, wrench: LEAD }[test];
    for (let i = 0; i < Math.round(lead / run.dt); i++) step();
    refresh();
  }
  function advance(seconds) {
    budget += seconds;
    while (budget >= run.dt && !run.stopped) {
      step();
      budget -= run.dt;
    }
  }
  function refresh() {
    drawScene();
    drawText();
    drawCharts();
  }

  // ---------- numbers and sentences ----------
  const newtons = (v) => (v === null || !Number.isFinite(v) ? "—" : v < 0.005 ? "0.00 N" : `${v.toFixed(v < 9.995 ? 2 : 1)} N`);

  function drawText() {
    drawBattery();
    const learned = KINDS[kind()], cells = {};
    if (wrenchTab()) {
      const errors = run.errors();
      for (const key of ["physics", "learned"]) {
        const e = errors[key];
        cells[key] = [newtons(e.force), e.torque === null ? "" : `and ${e.torque.toFixed(e.torque < 0.0995 ? 3 : 2)} N m of torque`];
      }
      $("who-physics").textContent = "Error of MO, with the physics model";
      $("who-learned").textContent = `Error of NeMO, with the learned model (${learned.tag})`;
      $("baseline").textContent = errors.linear ? `NeMO with the linear fit: ${newtons(errors.linear.force)}` : "";
      write($("verdict"), pushNow());
    } else {
      const numbers = run.numbers();
      const when = { free: "", short: `, after ${config.horizon} s`, closed: ", mean of 4 s" }[config.test];
      for (const key of ["physics", "learned"]) {
        const n = numbers[key];
        cells[key] = [n ? Lab.length(n.dist) : "—", n ? `and ${n.angle < 0.005 ? "0.00" : n.angle.toFixed(n.angle < 10 ? 2 : 0)}° off${when}` : ""];
      }
      $("who-physics").textContent = "Physics model";
      $("who-learned").textContent = `Learned model (${learned.tag})`;
      $("baseline").textContent = numbers.linear ? `Learned model (linear): ${Lab.length(numbers.linear.dist)}` : "";
      write($("verdict"), Lab.verdict({ test: config.test, horizon: config.horizon, numbers, name: learned.text, seconds: run.t }));
    }
    for (const key of ["physics", "learned"]) {
      $("num-" + key).textContent = cells[key][0];
      $("num-" + key).classList.toggle("long", cells[key][0].length > 9);
      $("sub-" + key).textContent = cells[key][1] || "\u00a0";
    }
    $("baseline").hidden = !$("baseline").textContent;
    $("box-learned").style.borderTopStyle = kind() === "linear" ? "dashed" : "solid";
    $("clock").textContent = run.stopped?.why === "done" ? `Frozen after ${run.t.toFixed(1)} s` : `${run.t.toFixed(1)} s`;
    const fell = run.stopped?.why === "ground";
    $("banner").hidden = !fell;
    if (fell) $("banner").textContent = `The real drone reached the ground at ${run.stopped.t.toFixed(1)} s. Press Run again.`;
    $("play").disabled = !!run.stopped;
  }

  // What the two observers say at this instant.
  function pushNow() {
    const { physics, learned } = run.estimates, now = run.wrench;
    if (!physics) return ["…"];
    const off = (e) => size(e.map((v, i) => v - now[i]));
    if (size(now) === 0) {
      return ["Nobody is pushing. MO reports ", bold(newtons(size(physics))), ", NeMO ", bold(newtons(size(learned))), "."];
    }
    return ["A push of ", bold(newtons(size(now))), " on the real drone. MO is off by ", bold(newtons(off(physics))), ", NeMO by ", bold(newtons(off(learned))), "."];
  }

  function drawBattery() {
    $("battery").hidden = !battery();
    if (!battery()) return;
    const closed = run.test === "closed", percent = Math.round(config.charge * 100);
    $("charge").value = percent;
    $("chargeValue").textContent = `${percent}%`;
    $("gauge").textContent = `Now ${(100 * run.real.soc).toFixed(1)}%, ${run.real.voltage.toFixed(2)} V, ${run.real.power.toFixed(0)} W.`
      + (run.real.drainRate === 0 ? ` Held at ${Math.round(100 * DATA.charges[0])}%, the lowest charge of the training flights.` : "");
    $("lapseBox").hidden = !(closed || wrenchTab());
    const note = $("powerNote");
    note.hidden = !(closed && run.commands.length);
    if (note.hidden) return;
    const average = (key) => `${(100 * run.commands.reduce((s, c) => s + c[key], 0) / run.commands.length).toFixed(1)}%`;
    note.textContent = `Motor command, mean of the last second: real drone ${average("real")}, physics model ${average("physics")}, ${KINDS[kind()].text} ${average("learned")}. As the voltage falls, the real drone needs more to fly the same path.`;
  }

  // A push moves the real mass, and the observer reads the motion with the mass of the model. The
  // learned part cannot correct this: it is trained on flights without pushes. The MO does not read
  // the same share: its wrong rotors change the estimate too, as soon as the autopilot answers.
  function drawMassNote() {
    const { params } = DATA[platform()], { errors = {}, effects = {} } = setup();
    const real = params.mass + (effects.payload || 0), believed = params.mass * (1 + (errors.mass || 0));
    const off = 100 * (believed / real - 1);
    $("massNote").hidden = Math.abs(off) < 1;
    $("massNote").textContent = `A limit of NeMO: with this setup it reads ${Math.abs(off) < 9.95 ? Math.abs(off).toFixed(1) : Math.abs(off).toFixed(0)}% ${off < 0 ? "less" : "more"} force than the push has. The model believes ${believed.toFixed(2)} kg, the drone weighs ${real.toFixed(2)} kg. The learned part never sees a push, so it cannot correct this. The true mass would.`
      + (effects.payload > 0 ? ` The weight of the load, ${(9.81 * effects.payload).toFixed(1)} N, is a real force: MO reports it too, NeMO has learned it as part of the drone.` : "");
  }

  function drawFacts() {
    const { wrong, missing } = Lab.facts(DATA[platform()].params, setup());
    $("factsTitle").textContent = wrong.length && missing.length ? "What separates the model from the real drone"
      : wrong.length ? "What the physics model has wrong" : missing.length ? "What the physics model does not know" : "The physics model is exact";
    $("facts").replaceChildren(...[...wrong, ...missing].map((fact) => node("li", fact)));
  }

  // ---------- charts ----------
  // Position error of the physics, the network, the linear fit and the chosen model.
  function drawErrorChart(force) {
    const box = $("plot-error"), set = trained(), base = set[kind()];
    const position = (m) => m.metrics?.free?.model?.position;
    const signature = `${base.hash} ${box.clientWidth}`;
    if (!force && box.drawn === signature) return;
    box.drawn = signature;
    const usable = position(base);
    $("detail-error").hidden = !usable;
    if (!usable) {
      $("title-error").textContent = "Compare";
      $("note-error").textContent = "This model has no position errors: it was scored before they were measured.";
      return box.replaceChildren();
    }
    const kinds = ["paper", "linear", kind()].filter((k, i, all) => set[k] && all.indexOf(k) === i && position(set[k]) && sameFlights(set[k], base));
    const { horizons, free } = base.metrics, last = horizons.length - 1;
    const series = [
      { name: "Physics", color: "--physics", values: free.physics.position },
      ...kinds.map((k) => ({ name: KINDS[k].name, color: colourVar(k), dash: k === "linear", values: position(set[k]), kind: k })),
    ].map((s) => ({ ...s, values: s.values.map((v) => 100 * v) }));
    const said = series.map((s) => `${s.kind ? `the ${KINDS[s.kind].name.toLowerCase()}` : "the physics"} ${Lab.length(s.values[last] / 100)}`);
    $("title-error").textContent = `Compare. Position error after ${horizons[last]} s: ${said.join(", ")}`;
    $("note-error").textContent = `RMS over 8 test flights never used for training.${noiseOf(base) ? " Trained with sensor noise: predictions start from a noisy state." : ""}`;
    Charts.errorChart(box, { horizons, series, unit: "cm", least: LEAST });
    fillTable("table-error", ["Position error [cm]", ...horizons.map((h) => `${h} s`)],
      series.map((s) => [s.name, ...s.values.map((v) => (v < LEAST ? `< ${LEAST}` : Charts.sig(v)))]));
  }

  function drawGapChart() {
    const free = run.test === "free", chosen = kind();
    $("note-gap").textContent = free ? "From the same start, with the same commands."
      : run.test === "short" ? "It returns to zero whenever the ghosts start again from the real drone." : "Each one corrects its own path.";
    const series = [
      { field: "physics", name: "Physics", color: "--physics" },
      { field: "learned", name: KINDS[chosen].name, color: colourVar(chosen), dash: chosen === "linear" },
    ];
    if (chosen !== "linear" && trained().linear) series.push({ field: "linear", name: KINDS.linear.name, color: "--linear", dash: true });
    Charts.timeChart($("plot-gap"), {
      points: run.gaps, series, unit: "m", window: free ? run.duration : 8, now: free ? run.duration : run.t, floor: 0.1, positive: true,
      label: "Distance of each prediction from the real drone over time, metres",
    });
  }

  function drawForceChart() {
    const [name, unit, pick, positive] = SHOWN[Number($("shown").value)];
    $("title-force").textContent = `${unit === "N" ? "External force" : "External torque"}: applied and estimated`;
    const points = run.history.map((h) => ({ t: h.t, truth: pick(h.true), physics: pick(h.physics), learned: pick(h.learned) }));
    Charts.timeChart($("plot-force"), {
      points, unit, positive, window: 8, now: run.t, digits: 2, floor: unit === "N" ? 1 : 0.05, label: `${name}, applied and estimated, over time, ${unit}`,
      series: [
        { field: "truth", name: "Push", color: "--real", width: 3 },
        { field: "physics", name: "MO", color: "--physics" },
        { field: "learned", name: "NeMO", color: colourVar(kind()), dash: kind() === "linear" },
      ],
    });
  }

  // Errors of the observers on the test flights, next to the ones of this run.
  function drawFlights() {
    const set = trained(), base = set[kind()], scores = (m) => m.metrics?.observer;
    const kinds = ["paper", "linear", kind()].filter((k, i, all) => set[k] && all.indexOf(k) === i && scores(set[k]));
    $("table-flights").replaceChildren();
    if (!scores(base)) {
      $("title-flights").textContent = "On the test flights";
      $("note-flights").textContent = "The observer was not measured with this model.";
      return;
    }
    const row = (name, who, m) => [name, ...["free", "wrench"].map((split) => newtons(scores(m)[split][who].force)), ...["free", "wrench"].map((split) => Charts.short(scores(m)[split][who].torque))];
    const force = (who) => newtons(scores(base).wrench[who].force);
    $("title-flights").textContent = `On the test flights, with pushes: MO is off by ${force("physics")}, NeMO by ${force("model")}`;
    const { gain, gain_physics: ofMo } = scores(base);
    $("note-flights").textContent = `RMS error of the estimate over 8 flights without pushes and 8 with them, first second left out. ${ofMo ? `Gains: MO ${ofMo}/s, NeMO ${gain}/s.` : `Gain ${gain}/s.`}`;
    fillTable("table-flights", ["Observer", "Force, no push", "Force, with push", "Torque, no push [N m]", "Torque, with push [N m]"],
      [row("MO, physics", "physics", base), ...kinds.map((k) => row(`NeMO, ${KINDS[k].tag}`, "model", set[k]))]);
  }

  function drawMissingChart() {
    const axis = Number($("axis").value), [name, unit] = AXES[axis], chosen = kind();
    const points = run.history.map((h) => ({ t: h.t, truth: h.true[axis], learned: h.learned ? h.learned[axis] : NaN }));
    const rms = (f) => Math.sqrt(points.reduce((s, p) => s + f(p) ** 2, 0) / Math.max(points.length, 1));
    const missing = rms((p) => p.truth);
    let title = `${name}: the physics model is missing almost nothing`;
    if (missing >= SCREEN[platform()].quiet[unit]) {
      const left = rms((p) => p.truth - p.learned) / missing;
      title = left > 1 ? `${name}: ${KINDS[chosen].text} adds more error than it removes`
        : `${name}, on this flight: ${KINDS[chosen].text} leaves ${left < 0.01 ? "under 1" : Math.round(100 * left)}% of the missing ${unit === "N" ? "force" : "torque"} unexplained`;
    }
    $("title-missing").textContent = title;
    Charts.timeChart($("plot-missing"), {
      points, unit, window: run.test === "free" ? run.duration : 8, now: run.test === "free" ? run.duration : run.t, floor: SCREEN[platform()].floor[unit],
      series: [{ field: "truth", name: "True", color: "--real", width: 3 }, { field: "learned", name: "Learned", color: colourVar(chosen), dash: chosen === "linear" }],
    });
  }
  // Quadrotor only: the error of the thrust at rest, against the distance from the hover command.
  function drawHoverChart() {
    $("hoverBox").hidden = platform() !== "quadrotor";
    if ($("hoverBox").hidden) return;
    const residual = Hexa.residualFunction(trained()[kind()]);
    const offsets = Array.from({ length: 51 }, (_, i) => (i - 25) / 100);
    const sweep = (soc) => Quad.hoverSweep(DATA.quadrotor.params, setup(), soc, residual, offsets);
    const full = sweep(1), now = battery() ? sweep(config.charge) : full;
    const percent = Math.round(config.charge * 100), drained = battery() && percent < 100;
    const series = [{ name: battery() ? "Physics, full" : "Physics", color: "--physics", values: full.map((r) => r.physics) }];
    if (drained) series.push({ name: `Physics, ${percent}%`, color: "--physics", dash: true, values: now.map((r) => r.physics) });
    series.push({ name: drained ? `Learned, ${percent}%` : "Learned", color: colourVar(kind()), values: now.map((r) => r.learned) });
    const at = offsets.indexOf(0), far = offsets.length - 1;
    const average = (f) => now.reduce((t, r) => t + f(r), 0) / now.length;
    const winner = Lab.compare(average((r) => r.physics), average((r) => r.learned));
    $("title-hover").textContent = `${battery() ? `At ${percent}% charge the` : "The"} physics model is off by ${newtons(now[at].physics)} at the hover command and ${newtons(now[far].physics)} at +25 points; `
      + `${KINDS[kind()].text} is ${{ learned: "closer", physics: "worse", tie: "about even" }[winner]} on average over this range`;
    Charts.lineChart($("plot-hover"), { xs: offsets.map((v) => Math.round(v * 100)), series, unit: "N", xLabel: "Motor command minus hover command (percentage points)" });
  }
  function drawCharts(force) {
    if (config.tab === "train") return;
    if (wrenchTab()) {
      drawForceChart();
      if (force) {
        drawFlights();
        drawMassNote();
      }
      return;
    }
    drawErrorChart(force);
    drawGapChart();
    if (!$("more").open) return;
    drawMissingChart();
    if (force) drawHoverChart();
  }

  // ---------- controls ----------
  function drawCards() {
    $("experiments").replaceChildren(...experiments.map((e) => {
      const label = node("label"), input = node("input", undefined, { type: "radio", name: "experiment", value: e.id, checked: e === config.experiment });
      input.onchange = () => { config.experiment = e; apply(); };
      const box = node("span");
      box.append(node("b", e.name), e.about);
      label.append(input, box);
      return label;
    }));
  }

  // Something that changes the run: start again, and redraw what depends on it.
  function apply() {
    if (config.tab === "train") return;
    const set = trained();
    $("model").replaceChildren(...Object.keys(KINDS).filter((k) => set[k]).map((k) => node("option", KINDS[k].name, { value: k })));
    $("model").value = kind();
    for (const input of document.getElementsByName("experiment")) input.checked = input.value === config.experiment.id;
    for (const input of document.getElementsByName("maneuver")) input.checked = input.value === config.maneuver[config.tab];
    const [clean, withNoise] = config.experiment.models;
    $("noisy").checked = noisy();
    $("noisy").disabled = !(has(clean) && has(withNoise));
    $("noisy").title = has(withNoise) ? "" : "No model was trained with sensor noise for this setup";
    $("noiseNote").hidden = !noisy();
    // The stored error counts only if the model was scored with the gain that the page uses.
    const { physics: ofMo, learned: ofNemo } = DATA.gains.noisy, scored = trained()[kind()].metrics?.observer;
    const nemo = scored?.gain === ofNemo && scored.wrench?.model.force, push = config.experiment.push;
    let note = `The sensors are noisy, so the observers filter more: MO ${ofMo}/s and NeMO ${ofNemo}/s, chosen on validation flights (${DATA.gains.clean}/s without noise). `
      + `At ${ofNemo}/s the reading needs about ${+(3 / ofNemo).toFixed(2)} s to settle after a sudden push.`;
    if (nemo && push) {
      note += ` On the test flights with pushes NeMO is off by ${newtons(nemo)}, `
        + (nemo < push ? `less than an observer that always says zero (${newtons(push)}).`
          : `and does not beat an observer that always says zero (${newtons(push)}).`);
    }
    $("noiseNote").textContent = note;
    // The training flights have this maneuver too, at 70% of its size.
    $("beyond").hidden = config.maneuver[config.tab] !== "aggressive";
    $("testText").textContent = TESTS[config.test];
    $("horizonField").hidden = wrenchTab() || config.test !== "short";
    $("restart").textContent = wrenchTab() ? "Restart" : "Run again";
    drawFacts();
    setDrones();
    restart();
    drawCharts(true);
  }

  function showTab(name, focus) {
    config.tab = name;
    for (const t of TABS) {
      const tab = $("tab-" + t);
      tab.setAttribute("aria-selected", String(t === name));
      tab.tabIndex = t === name ? 0 : -1;
      if (focus && t === name) tab.focus();
    }
    $("live").hidden = name === "train";
    $("lab").hidden = name !== "train";
    if (name === "train") {
      trainer ??= Trainer.create(app);
      return trainer.open();
    }
    $("live").setAttribute("aria-labelledby", "tab-" + name);
    document.querySelector(".hero").classList.toggle("pushed", wrenchTab());
    for (const n of $("live").querySelectorAll("[data-tab]")) n.hidden = n.dataset.tab !== name;
    scene.resize();
    apply();
  }

  function setPlaying(value) {
    playing = value;
    previous = null;
    $("play").textContent = value ? "Pause" : "Play";
  }

  // What train.js needs. addMine puts a setup of the reader, with its models, among the cards.
  const app = {
    $, node, fillTable, KINDS, colourVar, sameFlights, noiseOf, shipped, experiments, newtons,
    get chosen() { return config.experiment; },
    addMine(own) {
      const mine = { id: "mine", name: "Mine", about: `${SCREEN[own.setup.platform].name}. Your setup.`, ...own };
      const at = experiments.findIndex((e) => e.id === "mine");
      if (at < 0) experiments.push(mine);
      else {
        if (config.experiment === experiments[at]) config.experiment = mine;
        experiments[at] = mine;
      }
      drawCards();
      return mine;
    },
    show(experiment, chosen, tab) {
      Object.assign(config, { experiment, kind: chosen, noisy: !has(experiment.models[0]) });
      if (tab === "predict") config.test = "free";
      for (const input of document.getElementsByName("mode")) input.checked = input.value === config.test;
      setPlaying(!still);
      showTab(tab, true);
      $("simulator").scrollIntoView();
    },
  };

  // ---------- wiring ----------
  AXES.forEach(([name], i) => $("axis").append(node("option", name, { value: i })));
  $("axis").value = "2";
  SHOWN.forEach(([name], i) => $("shown").append(node("option", name, { value: i })));
  $("noisy-gains").textContent = `${DATA.gains.noisy.physics}/s for MO, ${DATA.gains.noisy.learned}/s for NeMO`;
  $("charge").min = Math.round(100 * DATA.charges[0]);
  $("charge").max = Math.round(100 * DATA.charges[1]);

  TABS.forEach((name, i) => {
    $("tab-" + name).onclick = () => { if (config.tab !== name) showTab(name); };
    $("tab-" + name).onkeydown = (e) => {
      const to = { ArrowRight: i + 1, ArrowLeft: i + TABS.length - 1, Home: 0, End: TABS.length - 1 }[e.key];
      if (to === undefined) return;
      e.preventDefault();
      showTab(TABS[to % TABS.length], true);
    };
  });
  for (const input of document.getElementsByName("maneuver")) input.onchange = () => { config.maneuver[config.tab] = input.value; apply(); };
  for (const input of document.getElementsByName("mode")) input.onchange = () => { config.test = input.value; apply(); };
  for (const input of document.getElementsByName("horizon")) input.onchange = () => { config.horizon = Number(input.value); apply(); };
  $("model").onchange = () => { config.kind = $("model").value; apply(); };
  $("noisy").onchange = () => { config.noisy = $("noisy").checked; apply(); };
  let sliding = null;
  $("charge").oninput = () => {
    config.charge = Number($("charge").value) / 100;
    $("chargeValue").textContent = `${$("charge").value}%`;
    clearTimeout(sliding);
    sliding = setTimeout(apply, 150);
  };
  $("lapse").onchange = apply;
  $("play").onclick = () => setPlaying(!playing);
  $("restart").onclick = () => { setPlaying(true); restart(); };
  $("push").onclick = () => {
    run.pushNow();
    if (!playing) setPlaying(true);
    drawText();
  };
  $("side").onchange = () => { scene.setView($("side").checked ? "side" : "overlay"); drawScene(); };
  $("shown").onchange = drawForceChart;
  $("axis").onchange = drawMissingChart;
  $("more").ontoggle = () => { if ($("more").open) { drawMissingChart(); drawHoverChart(); } };
  new ResizeObserver(() => { scene.resize(); if (run && !$("live").hidden) drawScene(); }).observe($("stage"));
  addEventListener("resize", () => { if (run) drawCharts(true); trainer?.resize(); });

  // Links: ?tab=, ?experiment=, ?maneuver=, ?mode=, ?horizon=, ?model=, ?charge=, ?view=side. The
  // names of the previous page still work: ?drone=quadrotor, ?preset=, ?mode=same or own.
  {
    const wanted = (name, among) => (among.includes(query.get(name)) ? query.get(name) : null);
    const id = query.get("experiment") || (query.get("drone") === "quadrotor" ? "quadrotor-battery" : query.get("preset"));
    const start = DATA.starts.find((s) => s.id === id);
    config.experiment = experiments.find((e) => e.id === id)
      || (start && has(shipped(start.setup)[0]) && app.addMine({ setup: start.setup, name: start.name, models: shipped(start.setup) })) || experiments[0];
    config.kind = wanted("model", Object.keys(KINDS)) || config.kind;
    config.test = { same: "free", own: "closed" }[query.get("mode")] || wanted("mode", Object.keys(TESTS)) || config.test;
    config.horizon = Number(wanted("horizon", ["0.1", "0.5", "1", "2"])) || config.horizon;
    const { maneuver, charge } = Object.fromEntries(query);
    if (maneuver in DATA.hexarotor.maneuvers) config.maneuver = { predict: maneuver, wrench: maneuver };
    const [least, most] = DATA.charges;
    if (Number(charge)) config.charge = Math.min(Math.max(Number(charge) / 100, least), most);
    $("side").checked = query.get("view") === "side";
    for (const input of document.getElementsByName("mode")) input.checked = input.value === config.test;
    for (const input of document.getElementsByName("horizon")) input.checked = Number(input.value) === config.horizon;
    drawCards();
    setPlaying(playing);
    showTab(wanted("tab", TABS) || "predict");
  }

  // Nothing moves, and nothing is computed, while the simulator is off the screen. A free run waits
  // for the reader: it starts when the stage is in view.
  let onScreen = false;
  new IntersectionObserver(([entry]) => { onScreen = entry.isIntersecting; previous = null; }, { threshold: 0.35 }).observe($("stage"));

  function frame(now) {
    requestAnimationFrame(frame);
    if (!onScreen) return;
    const elapsed = previous === null ? 0 : Math.min((now - previous) / 1000, 0.05);
    previous = now;
    const moving = playing && !run.stopped;
    if (moving) advance(elapsed);
    if (moving && run.stopped) return refresh();
    if (moving || dirty) drawScene();
    if (moving && now - lastText > 300) { drawText(); lastText = now; }
    if (moving && now - lastChart > 200) { drawCharts(); lastChart = now; }
  }
  requestAnimationFrame(frame);

  // Deterministic stepping for the checks and for recordings.
  window.demo = {
    run: (s) => { advance(s); refresh(); },
    get flight() { return run; },
    get scene() { return scene; },
    get trainer() { return trainer; },
    get config() { return config; },
  };
})();
