// The page: controls, the running test, the 3D scene, the charts, training and experiments.
// Data never goes through innerHTML.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const query = new URLSearchParams(location.search);
  const PRESETS = { hexarotor: DATA.presets, quadrotor: DATA.quadrotor.presets };
  const DEFAULT_PRESET = { hexarotor: "MG-1", quadrotor: "battery" };
  // What differs on screen between the platforms. `quiet` is a missing wrench too small to matter.
  const SCREEN = {
    hexarotor: {
      stage: "The real hexarotor, solid, with the predictions of the models drawn as translucent ghosts",
      rotors: (thrust) => thrust.map((t) => Math.sqrt(Math.max(t, 0) / DATA.hexarotor.params.c_f)),
      ghostRotors: (u) => u.map((t) => Math.sqrt(Math.max(t, 0) / DATA.hexarotor.params.c_f)),
      quiet: { N: 0.05, "N m": 0.01 }, floor: { N: 0.5, "N m": 0.1 },
    },
    quadrotor: {
      stage: "The real quadrotor, solid, with the predictions of the models drawn as translucent ghosts",
      // Visual only: 800 rad/s at full speed, in the motor order of the scene.
      rotors: (speeds) => [2, 1, 3, 0].map((i) => 800 * Math.max(speeds[i], 0)),
      ghostRotors: (u) => [2, 1, 3, 0].map((i) => 800 * Math.max(u[i], 0)),
      quiet: { N: 0.02, "N m": 0.001 }, floor: { N: 0.2, "N m": 0.01 },
    },
  };
  const LAPSE = 20;
  const NAMES = { linear: "the linear residual", "linear+network": "the linear + network model", paper: "the paper network", thesis: "the thesis network" };
  const LABELS = { linear: "Linear residual", "linear+network": "Linear + network", paper: "Paper architecture", thesis: "Thesis weights" };
  const TESTS = {
    short: ["Can the model predict the next moment?", "Every horizon the ghosts restart from the real state. The commands come from the autopilot flying the real drone; the ghosts receive the same ones."],
    free: ["Small errors add up. Expect every model to drift.", "The ghosts start with the real drone and are never corrected. The commands come from the autopilot flying the real drone."],
    closed: ["How does each one behave when it can correct itself?", "The real drone and each ghost have their own copy of the same autopilot, which computes their own commands."],
  };
  const AXES = [["Force x", "N"], ["Force y", "N"], ["Force z", "N"], ["Torque x", "N m"], ["Torque y", "N m"], ["Torque z", "N m"]];
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");

  const startPlatform = query.get("drone") === "quadrotor" ? "quadrotor" : "hexarotor";
  const wantedPreset = query.get("preset");
  const config = {
    platform: startPlatform,
    setup: structuredClone(PRESETS[startPlatform][PRESETS[startPlatform][wantedPreset] ? wantedPreset : DEFAULT_PRESET[startPlatform]]),
    test: "short", horizon: 0.5, maneuver: "circle", model: null, anyway: false,
    charge: Math.min(Math.max(Number(query.get("charge")) || 70, 5), 100) / 100,
  };
  if (config.setup.effects.battery) config.setup.effects.battery = config.charge;
  const kept = {}; // the setup and model of the platform not shown
  const data = () => DATA[config.platform];
  const platform = () => Lab.PLATFORMS[config.platform];
  const presets = () => PRESETS[config.platform];
  let run, playing = !reduced.matches && !query.has("paused");
  let budget = 0, previous = null, lastText = 0, lastChart = 0;
  const server = { lab: false, runs: [], fetched: new Map(), job: null, error: "" };

  // ---------- models ----------
  const allModels = () => [...server.fetched.values(), ...DATA.models];
  const findModel = (key, name) => allModels().find((m) => m.model === name && Lab.modelKey(m.setup) === key);
  const currentKey = () => Lab.modelKey(config.setup);
  const training = () => server.job && server.job.key === currentKey() && server.job.model === config.model;

  // {state: "ready" | "anyway" | "missing" | "training", model: exported dict or null}
  function modelState() {
    if (training()) return { state: "training", model: null };
    const exact = findModel(currentKey(), config.model);
    if (exact) return { state: "ready", model: exact };
    const other = config.anyway && otherModel();
    return other ? { state: "anyway", model: other } : { state: "missing", model: null };
  }
  function otherModel() {
    const same = allModels().filter((m) => m.model === config.model && m.setup.platform === config.platform);
    const usual = Lab.modelKey(presets()[DEFAULT_PRESET[config.platform]]);
    return same.find((m) => Lab.modelKey(m.setup) === usual) || same[0];
  }
  function defaultModel() {
    const key = currentKey();
    return ["linear+network", "thesis", "linear", "paper"].find((m) => findModel(key, m)) || "linear";
  }

  // ---------- scene ----------
  const scene = LabScene.create($("stage"), { platform: config.platform, view: "overlay", simple: query.has("simple"), gapPanel: false });
  // The scene is a sunny field in both themes: its colours are those of the light page.
  const COLOUR = { real: "#1b1f24", physics: "#b4500f", learned: "#1a5fc4" };
  const learnedLabel = () => "Physics + " + { linear: "linear residual", "linear+network": "linear + network", paper: "paper network", thesis: "thesis network" }[config.model];
  function setDrones() {
    scene.setDrones([
      { key: "real", label: "Real drone", color: COLOUR.real, ghost: false },
      { key: "physics", label: "Physics model", color: COLOUR.physics, ghost: true },
      { key: "learned", label: learnedLabel(), color: COLOUR.learned, ghost: true },
    ]);
  }

  let realTrail = [];
  function drawScene() {
    const screen = SCREEN[config.platform];
    const state = (x, rotors) => ({ pos: x.slice(0, 3), quat: x.slice(6, 10), rotors });
    const actuators = config.platform === "quadrotor" ? run.real.speeds : run.real.thrust;
    scene.setState("real", state(run.real.state, screen.rotors(actuators)));
    scene.setTrail("real", realTrail.map((p) => p.slice(1)));
    for (const key of ["physics", "learned"]) {
      const ghost = run.ghosts.find((g) => g.key === key);
      scene.setVisible(key, !!ghost);
      if (!ghost) continue;
      scene.setState(key, state(ghost.state, screen.ghostRotors(ghost.command)));
      scene.setTrail(key, ghost.trail);
    }
    const arrows = $("wrench").checked || run.pushing(1);
    const wrench = (w) => (w ? { force: w.slice(0, 3), torque: w.slice(3, 6) } : null);
    scene.setWrench("real", arrows && run.pushing(1) ? wrench(run.wrench) : null);
    scene.setWrench("physics", arrows ? wrench(run.estimates.physics) : null);
    scene.setWrench("learned", arrows ? wrench(run.estimates.learned) : null);
    scene.render(run.t);
  }

  // ---------- the running test ----------
  function step() {
    run.step();
    if (run.k % 8 === 0) {
      realTrail.push([run.t, ...run.real.state.slice(0, 3)]);
      while (realTrail[0][0] < run.t - 1.6) realTrail.shift();
    }
  }
  function restart() {
    const { model } = modelState();
    const { params, gains, altitude, maneuvers } = data();
    run = Lab.createRun({
      params, gains, altitude, axes: maneuvers[config.maneuver], setup: config.setup, model,
      test: config.test, horizon: config.horizon,
      drain: config.test === "closed" && $("lapse").checked ? LAPSE : 1,
    });
    realTrail = [];
    budget = 0;
    // Fly a moment before showing, so that the first screen already compares something.
    const lead = { short: Math.max(1.5, 3 * config.horizon), closed: 1, free: 0 }[config.test];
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

  // ---------- first screen ----------
  function drawText() {
    drawBattery();
    const numbers = run.numbers();
    const { state } = modelState();
    for (const key of ["physics", "learned"]) {
      const n = numbers[key];
      $("num-" + key).textContent = n ? Lab.length(n.dist) : "—";
      $("num-" + key).classList.toggle("long", $("num-" + key).textContent.length > 9);
      $("sub-" + key).textContent = !n ? " "
        : `attitude ${n.angle < 0.005 ? "0.00" : n.angle.toFixed(n.angle < 10 ? 2 : 1)}° · ${config.test === "short" ? `mean of last ${numbers.count}` : config.test === "free" ? "now" : "mean of last 4 s"}`;
    }
    const where = { short: "ends this far from the truth", free: "is now this far from the truth", closed: "stays this far from the real drone" }[config.test];
    $("who-physics").textContent = "Physics model " + where;
    $("who-learned").textContent = state === "missing" ? "No learned model for this setup"
      : state === "training" ? "The learned model is training" : `${learnedLabel()}${state === "anyway" ? " (other setup)" : ""} ${where}`;
    $("box-learned").style.borderColor = config.model === "linear" ? "var(--linear)" : "var(--learned)";
    const parts = Lab.verdict({ test: config.test, horizon: config.horizon, numbers, name: NAMES[config.model], stopped: run.stopped, seconds: run.t });
    $("verdict").replaceChildren(...parts.map((p) => {
      if (typeof p === "string") return document.createTextNode(p);
      const b = document.createElement("b");
      b.textContent = p.b;
      return b;
    }));
    const banner = $("banner");
    banner.hidden = !run.stopped;
    if (run.stopped) {
      const who = run.stopped.ghost === "learned" ? "learned" : "physics";
      banner.textContent = run.stopped.why === "drift"
        ? `Free run stopped at ${run.stopped.t.toFixed(1)} s: the ${who} ghost is ${Lab.DRIFT_LIMIT} m from the real drone. From here on it flies a different flight, and the distance says nothing more about the model. Press Restart.`
        : `The real drone reached the ground at ${run.stopped.t.toFixed(1)} s. Press Restart.`;
    }
    $("pushNote").textContent = run.pushing(1)
      ? `Push! The ghosts are not told about it, so every one of them drifts${$("keep").checked || $("side").checked ? "" : " (they are hidden while arrows are drawn)"}. The thin arrows are estimated from the motion alone.`
      : "The ghosts are not told about a push, so every one of them drifts while it lasts.";
  }

  // ---------- battery ----------
  function drawBattery() {
    const shown = config.platform === "quadrotor";
    $("battery").hidden = !shown;
    if (!shown) return;
    const on = !!config.setup.effects.battery, closed = config.test === "closed";
    $("charge").disabled = !on;
    $("charge").value = Math.round(config.charge * 100);
    $("chargeValue").textContent = `${Math.round(config.charge * 100)}%`;
    $("gauge").textContent = on
      ? `Now: ${(100 * run.real.soc).toFixed(1)}% charge · ${run.real.voltage.toFixed(2)} V · ${run.real.power.toFixed(0)} W`
      : `Battery effect off: ${run.real.voltage.toFixed(2)} V, constant`;
    $("lapseBox").hidden = !(closed && on);
    const note = $("powerNote");
    note.hidden = !closed;
    if (closed && run.commands.length) {
      const average = (key) => `${(100 * run.commands.reduce((s, c) => s + c[key], 0) / run.commands.length).toFixed(1)}%`;
      const learned = run.ghosts.some((g) => g.key === "learned") ? `, ${NAMES[config.model]} ${average("learned")}` : "";
      note.textContent = `Motor command, mean of the last second: real drone ${average("real")}, physics model ${average("physics")}${learned}.`
        + (on ? " As the voltage falls, the real drone has to ask its motors for more to fly the same path." : "");
    }
    const model = modelState().model;
    $("voltageNote").textContent = model && model.inputs.includes("voltage")
      ? "The learned model reads the measured voltage, held at its value when its prediction starts."
      : model ? "This learned model does not read the voltage." : "The physics model knows nothing about the battery.";
  }

  // ---------- charts ----------
  const percentBetter = (physics, model) => {
    const ratio = physics / Math.max(model, 1e-12);
    if (ratio >= 10) return `${ratio >= 1000 ? "over 1000" : Math.round(ratio)} times smaller than physics`;
    if (ratio >= 2) return `${ratio.toFixed(1)} times smaller than physics`;
    const change = Math.round(100 * (1 - model / physics));
    if (change > 2) return `${change}% below physics`;
    return change < -2 ? `${-change}% above physics: worse` : "no better than physics";
  };
  const sameTest = (a, b, metric) => a.every((v, i) => Math.abs(v - b[i]) <= 0.01 * Math.max(v, b[i]) + 1e-9);
  const colourVar = (name) => (name === "linear" ? "--linear" : "--learned");

  function fillTable(id, head, rows) {
    const line = (cells, tag) => {
      const tr = document.createElement("tr");
      for (const c of cells) {
        const cell = document.createElement(tag);
        if (c instanceof Node) cell.append(c);
        else cell.textContent = c;
        tr.append(cell);
      }
      return tr;
    };
    $(id).replaceChildren(line(head, "th"), ...rows.map((r) => line(r, "td")));
  }

  function errorChartData() {
    const metric = $("metric").value;
    const key = currentKey();
    const { state, model } = modelState();
    const selected = state === "ready" ? model : null;
    const linear = findModel(key, "linear");
    const base = selected || linear;
    if (!base || !base.metrics || !base.metrics.free || !base.metrics.free.physics) return null;
    const free = base.metrics.free;
    const series = [{ name: "Physics", color: "--physics", values: free.physics[metric] }];
    let skipped = false;
    for (const m of [linear, selected && selected.model !== "linear" ? selected : null]) {
      if (!m || !m.metrics.free) continue;
      if (!sameTest(m.metrics.free.physics[metric], free.physics[metric], metric)) { skipped = true; continue; }
      series.push({ name: LABELS[m.model], color: colourVar(m.model), values: m.metrics.free.model[metric], id: m.model, dash: m.model === "linear" });
    }
    return { metric, horizons: base.metrics.horizons, series, skipped, base };
  }

  let errorShown = "";
  function drawErrorChart(force) {
    const data = errorChartData();
    const signature = JSON.stringify([data && data.series, $("plot-error").clientWidth]);
    if (!force && signature === errorShown) return;
    errorShown = signature;
    if (!data) {
      $("title-error").textContent = "No test results for this setup yet";
      $("note-error").textContent = "Train a model for it to measure the error against the prediction horizon.";
      $("plot-error").replaceChildren();
      $("table-error").replaceChildren();
      return;
    }
    const unit = data.metric === "linear" ? "m/s" : "rad/s";
    const at = data.horizons.indexOf(0.5) >= 0 ? data.horizons.indexOf(0.5) : 0;
    const physics = data.series[0].values[at];
    const phrases = data.series.slice(1).map((s) => `${s.name === "Linear residual" ? "the linear residual" : NAMES[s.id]} is ${percentBetter(physics, s.values[at])}`);
    $("title-error").textContent = phrases.length
      ? `At ${data.horizons[at]} s, ${data.metric === "linear" ? "velocity" : "body rate"} error: ${phrases.join("; ")}`
      : `The physics model is off by ${Charts.sig(physics)} ${unit} after ${data.horizons[at]} s`;
    $("note-error").textContent = `RMS error at the end of the horizon, on test flights not used for training.${data.skipped ? " A model scored on other flights is left out." : ""}`;
    Charts.errorChart($("plot-error"), { horizons: data.horizons, series: data.series, unit });
    fillTable("table-error", ["Model", ...data.horizons.map((h) => `${h} s (${unit})`)],
      data.series.map((s) => [s.name, ...s.values.map(Charts.short)]));
  }

  function drawMissingChart() {
    const axis = Number($("axis").value);
    const [name, unit] = AXES[axis];
    const points = run.history.map((h) => ({ t: h.t, truth: h.true[axis], learned: h.learned ? h.learned[axis] : NaN }));
    const hasModel = points.some((p) => Number.isFinite(p.learned));
    const rms = (f) => Math.sqrt(points.reduce((s, p) => s + f(p) ** 2, 0) / Math.max(points.length, 1));
    const missing = rms((p) => p.truth);
    let title = `${name}: what the physics model is missing`;
    if (missing < SCREEN[config.platform].quiet[unit]) title = `${name}: the physics model is missing almost nothing`;
    else if (hasModel) {
      const left = rms((p) => p.truth - p.learned) / missing;
      title = left > 1 ? `${name}: ${NAMES[config.model]} adds more error than it removes`
        : `${name}, on this flight: ${NAMES[config.model]} leaves ${left < 0.01 ? "under 1" : Math.round(100 * left)}% of the missing ${unit === "N" ? "force" : "torque"} unexplained`;
    }
    $("title-missing").textContent = title;
    const series = [{ field: "truth", name: "True", color: "--real", width: 3 }];
    if (hasModel) series.push({ field: "learned", name: "Learned", color: colourVar(config.model) });
    Charts.timeChart($("plot-missing"), { points, series, unit, window: 8, now: run.t, floor: SCREEN[config.platform].floor[unit] });
    if ($("detail-missing").open) {
      const rows = points.filter((_, i) => i % 25 === 0).map((p) => [p.t.toFixed(1), p.truth.toFixed(3), Number.isFinite(p.learned) ? p.learned.toFixed(3) : "—"]);
      fillTable("table-missing", ["Time (s)", `True (${unit})`, `Learned (${unit})`], rows);
    }
  }
  // Quadrotor only: the error of the thrust at rest, against the distance from the hover command.
  function drawHoverChart() {
    if (config.platform !== "quadrotor" || !$("more").open) return;
    const { params } = data();
    const { state, model } = modelState();
    const residual = model && Hexa.residualFunction(model);
    const offsets = Array.from({ length: 51 }, (_, i) => (i - 25) / 100);
    const sweep = (soc) => Quad.hoverSweep(params, config.setup, soc, residual, offsets);
    const on = !!config.setup.effects.battery;
    const full = sweep(1), now = on ? sweep(config.charge) : full;
    const percent = Math.round(config.charge * 100);
    const drained = on && percent < 100;
    const series = [{ name: on ? "Physics, full" : "Physics", color: "--physics", values: full.map((r) => r.physics) }];
    if (drained) series.push({ name: `Physics, ${percent}%`, color: "--physics", dash: true, values: now.map((r) => r.physics) });
    if (residual) {
      series.push({ name: drained ? `Learned, ${percent}%` : "Learned", color: colourVar(config.model), values: now.map((r) => r.learned) });
    }
    const at = offsets.indexOf(0), far = offsets.length - 1;
    const newton = (v) => `${v < 0.005 ? "under 0.01" : v.toFixed(2)} N`;
    let title = `${on ? `At ${percent}% charge the` : "The"} physics model is off by ${newton(now[at].physics)} at the hover command and ${newton(now[far].physics)} at +25 points`;
    if (residual) {
      const average = (f) => now.reduce((t, r) => t + f(r), 0) / now.length;
      const winner = Lab.compare(average((r) => r.physics), average((r) => r.learned));
      title += winner === "learned" ? `; ${NAMES[config.model]} is closer on average over this range`
        : winner === "physics" ? `; ${NAMES[config.model]} is worse on average over this range` : `; ${NAMES[config.model]} is about even with it`;
    }
    $("title-hover").textContent = title + (state === "anyway" ? " (model trained for another setup)" : "");
    const xs = offsets.map((v) => Math.round(v * 100));
    Charts.lineChart($("plot-hover"), { xs, series, unit: "N", xLabel: "Motor command minus hover command (percentage points)" });
    fillTable("table-hover", ["Command minus hover", ...series.map((r) => `${r.name} (N)`)],
      xs.map((x, i) => [String(x), ...series.map((r) => r.values[i].toFixed(3))]).filter((_, i) => i % 5 === 0));
  }
  function drawCharts(force) {
    drawErrorChart(force);
    drawMissingChart();
    drawHoverChart();
  }

  // ---------- model status and training ----------
  function node(tag, text, attrs = {}) {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    Object.assign(n, attrs);
    return n;
  }
  function button(text, onclick, attrs) {
    return node("button", text, { type: "button", onclick, ...attrs });
  }
  function drawModelBox() {
    const { state } = modelState();
    const focused = document.activeElement;
    const hadFocus = focused && $("modelBox").contains(focused) ? focused.id || "first" : null;
    $("state").textContent = { ready: "● Ready", anyway: "▲ Other setup", missing: "○ Not trained for this setup", training: "◔ Training" }[state];
    const box = $("modelBox");
    box.replaceChildren();
    if (state === "anyway") {
      const other = otherModel();
      box.append(node("p", `Warning: this model was trained for ${setupName(other.setup)}, not for this setup. It shows how the model generalizes, not how good training would be.`, { className: "warning" }),
        button("Stop using it", () => { config.anyway = false; apply(); }, { id: "stopUsing" }));
    }
    if (state === "missing" || state === "anyway") {
      const row = node("div", undefined, { className: "row" });
      row.style.marginTop = "6px";
      const trainButton = button(config.model === "thesis" ? "Train linear + network" : "Train", () => {
        if (config.model === "thesis") {
          // The thesis weights cannot be retrained: train the same kind of model on this setup.
          config.model = $("model").value = "linear+network";
          apply();
        }
        train();
      }, { className: "primary", id: "train" });
      const noise = node("label", undefined, { className: "row small" });
      noise.append(node("input", undefined, { type: "checkbox", id: "noise" }), "with sensor noise");
      row.append(trainButton, noise);
      if (state === "missing" && otherModel()) row.append(button("Use anyway", () => { config.anyway = true; apply(); }, { id: "anyway" }));
      box.append(row, node("p", "", { id: "trainNote", className: "small" }));
      $("trainNote").textContent = server.error;
    }
    if (state === "training") {
      const bar = node("progress", undefined, { max: 1, value: 0, id: "bar" });
      box.append(bar, node("p", "Starting…", { id: "progress", className: "small" }), button("Stop", stopTraining, { id: "stop" }));
      showProgress(server.job.progress);
    }
    // Rebuilding the box must not drop the keyboard focus on the floor.
    if (hadFocus) ((hadFocus !== "first" && $(hadFocus)) || box.querySelector("button, input") || $("model")).focus();
  }
  function showProgress(p) {
    if (!p || !$("bar")) return;
    $("bar").value = p.steps ? p.step / p.steps : 0;
    const elapsed = `${Number(p.elapsed || 0).toFixed(0)} s`;
    const value = (v) => (Number.isFinite(v) ? v.toExponential(2) : "—");
    let text = `Starting, ${elapsed}.`;
    if (p.phase === "flights") text = `Flying the training flights, ${p.step ?? 0} of ${p.steps ?? "?"}, ${elapsed}.`;
    else if (p.steps) {
      text = `Training${p.phase ? ` (${p.phase})` : ""}: step ${p.step ?? 0} of ${p.steps}, ${elapsed}.`;
      if (Number.isFinite(p.loss)) text += ` Loss ${value(p.loss)}, physics alone ${value(p.physics_loss)}.`;
    }
    $("progress").textContent = text;
  }

  async function api(path, options) {
    const response = await fetch(path, options);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || `the server answered ${response.status}`);
    return body;
  }
  const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

  // The setup sent to the trainer: the charge at takeoff is not part of the problem (see modelKey).
  function trainingSetup() {
    const setup = Lab.clean(config.setup);
    if (setup.effects.battery) setup.effects.battery = 1;
    return setup;
  }
  async function train() {
    if (!server.lab) {
      const note = $("trainNote");
      note.replaceChildren("Training runs in Python on your computer. From the project folder start the lab with ", node("code", "uv run knode-lab"), " and train from the page it opens.");
      return;
    }
    const job = { key: currentKey(), model: config.model, progress: null, id: null };
    const withNoise = $("noise").checked ? 1 : 0;
    try {
      const { job: id } = await post("api/train", { setup: trainingSetup(), model: config.model, seed: 0, noise: withNoise });
      Object.assign(job, { id });
      server.job = job;
      server.error = "";
      apply();
      poll(job);
    } catch (error) {
      server.error = "Could not start: " + error.message;
      drawModelBox();
    }
  }
  async function poll(job) {
    while (server.job === job) {
      let answer;
      try {
        answer = await api("api/jobs/" + encodeURIComponent(job.id));
      } catch (error) {
        answer = { state: "failed", error: error.message };
      }
      job.progress = answer.progress;
      if (answer.state === "running") {
        showProgress(job.progress);
        await new Promise((done) => setTimeout(done, 500));
        continue;
      }
      server.job = null;
      server.error = answer.state === "failed" ? "Training failed: " + (answer.error || "unknown error") : answer.state === "stopped" ? "Training stopped." : "";
      // A stopped training keeps its best weights: they are a usable model.
      if (answer.state === "done" || (answer.state === "stopped" && answer.hash)) await fetchModel(job.key, job.model);
      await loadRuns();
      apply();
    }
  }
  async function stopTraining() {
    if (server.job) await post(`api/jobs/${encodeURIComponent(server.job.id)}/stop`, {}).catch(() => {});
  }
  async function fetchModel(key, model) {
    try {
      const found = await api(`api/model?key=${encodeURIComponent(key)}&model=${encodeURIComponent(model)}`);
      server.fetched.set(key + " " + model, found);
    } catch (error) {
      server.error = error.message;
    }
  }
  // Ask the server only for models it lists, so that a missing one is not an error.
  async function fetchCached() {
    const key = currentKey();
    const listed = server.runs.filter((r) => Lab.modelKey(r.setup) === key && !findModel(key, r.model));
    if (!listed.length) return;
    for (const r of listed) await fetchModel(key, r.model);
    if (key === currentKey()) apply(false);
  }

  // ---------- experiments ----------
  const chosen = new Set();
  const rows = () => (server.lab ? server.runs : DATA.models);
  const isCurrent = (r) => Lab.modelKey(r.setup) === currentKey();
  const errorAt = (m, metric, horizon) => {
    const i = m.metrics && m.metrics.horizons ? m.metrics.horizons.indexOf(horizon) : -1;
    const value = i >= 0 && m.metrics.free && m.metrics.free.model ? m.metrics.free.model[metric][i] : undefined;
    return Number.isFinite(value) ? value : null;
  };
  const setupName = (setup) => {
    const name = Lab.presetName(PRESETS[setup.platform] || {}, setup);
    return setup.platform === "quadrotor" ? `quadrotor ${name}` : name;
  };
  const runName = (r) => r.name || `${setupName(r.setup)}, ${LABELS[r.model] || r.model}`;
  const seconds = (s) => (Number.isFinite(s) ? `${s.toFixed(1)} s` : "not recorded");

  async function loadRuns() {
    if (!server.lab) return;
    try {
      server.runs = await api("api/runs");
    } catch (error) {
      server.error = error.message;
    }
    drawRuns();
  }
  function drawRuns() {
    $("runsNote").textContent = server.lab
      ? "Runs stored by the lab for the setup shown above. Errors are velocity (m/s) / body rates (rad/s) on test flights. Select two or more to compare them."
      : "Models shipped with this page for the setup shown above. Errors are velocity (m/s) / body rates (rad/s) on test flights. New runs need the lab: uv run knode-lab.";
    const focused = document.activeElement && ($("runs").contains(document.activeElement) || $("others").contains(document.activeElement)) ? document.activeElement : null;
    const focusLabel = focused && focused.getAttribute("aria-label");
    const head = ["Compare", "Name", "Setup", "Model", "Training", "0.1 s", "0.5 s", "2 s", "Seed", "Commit"];
    const line = (r) => {
      const box = node("input", undefined, { type: "checkbox", checked: chosen.has(r.hash) });
      box.setAttribute("aria-label", "Compare " + runName(r));
      box.onchange = () => { box.checked ? chosen.add(r.hash) : chosen.delete(r.hash); drawCompare(); };
      let name = runName(r);
      if (server.lab) {
        name = node("input", undefined, { type: "text", value: runName(r), size: 22 });
        name.setAttribute("aria-label", "Name of run " + r.hash);
        name.dataset.run = r.hash;
        name.onchange = async () => {
          await api("api/runs/" + encodeURIComponent(r.hash), { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: name.value }) }).catch((e) => (server.error = e.message));
          loadRuns();
        };
      }
      const cell = (h) => {
        const v = errorAt(r, "linear", h), w = errorAt(r, "angular", h);
        return v === null ? "—" : `${Charts.short(v)} / ${Charts.short(w)}`;
      };
      return [box, name, setupName(r.setup), (LABELS[r.model] || r.model) + (r.noise ? ", noisy sensors" : ""), seconds(r.seconds), cell(0.1), cell(0.5), cell(2), String(r.seed ?? "—"), r.commit || "—"];
    };
    const others = rows().filter((r) => !isCurrent(r));
    fillTable("runs", head, rows().filter(isCurrent).map(line));
    fillTable("others", head, others.map(line));
    $("othersBox").hidden = !others.length;
    $("othersTitle").textContent = `Other setups (${others.length})`;
    if (focusLabel) [...document.querySelectorAll("#runs input, #others input")].find((i) => i.getAttribute("aria-label") === focusLabel)?.focus();
    drawCompare();
  }
  function drawCompare() {
    const picked = rows().filter((r) => chosen.has(r.hash) && errorAt(r, "linear", 0.5) !== null);
    $("compare").hidden = picked.length < 2;
    if (picked.length < 2) return;
    const metric = $("metric").value;
    const best = picked.reduce((a, b) => (errorAt(b, metric, 0.5) < errorAt(a, metric, 0.5) ? b : a));
    const comparable = picked.every((r) => r.metrics.free.physics && sameTest(r.metrics.free.physics[metric], picked[0].metrics.free.physics[metric]));
    $("title-compare").textContent = comparable
      ? `Smallest ${metric === "linear" ? "velocity" : "body rate"} error at 0.5 s: ${runName(best)}`
      : "These runs were scored on different flights or setups: compare each with its own physics, not with each other";
    const seen = new Map();
    Charts.errorChart($("plot-compare"), {
      horizons: picked[0].metrics.horizons, unit: metric === "linear" ? "m/s" : "rad/s",
      series: picked.map((r) => {
        const n = seen.get(r.model) || 0;
        seen.set(r.model, n + 1);
        return { name: runName(r).slice(0, 22), color: colourVar(r.model), dash: n > 0 || r.model === "linear", values: r.metrics.free.model[metric] };
      }),
    });
  }

  function download(name, type, text) {
    const link = node("a", undefined, { href: URL.createObjectURL(new Blob([text], { type })), download: name });
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  function exportRuns(format) {
    const picked = chosen.size ? rows().filter((r) => chosen.has(r.hash)) : rows();
    if (server.lab) {
      const list = picked.map((r) => "hash=" + encodeURIComponent(r.hash)).join("&");
      node("a", undefined, { href: `api/runs.${format}?${list}`, download: "runs." + format }).click();
      return;
    }
    const records = picked.map((r) => ({
      hash: r.hash, name: runName(r), setup: r.setup, model: r.model, seed: r.seed, seconds: r.seconds, commit: r.commit, data: r.data, metrics: r.metrics,
    }));
    if (format === "json") return download("runs.json", "application/json", JSON.stringify(records, null, 2));
    // A leading quote stops a spreadsheet from reading a text cell as a formula.
    const quote = (v) => {
      const text = String(v ?? "");
      return `"${(/^[=+\-@]/.test(text) && typeof v !== "number" ? "'" + text : text).replace(/"/g, '""')}"`;
    };
    const horizons = [0.1, 0.5, 1, 2];
    const head = ["hash", "name", "setup", "model", "noise", "seed", "seconds", "commit", ...horizons.flatMap((h) => [`linear_${h}s`, `angular_${h}s`])];
    const lines = picked.map((r) => [r.hash, runName(r), Lab.setupKey(r.setup), r.model, r.noise ?? r.data?.noise ?? 0, r.seed, r.seconds, r.commit,
      ...horizons.flatMap((h) => [errorAt(r, "linear", h), errorAt(r, "angular", h)])]);
    download("runs.csv", "text/csv", [head, ...lines].map((l) => l.map(quote).join(",")).join("\n") + "\n");
  }

  // ---------- setup controls ----------
  const percent = (v) => Math.round(v * 1000) / 10;
  let setupTimer = null;

  // Presets, error table and switches of the platform shown.
  function buildControls() {
    for (const id of ["presets", "preset", "errors", "effects"]) $(id).replaceChildren();
    for (const name of Object.keys(presets())) {
      $("presets").append(button({ perfect: "Perfect", battery: "Battery", lag: "Motor lag" }[name] || name, () => usePreset(name), { id: "preset-" + name }));
      $("preset").append(node("option", presetText(name), { value: name }));
    }
    $("preset").append(node("option", "Custom (edited below)", { value: "custom", disabled: true }));
    const table = $("errors");
    const header = document.createElement("tr");
    for (const h of ["Parameter", "True value", "Error (%)", "Model believes"]) header.append(node("th", h));
    table.append(header);
    const { params } = data();
    for (const spec of platform().errors) {
      const tr = document.createElement("tr");
      const slider = node("input", undefined, { type: "range", min: -50, max: 50, step: 0.5, id: "slide-" + spec.key });
      const field = node("input", undefined, { type: "number", min: -90, max: 200, step: 0.5, id: "error-" + spec.key });
      slider.setAttribute("aria-label", `Error on ${spec.label}, slider`);
      field.setAttribute("aria-label", `Error on ${spec.label}, percent`);
      const set = (value) => {
        config.setup.errors = { ...config.setup.errors, [spec.key]: Math.min(Math.max(value, -90), 200) / 100 };
        changedSetup(spec.key);
      };
      slider.oninput = () => set(Number(slider.value));
      field.oninput = () => { if (field.value !== "" && Number.isFinite(Number(field.value))) set(Number(field.value)); };
      const cell = node("div", undefined, { className: "errorcell" });
      cell.append(slider, field);
      const td = node("td");
      td.append(cell);
      const unit = spec.unit ? " " + spec.unit : "";
      tr.append(node("td", spec.label), node("td", spec.value(params).map((v) => v.toFixed(spec.digits)).join(", ") + unit), td, node("td", "", { id: "believes-" + spec.key }));
      table.append(tr);
    }
    for (const spec of platform().effects) {
      const row = node("div", undefined, { className: "switch" });
      const on = node("input", undefined, { type: "checkbox", id: "on-" + spec.key });
      const label = node("label", spec.label, { htmlFor: "on-" + spec.key });
      let field = node("span", "");
      if (!spec.toggle) {
        field = node("span", undefined, { className: "row" });
        const input = node("input", undefined, { type: "number", min: spec.min, max: spec.max, step: spec.step, id: "value-" + spec.key, value: spec.start });
        input.setAttribute("aria-label", `${spec.label}, strength in ${spec.unit}`);
        input.oninput = () => {
          const v = Number(input.value);
          if (input.value === "" || !(v >= spec.min && v <= spec.max)) return;
          on.checked = v !== 0;
          config.setup.effects = { ...config.setup.effects, [spec.key]: v };
          changedSetup();
        };
        field.append(input, node("span", spec.unit, { className: "small muted" }));
      }
      on.onchange = () => {
        const value = spec.key === "battery" ? config.charge : spec.toggle ? 1 : Number($("value-" + spec.key).value) || spec.start;
        config.setup.effects = { ...config.setup.effects, [spec.key]: on.checked ? value : 0 };
        changedSetup();
      };
      row.append(on, label, field);
      $("effects").append(row);
    }
    for (const n of document.querySelectorAll("[data-only]")) n.hidden = n.dataset.only !== config.platform;
    const thesis = $("model").querySelector('option[value="thesis"]');
    thesis.hidden = thesis.disabled = config.platform !== "hexarotor";
    $("stage").setAttribute("aria-label", SCREEN[config.platform].stage);
  }
  function presetText(name) {
    if (name === "perfect" && config.platform === "quadrotor") return "Perfect: the model is exact";
    return {
      perfect: "Perfect: the model is exact", M: "M: wrong mass and inertia", G: "G: wrong rotor geometry and coefficients",
      "MG-1": "MG-1: mass, inertia and rotors", "MG-2": "MG-2: the same, rotors twice as wrong",
      D: "D: extra drag and friction", MGD: "MGD: MG-1 plus drag and friction",
      battery: "Battery, thrust curve, limits and drag", lag: "The same, with motor lag",
    }[name] || name;
  }
  function syncSetup(editing) {
    const { errors = {}, effects = {} } = config.setup;
    const believes = Lab.RIGS[config.platform].believed(data().params, errors);
    for (const spec of platform().errors) {
      const value = percent(errors[spec.key] || 0);
      $("slide-" + spec.key).value = value;
      if (editing !== spec.key || document.activeElement !== $("error-" + spec.key)) $("error-" + spec.key).value = value;
      $("believes-" + spec.key).textContent = spec.value(believes).map((v) => v.toFixed(spec.digits)).join(", ") + (spec.unit ? " " + spec.unit : "");
    }
    for (const spec of platform().effects) {
      const value = effects[spec.key] || 0;
      $("on-" + spec.key).checked = value !== 0;
      if (!spec.toggle && value !== 0 && document.activeElement !== $("value-" + spec.key)) $("value-" + spec.key).value = value;
    }
    $("preset").value = Lab.presetName(presets(), config.setup);
  }
  function usePreset(name) {
    config.setup = structuredClone(presets()[name]);
    if (config.setup.effects.battery) config.setup.effects.battery = config.charge;
    config.anyway = false;
    server.error = "";
    syncSetup();
    apply();
    fetchCached();
  }
  function changedSetup(editing) {
    config.anyway = false;
    server.error = "";
    syncSetup(editing);
    clearTimeout(setupTimer);
    setupTimer = setTimeout(() => { apply(); fetchCached(); }, 150);
  }

  function usePlatform(name) {
    kept[config.platform] = { setup: config.setup, model: config.model };
    config.platform = name;
    config.anyway = false;
    server.error = "";
    if (kept[name]) Object.assign(config, kept[name]);
    else {
      config.setup = structuredClone(presets()[DEFAULT_PRESET[name]]);
      config.model = defaultModel();
    }
    if (config.setup.effects.battery) config.setup.effects.battery = config.charge;
    for (const input of document.getElementsByName("platform")) input.checked = input.value === name;
    $("model").value = config.model;
    scene.setPlatform(name);
    buildControls();
    syncSetup();
    apply();
    fetchCached();
  }

  // Something that changes the run: restart it and redraw what depends on it.
  function apply(start = true) {
    $("testText").textContent = TESTS[config.test][0];
    $("whoText").textContent = TESTS[config.test][1];
    $("horizonField").hidden = config.test !== "short";
    setDrones();
    drawModelBox();
    drawRuns();
    restart();
    if (start) drawCharts(true);
  }

  function setPlaying(value) {
    playing = value;
    $("play").textContent = value ? "Pause" : "Play";
  }

  // ---------- wiring ----------
  AXES.forEach(([name], i) => $("axis").append(node("option", name, { value: i })));
  $("axis").value = "2";
  buildControls();
  for (const input of document.getElementsByName("platform")) {
    input.checked = input.value === config.platform;
    input.addEventListener("change", () => usePlatform(input.value));
  }
  $("charge").oninput = () => {
    config.charge = Number($("charge").value) / 100;
    config.setup.effects = { ...config.setup.effects, battery: config.charge };
    $("chargeValue").textContent = `${$("charge").value}%`;
    clearTimeout(setupTimer);
    setupTimer = setTimeout(() => apply(), 150);
  };
  $("lapse").onchange = () => apply();
  $("more").ontoggle = drawHoverChart;
  const wanted = { mode: query.get("mode"), maneuver: query.get("maneuver"), horizon: query.get("horizon") };
  // Names of the previous page, kept for old links.
  if (wanted.mode === "same") wanted.mode = "free";
  if (wanted.mode === "own") wanted.mode = "closed";
  const field = { mode: "test", maneuver: "maneuver", horizon: "horizon" };
  for (const name of Object.keys(field)) {
    for (const input of document.getElementsByName(name)) {
      if (input.value === wanted[name]) input.checked = true;
      const read = () => { config[field[name]] = name === "horizon" ? Number(input.value) : input.value; };
      if (input.checked) read();
      input.addEventListener("change", () => { read(); apply(); });
    }
  }
  config.model = LABELS[query.get("model")] ? query.get("model") : defaultModel();
  $("model").value = config.model;
  $("model").onchange = () => { config.model = $("model").value; config.anyway = false; server.error = ""; apply(); };
  $("preset").onchange = () => usePreset($("preset").value);
  $("play").onclick = () => setPlaying(!playing);
  $("restart").onclick = () => apply();
  $("push").onclick = () => {
    run.pushNow();
    if (!playing) setPlaying(true);
  };
  $("side").onchange = () => { scene.setView($("side").checked ? "side" : "overlay"); drawScene(); };
  if (query.get("view") === "side") { $("side").checked = true; scene.setView("side"); }
  $("keep").onchange = () => { scene.setGhostsWithWrench($("keep").checked); drawScene(); };
  $("wrench").onchange = drawScene;
  $("axis").onchange = drawMissingChart;
  $("metric").onchange = () => { drawErrorChart(true); drawCompare(); };
  $("detail-missing").ontoggle = drawMissingChart;
  $("json").onclick = () => exportRuns("json");
  $("csv").onclick = () => exportRuns("csv");
  new ResizeObserver(() => { scene.resize(); if (run) drawScene(); }).observe($("stage"));
  addEventListener("resize", () => { drawCharts(true); drawCompare(); });

  syncSetup();
  setPlaying(playing);
  apply();
  drawRuns();

  // Nothing moves, and nothing is computed, while the simulator is off the screen.
  let onScreen = false;
  new IntersectionObserver(([entry]) => { onScreen = entry.isIntersecting; previous = null; }, { threshold: 0.15 }).observe($("stage"));

  function frame(now) {
    requestAnimationFrame(frame);
    if (!onScreen) return;
    const elapsed = previous === null ? 0 : Math.min((now - previous) / 1000, 0.05);
    previous = now;
    if (playing && !run.stopped) advance(elapsed);
    drawScene();
    if (playing && now - lastText > 300) { drawText(); lastText = now; }
    if (playing && now - lastChart > 200) { drawMissingChart(); lastChart = now; }
  }
  requestAnimationFrame(frame);

  // Deterministic stepping for the checks and for recordings.
  window.demo = {
    run: (s) => { advance(s); refresh(); },
    get flight() { return run; },
    get scene() { return scene; },
    get lab() { return server.lab; },
  };

  // The lab server is optional: opened as a file there is nothing to ask.
  if (location.protocol.startsWith("http")) {
    api("api/status").then(async (status) => {
      if (!status.lab) return;
      server.lab = true;
      await loadRuns();
      await fetchCached();
      drawModelBox();
    }).catch(() => {});
  }
})();
