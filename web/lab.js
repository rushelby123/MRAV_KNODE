// What the lab does, without the DOM: the setup and its key, the platforms, the running test
// (free run, short prediction, closed loop, wrench observers) and the verdict computed from it.
const Lab = (() => {
  const H = typeof Hexa !== "undefined" ? Hexa : require("./hexarotor.js");
  const Q = typeof Quad !== "undefined" ? Quad : require("./quadrotor.js");

  // --- Setup key, the same string as knode_drone.setup.key.

  function number(value) {
    let text = value.toFixed(6);
    if (text.includes(".")) text = text.replace(/0+$/, "").replace(/\.$/, "");
    return text === "-0" || text === "" ? "0" : text;
  }
  function canonical(value) {
    if (value !== null && typeof value === "object")
      return "{" + Object.keys(value).sort().map((k) => JSON.stringify(k) + ":" + canonical(value[k])).join(",") + "}";
    return typeof value === "string" ? JSON.stringify(value) : number(value);
  }
  function clean(setup) {
    const kept = (o = {}) => Object.fromEntries(Object.entries(o).filter(([, v]) => number(v) !== "0"));
    return { platform: setup.platform || "hexarotor", errors: kept(setup.errors), effects: kept(setup.effects) };
  }
  const setupKey = (setup) => canonical(clean(setup));
  // The key that finds a learned model. The strength of the battery is the charge at takeoff, which
  // a model reads through the measured voltage: any charge is the same problem, only on/off counts.
  function modelKey(setup) {
    const kept = clean(setup);
    if (kept.effects.battery) kept.effects.battery = 1;
    return canonical(kept);
  }
  // The shipped models of a setup: [trained on clean data, trained with sensor noise], by kind.
  function shipped(models, setup) {
    const key = modelKey(setup), found = [{}, {}];
    for (const m of models) if (modelKey(m.setup) === key) found[noiseOf(m)][m.model] = m;
    return found;
  }
  const noiseOf = (m) => m.noise ?? m.data?.noise ?? 0;
  const presetName = (presets, setup) => Object.keys(presets).find((n) => modelKey(presets[n]) === modelKey(setup)) || "custom";

  // --- Platforms: what the page offers to edit. The physics of each one is in RIGS below.

  // `fact` says in words what an effect does to the real drone, `shown` how to write a parameter.
  const degrees = (v) => `${((v * 180) / Math.PI).toFixed(1)}°`;
  const PLATFORMS = {
    hexarotor: {
      label: "Thesis hexarotor",
      errors: [
        { key: "mass", label: "Mass", unit: "kg", value: (p) => [p.mass], digits: 3, shown: (v) => `${v.toFixed(2)} kg` },
        { key: "inertia", label: "Inertia x, y, z", unit: "kg m²", value: (p) => [p.jx, p.jy, p.jz], digits: 4, name: "Inertia" },
        { key: "tilt", label: "Rotor tilt", unit: "rad", value: (p) => [p.tilt], digits: 4, shown: degrees },
        { key: "arm", label: "Arm length", unit: "m", value: (p) => [p.arm], digits: 4, shown: (v) => `${(100 * v).toFixed(1)} cm` },
        { key: "c_t", label: "Torque coefficient c_t", unit: "", value: (p) => [p.c_t], digits: 5, name: "Torque coefficient" },
        { key: "c_f", label: "Thrust coefficient c_f", unit: "", value: (p) => [p.c_f], digits: 6, name: "Thrust coefficient" },
      ],
      effects: [
        { key: "air_drag", label: "Air drag", unit: "N s/m", start: 0.1, min: 0, max: 1, step: 0.05, fact: (v) => `Air drag: ${v} N for each m/s` },
        { key: "rotor_friction", label: "Rotor friction", unit: "of rotor wrench", start: 0.1, min: 0, max: 0.5, step: 0.01, fact: (v) => `Rotor friction: the rotors lose ${Math.round(100 * v)}% of their force and torque` },
        { key: "saturation", label: "Thrust limits", unit: "on/off", start: 1, toggle: true, fact: () => "Thrust limits: a rotor gives at most 9.8 N" },
        { key: "motor_lag", label: "Motor lag", unit: "s", start: 0.05, min: 0, max: 0.2, step: 0.005, fact: (v) => `Motor lag: the thrust follows its command with a delay of ${Math.round(1000 * v)} ms` },
        { key: "payload", label: "Unknown payload", unit: "kg", start: 0.3, min: 0, max: 1, step: 0.05, fact: (v) => `Load: the real drone carries ${v} kg more` },
        { key: "wind", label: "Steady wind along x", unit: "N", start: 2, min: -5, max: 5, step: 0.5, fact: (v) => `Wind: a steady ${v} N along x` },
      ],
    },
    quadrotor: {
      label: "Quadrotor with battery",
      errors: [
        { key: "mass", label: "Mass", unit: "kg", value: (p) => [p.mass], digits: 3, shown: (v) => `${v.toFixed(2)} kg` },
        { key: "inertia", label: "Inertia x, y, z", unit: "kg m²", value: (p) => [p.jx, p.jy, p.jz], digits: 4, name: "Inertia" },
        { key: "arm", label: "Arm length", unit: "m", value: (p) => [p.arm], digits: 4, shown: (v) => `${(100 * v).toFixed(1)} cm` },
        { key: "c_t", label: "Torque coefficient c_t (largest rotor torque)", unit: "N m", value: (p) => [p.max_thrust * p.torque_ratio], digits: 4, name: "Torque coefficient" },
        { key: "c_f", label: "Thrust coefficient c_f (largest rotor thrust)", unit: "N", value: (p) => [p.max_thrust], digits: 3, name: "Thrust coefficient" },
      ],
      effects: [
        { key: "battery", label: "Battery (voltage drops as it drains)", unit: "on/off", start: 1, toggle: true, fact: () => "Battery: its voltage falls as it drains, and the thrust with it" },
        { key: "quadratic_thrust", label: "Quadratic thrust curve", unit: "0 to 1", start: 1, min: 0, max: 1, step: 0.1, fact: () => "Thrust: it grows with the square of the command, the model has a straight line" },
        { key: "saturation", label: "Command limits", unit: "on/off", start: 1, toggle: true, fact: () => "Command limits: a motor cannot give more than 100%" },
        { key: "air_drag", label: "Air drag", unit: "N s/m", start: 0.1, min: 0, max: 0.5, step: 0.05, fact: (v) => `Air drag: ${v} N for each m/s` },
        { key: "rotor_friction", label: "Rotor friction", unit: "of rotor wrench", start: 0.1, min: 0, max: 0.3, step: 0.01, fact: (v) => `Rotor friction: the rotors lose ${Math.round(100 * v)}% of their force and torque` },
        { key: "motor_lag", label: "Motor lag", unit: "s", start: 0.03, min: 0, max: 0.2, step: 0.005, fact: (v) => `Motor lag: the thrust follows its command with a delay of ${Math.round(1000 * v)} ms` },
        { key: "payload", label: "Unknown payload", unit: "kg", start: 0.2, min: 0, max: 0.5, step: 0.05, fact: (v) => `Load: the real drone carries ${v} kg more` },
        { key: "wind", label: "Steady wind along x", unit: "N", start: 0.5, min: -2, max: 2, step: 0.25, fact: (v) => `Wind: a steady ${v} N along x` },
      ],
    },
  };

  // What separates the physics model from the real drone, one sentence each:
  // {wrong: parameters the model has wrong, missing: physics it does not have}.
  function facts(params, setup) {
    const { errors, effects } = PLATFORMS[setup.platform || "hexarotor"];
    const believed = RIGS[setup.platform || "hexarotor"].believed(params, setup.errors || {});
    const off = (e) => (setup.errors || {})[e.key] || 0;
    return {
      wrong: errors.filter(off).map((e) => {
        const name = e.name || e.label;
        if (e.shown) return `${name}: the model believes ${e.shown(e.value(believed)[0])}, the truth is ${e.shown(e.value(params)[0])}`;
        return `${name}: the model believes ${Number(Math.abs(100 * off(e)).toFixed(1))}% ${off(e) > 0 ? "more" : "less"} than the truth`;
      }),
      missing: effects.filter((e) => (setup.effects || {})[e.key]).map((e) => e.fact(setup.effects[e.key])),
    };
  }

  const push = (...wrench) => ({ duration: 1.5, wrench });
  const PUSHES = [push(4, 0, 0, 0, 0, 0.15), push(0, -4, 0, 0.15, 0, 0), push(0, 0, 5, 0, -0.15, 0)];

  // The physics behind each platform, behind one interface.
  const RIGS = {
    hexarotor: {
      believed: H.believed,
      dynamics: H.dynamics,
      realDrone: H.realDrone,
      autopilot: (p) => H.autopilot(p),
      reference: H.reference,
      initialState: H.initialState,
      trim: (p) => Array(6).fill(H.hoverThrust(p)), // the command that hovers
      pushes: PUSHES,
    },
    quadrotor: {
      believed: Q.believed,
      dynamics: Q.dynamics,
      realDrone: Q.realDrone,
      autopilot: Q.autopilot,
      reference: Q.reference,
      initialState: Q.initialState,
      trim: Q.trim,
      pushes: [push(1.5, 0, 0, 0, 0, 0.01), push(0, -1.5, 0, 0.03, 0, 0), push(0, 0, 2, 0, -0.03, 0)],
    },
  };
  const norm = (v) => Math.hypot(v[0], v[1], v[2]);
  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const angle = (a, b) =>
    (2 * Math.acos(Math.min(1, Math.abs(a[6] * b[6] + a[7] * b[7] + a[8] * b[8] + a[9] * b[9]))) * 180) / Math.PI;
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  // How many finished predictions the numbers average: about two seconds, at least three.
  const windowCount = (horizon) => Math.min(20, Math.max(3, Math.round(2 / horizon)));

  // Normal random numbers, the same ones for the same seed (mulberry32 and Box-Muller).
  function normal(seed) {
    let a = seed >>> 0;
    const uniform = () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    return () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
  }

  // What noisy sensors say of a state: independent errors on every value, the attitude normalised.
  function sensed(x, noise, draw) {
    const seen = x.map((v, i) => v + noise.state[i] * draw());
    const size = Math.hypot(seen[6], seen[7], seen[8], seen[9]);
    for (let i = 6; i < 10; i++) seen[i] /= size;
    return seen;
  }

  const SKIP = 1; // s at the start of a flight that the error of the observers leaves out

  // One test on one platform. `step()` advances one sample (4 ms).
  //   config: { params, gains, altitude, axes, setup, test, models ({learned, linear}: exported
  //             dicts), horizon, duration, drain (time-lapse of the battery, default 1), gain
  //             (of the observers, a number or {physics, learned}: every model uses "learned"),
  //             noise ({state, voltage, seed}: standard deviations, null without) }
  // test: "free", every model from the first state for `duration` seconds, then the run stops;
  // "short", restarted from the real state every `horizon`; "closed", each with its own autopilot;
  // "wrench", no predictions: one observer for each model, on the state seen by the sensors.
  // A model that asks for the voltage gets the one measured on the real drone when its prediction
  // starts, held until it restarts: no information from the future. The observer and the chart of
  // the missing wrench work sample by sample, so they get the voltage of that sample.
  function createRun(config) {
    const { params, gains, altitude, axes, setup, test = "free", horizon = 0.5, duration = 2, gain = 100, noise = null } = config;
    const rig = RIGS[setup.platform || "hexarotor"];
    const dt = params.dt;
    const believedParams = rig.believed(params, setup.errors || {});
    const dynamics = rig.dynamics(believedParams);
    const real = rig.realDrone(params, setup.effects || {});
    real.drainRate = config.drain || 1;
    real.reset(rig.initialState(axes, altitude));
    const pilot = rig.autopilot(params, gains);
    // The physics model alone, then every learned one: its residual and its input filter.
    const minds = [["physics", null], ...Object.entries(config.models || (config.model ? { learned: config.model } : {}))]
      .filter(([key, model]) => model || key === "physics")
      .map(([key, model]) => {
        const lagged = () => (model ? H.lagFilter(params, model.lag, rig.trim(believedParams)) : (u) => u);
        return { key, model, lagged, filter: lagged(), residual: model && H.residualFunction(model) };
      });
    const learned = minds.find((m) => m.key === "learned");
    const gainOf = (key) => (typeof gain === "number" ? gain : gain[key === "physics" ? "physics" : "learned"]);
    let measured = real.voltage;
    const ghosts = [], watch = [];
    for (const mind of minds) {
      if (test === "wrench") {
        const now = mind.residual && ((x, u, f) => mind.residual(x, u, f, measured));
        watch.push({ key: mind.key, mind, observer: H.observer(dynamics, now, dt, gainOf(mind.key)), sum: [0, 0] });
        continue;
      }
      const g = {
        key: mind.key, mind, state: [...real.state], voltage: real.voltage, trail: [real.state.slice(0, 3)],
        finished: [], // short prediction: {dist, angle} at the end of each horizon
        recent: [], // free and closed: the same, sample by sample
        command: rig.trim(params),
      };
      g.residual = mind.residual && ((x, u, f) => mind.residual(x, u, f, g.voltage));
      if (test === "closed") {
        g.pilot = rig.autopilot(params, gains);
        g.filter = mind.lagged();
      }
      ghosts.push(g);
    }
    const draw = noise && normal(noise.seed || 0);
    const samples = Math.max(1, Math.round(horizon / dt));
    const kept = test === "free" ? Infinity : 60; // points of a trail
    const run = {
      k: 0, t: 0, dt, test, horizon, duration, samples, dynamics, real, ghosts,
      model: learned ? learned.model : null,
      command: rig.trim(params),
      push: [], wrench: [0, 0, 0, 0, 0, 0], estimates: {}, history: [], stopped: null, pushes: 0,
      commands: [], // mean command of the real drone and of each ghost, over the last second
      reference: null, scored: 0,
      gaps: [{ t: 0, ...Object.fromEntries(ghosts.map((g) => [g.key, 0])) }], // distance of each ghost over time

      // Push the real drone, starting now: the next push of the platform, or the one given.
      pushNow(own) {
        run.push.push({ start: run.t, ...(own || rig.pushes[run.pushes++ % rig.pushes.length]) });
      },
      pushing: (tail = 0) => run.push.some((p) => run.t >= p.start && run.t <= p.start + p.duration + tail),

      step() {
        if (run.stopped) return;
        const t = run.k * dt;
        const ref = rig.reference(axes, altitude, t);
        const x = [...real.state];
        const u = pilot(ref, x);
        const wrench = H.pushAt(run.push, t);
        for (const m of minds) m.input = m.filter(u);
        measured = real.voltage;
        if (watch.length) {
          if (noise) measured += noise.voltage * draw();
          const seen = noise ? sensed(x, noise, draw) : x;
          for (const w of watch) run.estimates[w.key] = w.observer.update(seen, w.mind.input);
          if (t >= SKIP - 1e-9) {
            run.scored += 1;
            for (const w of watch) {
              const off = run.estimates[w.key].map((v, i) => v - wrench[i]);
              w.sum[0] += norm(off) ** 2;
              w.sum[1] += norm(off.slice(3)) ** 2;
            }
          }
        }
        const record = run.k % 5 === 0;
        // The learned residual is asked without the push: predictions are not told about it.
        const learnedNow = record && learned && !watch.length ? learned.residual(x, learned.input, null, measured) : null;

        real.step(u, wrench);
        if (record && watch.length) {
          run.history.push({ t, true: wrench, ...Object.fromEntries(watch.map((w) => [w.key, run.estimates[w.key]])) });
        } else if (record) {
          const seen = learned ? learned.input : u;
          run.history.push({ t, true: H.missingWrench(dynamics, x, real.acceleration, seen, wrench), learned: learnedNow });
        }
        while (run.history.length && run.history[0].t < t - 8) run.history.shift();

        for (const g of ghosts) {
          g.command = test === "closed" ? g.pilot(ref, g.state) : u;
          g.state = H.step(dynamics, g.state, test === "closed" ? g.filter(g.command) : g.mind.input, null, g.residual, dt);
        }
        run.k += 1;
        run.t = run.k * dt;
        run.command = u;
        run.wrench = wrench;
        run.reference = ref;
        run.commands.push({ real: mean(u), ...Object.fromEntries(ghosts.map((g) => [g.key, mean(g.command)])) });
        if (run.commands.length > 250) run.commands.shift();

        const gap = { t: run.t };
        for (const g of ghosts) {
          const error = { dist: distance(g.state, real.state), angle: angle(g.state, real.state) };
          gap[g.key] = error.dist;
          if (run.k % 8 === 0) g.trail.push(g.state.slice(0, 3));
          if (g.trail.length > kept) g.trail.shift();
          if (test === "short") {
            if (run.k % samples === 0) {
              g.finished.push(error);
              if (g.finished.length > windowCount(horizon)) g.finished.shift();
              g.state = [...real.state];
              g.voltage = real.voltage;
              g.trail = [];
            }
          } else {
            g.recent.push(error);
            if (g.recent.length > (test === "closed" ? 1000 : 1)) g.recent.shift();
          }
        }
        if (ghosts.length && run.k % 5 === 0) run.gaps.push(gap);
        while (run.gaps.length && run.gaps[0].t < run.t - 8) run.gaps.shift();
        if (test === "free" && run.k >= Math.round(duration / dt)) run.stopped = { why: "done", t: run.t };
        if (!(real.state[2] > 0.05)) run.stopped = { why: "ground", t: run.t };
      },

      // {physics: {dist, angle} | null, learned: ..., linear: ..., count}
      numbers() {
        const out = { count: 0 };
        for (const g of ghosts) {
          const list = test === "short" ? g.finished : g.recent;
          out[g.key] = list.length ? { dist: mean(list.map((e) => e.dist)), angle: mean(list.map((e) => e.angle)) } : null;
          out.count = Math.max(out.count, list.length);
        }
        return out;
      },

      // Wrench test: root mean square error of each observer since the first second, {force, torque}.
      errors() {
        const rms = (sum) => (run.scored ? Math.sqrt(sum / run.scored) : null);
        return Object.fromEntries(watch.map((w) => [w.key, { force: rms(w.sum[0]), torque: rms(w.sum[1]) }]));
      },
    };
    return run;
  }

  // Where a free run will go, before it is shown: {real: [[x, y, z], ...], physics: ..., ...}.
  function preview(config) {
    const run = createRun({ ...config, test: "free" });
    const real = [run.real.state.slice(0, 3)];
    while (!run.stopped) {
      run.step();
      if (run.k % 8 === 0 || run.stopped) real.push(run.real.state.slice(0, 3));
    }
    return { real, ...Object.fromEntries(run.ghosts.map((g) => [g.key, [...g.trail, g.state.slice(0, 3)]])) };
  }

  function length(m) {
    if (!Number.isFinite(m)) return "—";
    if (m >= 1) return `${m.toFixed(2)} m`;
    if (m >= 0.1) return `${Math.round(m * 100)} cm`;
    if (m >= 0.01) return `${(m * 100).toFixed(1)} cm`;
    if (m >= 1e-4) return `${(m * 1000).toFixed(1)} mm`;
    return m === 0 ? "0 mm" : "under 0.1 mm";
  }

  // Which is closer to the truth: "learned", "physics" or "tie" (within 5%, or both under 0.1 mm).
  function compare(physics, learned) {
    if (Math.max(physics, learned) < 1e-4) return "tie";
    if (learned < 0.95 * physics) return "learned";
    return learned > 1.05 * physics ? "physics" : "tie";
  }

  // The sentence under the numbers, as an array of strings and {b: string} for emphasis.
  function verdict({ test, horizon, numbers, name, seconds }) {
    const p = numbers.physics, l = numbers.learned;
    const b = (text) => ({ b: text });
    if (!p) return ["Measuring: the first prediction has not reached its end yet."];
    const winner = l && compare(p.dist, l.dist);
    const tilt = l && winner !== "physics" && l.angle > 1.05 * p.angle && l.angle > 0.05
      ? [` Its attitude is worse, though: ${l.angle.toFixed(2)}° against ${p.angle.toFixed(2)}°.`] : [];
    const start = test === "short" ? `Over the next ${horizon} s`
      : test === "free" ? `After ${seconds.toFixed(1)} s` : "Flying itself, over the last seconds,";
    const miss = test === "closed" ? "stays off by" : "misses by";
    if (!l) return [`${start} the physics ${miss} `, b(length(p.dist)), `. No learned model is shown for this setup.`];
    let parts;
    if (winner === "learned") parts = [`${start} the physics ${miss} `, b(length(p.dist)), `, ${name} by `, b(length(l.dist)), "."];
    else if (winner === "physics") parts = [`${start} ${name} ${miss} `, b(length(l.dist)), ", more than the physics (", b(length(p.dist)), "). ", b("Here it makes things worse.")];
    else parts = [`${start} ${name} and the physics are about even: `, b(length(l.dist)), " against ", b(length(p.dist)), "."];
    return [...parts, ...tilt];
  }

  return { number, canonical, clean, setupKey, modelKey, noiseOf, shipped, presetName, PLATFORMS, RIGS, facts, PUSHES, createRun, preview, verdict, compare, length, windowCount, normal, sensed };
})();
if (typeof module !== "undefined") module.exports = Lab;
