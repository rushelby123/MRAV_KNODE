// What the lab does, without the DOM: the setup and its key, the platforms, the running test
// (short prediction, free run, closed loop) and the verdict computed from it.
const Lab = (() => {
  const H = typeof Hexa !== "undefined" ? Hexa : require("./hexarotor.js");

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
  const presetName = (presets, setup) => Object.keys(presets).find((n) => setupKey(presets[n]) === setupKey(setup)) || "custom";

  // --- Platforms. A second platform adds an entry here (and its physics), nothing in the page logic.

  const PLATFORMS = {
    hexarotor: {
      label: "Thesis hexarotor",
      errors: [
        { key: "mass", label: "Mass", unit: "kg", value: (p) => [p.mass], digits: 3 },
        { key: "inertia", label: "Inertia x, y, z", unit: "kg m²", value: (p) => [p.jx, p.jy, p.jz], digits: 4 },
        { key: "tilt", label: "Rotor tilt", unit: "rad", value: (p) => [p.tilt], digits: 4 },
        { key: "arm", label: "Arm length", unit: "m", value: (p) => [p.arm], digits: 4 },
        { key: "c_t", label: "Torque coefficient c_t", unit: "", value: (p) => [p.c_t], digits: 5 },
        { key: "c_f", label: "Thrust coefficient c_f", unit: "", value: (p) => [p.c_f], digits: 6 },
      ],
      effects: [
        { key: "air_drag", label: "Air drag", unit: "N s/m", start: 0.1, min: 0, max: 1, step: 0.05 },
        { key: "rotor_friction", label: "Rotor friction", unit: "of rotor wrench", start: 0.1, min: 0, max: 0.5, step: 0.01 },
        { key: "saturation", label: "Thrust limits", unit: "on/off", start: 1, toggle: true },
        { key: "motor_lag", label: "Motor lag", unit: "s", start: 0.05, min: 0, max: 0.2, step: 0.005 },
        { key: "payload", label: "Unknown payload", unit: "kg", start: 0.3, min: 0, max: 1, step: 0.05 },
        { key: "wind", label: "Steady wind along x", unit: "N", start: 2, min: -5, max: 5, step: 0.5 },
      ],
    },
  };

  const DRIFT_LIMIT = 2; // m, where a free run stops
  const PUSHES = [
    { duration: 1.5, wrench: [4, 0, 0, 0, 0, 0.15] },
    { duration: 1.5, wrench: [0, -4, 0, 0.15, 0, 0] },
    { duration: 1.5, wrench: [0, 0, 5, 0, -0.15, 0] },
  ];

  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const angle = (a, b) =>
    (2 * Math.acos(Math.min(1, Math.abs(a[6] * b[6] + a[7] * b[7] + a[8] * b[8] + a[9] * b[9]))) * 180) / Math.PI;
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  // How many finished predictions the numbers average: about two seconds, at least three.
  const windowCount = (horizon) => Math.min(20, Math.max(3, Math.round(2 / horizon)));

  // One test on the hexarotor. `step()` advances one sample (4 ms).
  //   config: { params, altitude, axes, setup, model (exported dict or null), test, horizon,
  //             observers (default true) }
  function createRun(config) {
    const { params, altitude, axes, setup, model = null, test = "short", horizon = 0.5 } = config;
    const dt = params.dt;
    const believedParams = H.believed(params, setup.errors || {});
    const dynamics = H.dynamics(believedParams);
    const real = H.realDrone(params, setup.effects || {});
    real.reset(H.initialState(axes, altitude));
    const pilot = H.autopilot(params);
    const residual = model ? H.residualFunction(model) : null;
    const filter = H.lagFilter(params, model && model.lag);
    const ghosts = [{ key: "physics", residual: null, filtered: false }];
    if (model) ghosts.push({ key: "learned", residual, filtered: true });
    for (const g of ghosts) {
      g.state = [...real.state];
      g.trail = [];
      g.finished = []; // short prediction: {dist, angle} at the end of each horizon
      g.recent = []; // free and closed: the same, sample by sample
      g.command = Array(6).fill(H.hoverThrust(params));
      g.filter = test === "closed" ? H.lagFilter(params, g.filtered && model ? model.lag : null) : null;
    }
    const watch = config.observers === false ? [] : [
      { key: "physics", observer: H.observer(dynamics, null, dt), lag: false },
      ...(model ? [{ key: "learned", observer: H.observer(dynamics, residual, dt), lag: true }] : []),
    ];
    const samples = Math.max(1, Math.round(horizon / dt));
    const run = {
      k: 0, t: 0, dt, test, horizon, samples, model, dynamics, real, ghosts,
      command: Array(6).fill(H.hoverThrust(params)),
      push: [], wrench: [0, 0, 0, 0, 0, 0], estimates: {}, history: [], stopped: null, pushes: 0,
      reference: null,

      // Push the real drone, starting now.
      pushNow() {
        run.push.push({ start: run.t, ...PUSHES[run.pushes++ % PUSHES.length] });
      },
      pushing: (tail = 0) => run.push.some((p) => run.t >= p.start && run.t <= p.start + p.duration + tail),

      step() {
        if (run.stopped) return;
        const t = run.k * dt;
        const ref = H.reference(axes, altitude, t);
        const x = [...real.state];
        const u = pilot(ref, x);
        const wrench = H.pushAt(run.push, t);
        const uLag = filter(u);
        for (const w of watch) run.estimates[w.key] = w.observer.update(x, w.lag ? uLag : u);
        const record = run.k % 5 === 0 && model;
        // The learned residual is asked without the push: predictions are not told about it.
        const learnedNow = record ? residual(x, uLag, null) : null;

        real.step(u, wrench);
        if (record) {
          run.history.push({ t, true: H.missingWrench(dynamics, x, real.acceleration, uLag, wrench), learned: learnedNow });
        } else if (run.k % 5 === 0) {
          run.history.push({ t, true: H.missingWrench(dynamics, x, real.acceleration, u, wrench), learned: null });
        }
        while (run.history.length && run.history[0].t < t - 8) run.history.shift();

        for (const g of ghosts) {
          if (test === "closed") {
            g.command = pilot(ref, g.state);
            const input = g.filter(g.command);
            g.state = H.step(dynamics, g.state, input, null, g.residual, dt);
          } else {
            g.command = u;
            g.state = H.step(dynamics, g.state, g.filtered ? uLag : u, null, g.residual, dt);
          }
        }
        run.k += 1;
        run.t = run.k * dt;
        run.command = u;
        run.wrench = wrench;
        run.reference = ref;

        for (const g of ghosts) {
          const error = { dist: distance(g.state, real.state), angle: angle(g.state, real.state) };
          if (run.k % 8 === 0) g.trail.push(g.state.slice(0, 3));
          if (g.trail.length > 60) g.trail.shift();
          if (test === "short") {
            if (run.k % samples === 0) {
              g.finished.push(error);
              if (g.finished.length > windowCount(horizon)) g.finished.shift();
              g.state = [...real.state];
              g.trail = [];
            }
          } else {
            g.recent.push(error);
            if (g.recent.length > (test === "closed" ? 1000 : 1)) g.recent.shift();
          }
        }
        if (test === "free") {
          const worst = ghosts.map((g) => ({ g, d: g.recent[g.recent.length - 1].dist })).sort((a, b) => b.d - a.d)[0];
          if (!(worst.d < DRIFT_LIMIT)) run.stopped = { why: "drift", ghost: worst.g.key, t: run.t };
        }
        if (!(real.state[2] > 0.05)) run.stopped = { why: "ground", t: run.t };
      },

      // {physics: {dist, angle} | null, learned: ..., count}
      numbers() {
        const out = { count: 0 };
        for (const g of ghosts) {
          const list = test === "short" ? g.finished : g.recent;
          out[g.key] = list.length ? { dist: mean(list.map((e) => e.dist)), angle: mean(list.map((e) => e.angle)) } : null;
          out.count = Math.max(out.count, list.length);
        }
        return out;
      },
    };
    return run;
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
  function verdict({ test, horizon, numbers, name, stopped, seconds }) {
    const p = numbers.physics, l = numbers.learned;
    const b = (text) => ({ b: text });
    if (!p) return ["Measuring: the first prediction has not reached its end yet."];
    const winner = l && compare(p.dist, l.dist);
    const tilt = l && winner !== "physics" && l.angle > 1.05 * p.angle && l.angle > 0.05
      ? [` Its attitude is worse, though: ${l.angle.toFixed(2)}° against ${p.angle.toFixed(2)}°.`] : [];
    const start = test === "short" ? `Over the next ${horizon} s`
      : test === "free" ? `After ${seconds.toFixed(1)} s without correction` : "Flying itself, over the last seconds,";
    const miss = test === "closed" ? "stays off by" : "misses by";
    if (!l) return [`${start} the physics ${miss} `, b(length(p.dist)), `. No learned model is shown for this setup.`];
    let parts;
    if (winner === "learned") parts = [`${start} the physics ${miss} `, b(length(p.dist)), `, ${name} by `, b(length(l.dist)), "."];
    else if (winner === "physics") parts = [`${start} ${name} ${miss} `, b(length(l.dist)), ", more than the physics (", b(length(p.dist)), "). ", b("Here it makes things worse.")];
    else parts = [`${start} ${name} and the physics are about even: `, b(length(l.dist)), " against ", b(length(p.dist)), "."];
    if (stopped && stopped.why === "drift") parts.push(" The run has stopped.");
    return [...parts, ...tilt];
  }

  return { number, canonical, clean, setupKey, presetName, PLATFORMS, DRIFT_LIMIT, PUSHES, createRun, verdict, compare, length, windowCount };
})();
if (typeof module !== "undefined") module.exports = Lab;
