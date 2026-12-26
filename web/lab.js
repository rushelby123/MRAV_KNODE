// What the lab does, without the DOM: the setup and its key, the platforms, the running test
// (short prediction, free run, closed loop) and the verdict computed from it.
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
  const presetName = (presets, setup) => Object.keys(presets).find((n) => modelKey(presets[n]) === modelKey(setup)) || "custom";

  // --- Platforms: what the page offers to edit. The physics of each one is in RIGS below.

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
    quadrotor: {
      label: "Quadrotor with battery",
      errors: [
        { key: "mass", label: "Mass", unit: "kg", value: (p) => [p.mass], digits: 3 },
        { key: "inertia", label: "Inertia x, y, z", unit: "kg m²", value: (p) => [p.jx, p.jy, p.jz], digits: 4 },
        { key: "arm", label: "Arm length", unit: "m", value: (p) => [p.arm], digits: 4 },
        { key: "c_t", label: "Torque coefficient c_t (largest rotor torque)", unit: "N m", value: (p) => [p.max_thrust * p.torque_ratio], digits: 4 },
        { key: "c_f", label: "Thrust coefficient c_f (largest rotor thrust)", unit: "N", value: (p) => [p.max_thrust], digits: 3 },
      ],
      effects: [
        { key: "battery", label: "Battery (voltage drops as it drains)", unit: "on/off", start: 1, toggle: true },
        { key: "quadratic_thrust", label: "Quadratic thrust curve", unit: "0 to 1", start: 1, min: 0, max: 1, step: 0.1 },
        { key: "saturation", label: "Command limits", unit: "on/off", start: 1, toggle: true },
        { key: "air_drag", label: "Air drag", unit: "N s/m", start: 0.1, min: 0, max: 0.5, step: 0.05 },
        { key: "rotor_friction", label: "Rotor friction", unit: "of rotor wrench", start: 0.1, min: 0, max: 0.3, step: 0.01 },
        { key: "motor_lag", label: "Motor lag", unit: "s", start: 0.03, min: 0, max: 0.2, step: 0.005 },
        { key: "payload", label: "Unknown payload", unit: "kg", start: 0.2, min: 0, max: 0.5, step: 0.05 },
        { key: "wind", label: "Steady wind along x", unit: "N", start: 0.5, min: -2, max: 2, step: 0.25 },
      ],
    },
  };

  const DRIFT_LIMIT = 2; // m, where a free run stops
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
  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const angle = (a, b) =>
    (2 * Math.acos(Math.min(1, Math.abs(a[6] * b[6] + a[7] * b[7] + a[8] * b[8] + a[9] * b[9]))) * 180) / Math.PI;
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  // How many finished predictions the numbers average: about two seconds, at least three.
  const windowCount = (horizon) => Math.min(20, Math.max(3, Math.round(2 / horizon)));

  // One test on one platform. `step()` advances one sample (4 ms).
  //   config: { params, gains, altitude, axes, setup, model (exported dict or null), test, horizon,
  //             observers (default true), drain (time-lapse of the battery, default 1) }
  // A model that asks for the voltage gets the one measured on the real drone when its prediction
  // starts, held until it restarts: no information from the future. The observer and the chart of
  // the missing wrench work sample by sample, so they get the voltage of that sample.
  function createRun(config) {
    const { params, gains, altitude, axes, setup, model = null, test = "short", horizon = 0.5 } = config;
    const rig = RIGS[setup.platform || "hexarotor"];
    const dt = params.dt;
    const believedParams = rig.believed(params, setup.errors || {});
    const dynamics = rig.dynamics(believedParams);
    const real = rig.realDrone(params, setup.effects || {});
    real.drainRate = config.drain || 1;
    real.reset(rig.initialState(axes, altitude));
    const pilot = rig.autopilot(params, gains);
    const residual = model ? H.residualFunction(model) : null;
    const lagged = () => H.lagFilter(params, model && model.lag, rig.trim(believedParams));
    const filter = lagged();
    const ghosts = [{ key: "physics", filtered: false }];
    if (model) ghosts.push({ key: "learned", filtered: true });
    for (const g of ghosts) {
      g.state = [...real.state];
      g.voltage = real.voltage;
      g.residual = g.key === "learned" ? (x, u, f) => residual(x, u, f, g.voltage) : null;
      g.trail = [];
      g.finished = []; // short prediction: {dist, angle} at the end of each horizon
      g.recent = []; // free and closed: the same, sample by sample
      g.command = rig.trim(params);
      if (test === "closed") {
        g.pilot = rig.autopilot(params, gains);
        g.filter = g.filtered ? lagged() : (u) => u;
      }
    }
    let measured = real.voltage;
    const now = model && ((x, u, f) => residual(x, u, f, measured));
    const watch = config.observers === false ? [] : [
      { key: "physics", observer: H.observer(dynamics, null, dt), lag: false },
      ...(model ? [{ key: "learned", observer: H.observer(dynamics, now, dt), lag: true }] : []),
    ];
    const samples = Math.max(1, Math.round(horizon / dt));
    const run = {
      k: 0, t: 0, dt, test, horizon, samples, model, dynamics, real, ghosts,
      command: rig.trim(params),
      push: [], wrench: [0, 0, 0, 0, 0, 0], estimates: {}, history: [], stopped: null, pushes: 0,
      commands: [], // mean command of the real drone and of each ghost, over the last second
      reference: null,

      // Push the real drone, starting now.
      pushNow() {
        run.push.push({ start: run.t, ...rig.pushes[run.pushes++ % rig.pushes.length] });
      },
      pushing: (tail = 0) => run.push.some((p) => run.t >= p.start && run.t <= p.start + p.duration + tail),

      step() {
        if (run.stopped) return;
        const t = run.k * dt;
        const ref = rig.reference(axes, altitude, t);
        const x = [...real.state];
        const u = pilot(ref, x);
        const wrench = H.pushAt(run.push, t);
        const uLag = filter(u);
        measured = real.voltage;
        for (const w of watch) run.estimates[w.key] = w.observer.update(x, w.lag ? uLag : u);
        const record = run.k % 5 === 0;
        // The learned residual is asked without the push: predictions are not told about it.
        const learnedNow = record && model ? residual(x, uLag, null, measured) : null;

        real.step(u, wrench);
        if (record) {
          const seen = model ? uLag : u;
          run.history.push({ t, true: H.missingWrench(dynamics, x, real.acceleration, seen, wrench), learned: learnedNow });
        }
        while (run.history.length && run.history[0].t < t - 8) run.history.shift();

        for (const g of ghosts) {
          if (test === "closed") {
            g.command = g.pilot(ref, g.state);
            g.state = H.step(dynamics, g.state, g.filter(g.command), null, g.residual, dt);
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
        run.commands.push({ real: mean(u), ...Object.fromEntries(ghosts.map((g) => [g.key, mean(g.command)])) });
        if (run.commands.length > 250) run.commands.shift();

        for (const g of ghosts) {
          const error = { dist: distance(g.state, real.state), angle: angle(g.state, real.state) };
          if (run.k % 8 === 0) g.trail.push(g.state.slice(0, 3));
          if (g.trail.length > 60) g.trail.shift();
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

  return { number, canonical, clean, setupKey, modelKey, presetName, PLATFORMS, RIGS, DRIFT_LIMIT, PUSHES, createRun, verdict, compare, length, windowCount };
})();
if (typeof module !== "undefined") module.exports = Lab;
