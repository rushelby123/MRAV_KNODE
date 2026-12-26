// Run the page's hexarotor on one case and print everything as JSON.
const path = require("path");
const web = (f) => require(path.join(__dirname, "..", "web", f));
const H = web("hexarotor.js");
const Lab = web("lab.js");
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = {};

if (input.kind === "flight") {
  const { params: p, altitude, axes, setup, models, steps, push } = input;
  const dyn = H.dynamics(H.believed(p, setup.errors));
  const real = H.realDrone(p, setup.effects);
  const pilot = H.autopilot(p);
  real.reset(H.initialState(axes, altitude));
  const watch = { mo: H.observer(dyn, null, p.dt) };
  for (const [name, m] of Object.entries(models)) watch[name] = H.observer(dyn, H.residualFunction(m), p.dt);
  const lags = Object.fromEntries(Object.entries(models).map(([n, m]) => [n, H.lagFilter(p, m.lag)]));
  Object.assign(out, { state: [], command: [], wrench: [], estimate: {}, inputs: {} });
  for (let k = 0; k < steps; k++) {
    const x = [...real.state];
    const u = pilot(H.reference(axes, altitude, k * p.dt), x);
    const w = H.pushAt(push, k * p.dt);
    out.state.push(x);
    out.command.push(u);
    out.wrench.push(w);
    for (const name of Object.keys(watch)) {
      const seen = lags[name] ? lags[name](u) : u;
      if (lags[name]) (out.inputs[name] ||= []).push(seen);
      (out.estimate[name] ||= []).push(watch[name].update(x, seen));
    }
    real.step(u, w);
  }
  // Free run of every model from the first state, on the same commands.
  out.free = {};
  for (const [name, m] of Object.entries({ physics: null, ...models })) {
    const residual = m && H.residualFunction(m);
    const filter = H.lagFilter(p, m && m.lag);
    let x = out.state[0];
    out.free[name] = out.command.slice(0, input.free).map((u) => (x = H.step(dyn, x, filter(u), null, residual, p.dt)));
  }
} else if (input.kind === "run") {
  const run = Lab.createRun(input.config);
  for (let k = 0; k < input.steps; k++) run.step();
  out.numbers = run.numbers();
  out.state = run.real.state;
  out.ghosts = Object.fromEntries(run.ghosts.map((g) => [g.key, g.state]));
  out.stopped = run.stopped;
  out.history = run.history;
} else if (input.kind === "keys") {
  out.keys = input.setups.map(Lab.setupKey);
  out.verdicts = input.verdicts.map((v) => Lab.verdict(v).map((x) => (typeof x === "string" ? x : x.b)).join(""));
}
process.stdout.write(JSON.stringify(out));
