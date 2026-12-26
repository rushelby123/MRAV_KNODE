// Run the page's quadrotor on one case and print everything as JSON.
const path = require("path");
const web = (f) => require(path.join(__dirname, "..", "web", f));
const H = web("hexarotor.js");
const Q = web("quadrotor.js");
const Lab = web("lab.js");
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = {};

if (input.kind === "flight") {
  const { params: p, gains, altitude, axes, setup, model, steps, push } = input;
  const believedParams = Q.believed(p, setup.errors);
  const dyn = Q.dynamics(believedParams);
  const real = Q.realDrone(p, setup.effects);
  const pilot = Q.autopilot(p, gains);
  real.reset(Q.initialState(axes, altitude));
  Object.assign(out, { believed: believedParams, state: [], command: [], wrench: [], voltage: [], soc: [], thrust: [], estimate: { mo: [], nemo: [] } });
  const residual = H.residualFunction(model);
  const held = (voltage) => (x, u, f) => residual(x, u, f, voltage);
  const lag = () => H.lagFilter(p, model.lag, Q.trim(believedParams));
  let voltage0 = null;
  const mo = H.observer(dyn, null, p.dt);
  let nemo = null;
  const filter = lag();
  for (let k = 0; k < steps; k++) {
    const x = [...real.state];
    const u = pilot(Q.reference(axes, altitude, k * p.dt), x);
    const w = H.pushAt(push, k * p.dt);
    out.state.push(x);
    out.command.push(u);
    out.wrench.push(w);
    out.voltage.push(real.voltage);
    out.soc.push(real.soc);
    out.thrust.push([...real.thrust]);
    if (voltage0 === null) {
      voltage0 = real.voltage;
      nemo = H.observer(dyn, held(voltage0), p.dt);
    }
    out.estimate.mo.push(mo.update(x, u));
    out.estimate.nemo.push(nemo.update(x, filter(u)));
    real.step(u, w);
  }
  // Free run of each model from the first state, on the same commands.
  out.free = {};
  for (const [name, r] of [["physics", null], ["learned", held(voltage0)]]) {
    const f = r ? lag() : (u) => u;
    let x = out.state[0];
    out.free[name] = out.command.slice(0, input.free).map((u) => (x = H.step(dyn, x, f(u), null, r, p.dt)));
  }
} else if (input.kind === "run") {
  const run = Lab.createRun(input.config);
  const voltages = [];
  for (let k = 0; k < input.steps; k++) {
    run.step();
    voltages.push([run.real.voltage, run.ghosts[run.ghosts.length - 1].voltage]);
  }
  out.numbers = run.numbers();
  out.voltages = voltages;
  out.commands = run.commands[run.commands.length - 1];
  out.history = run.history;
} else if (input.kind === "sweep") {
  const { params, setup, soc, offsets, model } = input;
  out.rows = Q.hoverSweep(params, setup, soc, H.residualFunction(model), offsets);
} else if (input.kind === "keys") {
  out.keys = input.setups.map(Lab.modelKey);
}
process.stdout.write(JSON.stringify(out));
