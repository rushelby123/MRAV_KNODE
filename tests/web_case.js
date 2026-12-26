// Fly one case with the page's physics and print the states as JSON.
const path = require("path");
const P = require(path.join(__dirname, "..", "web", "physics.js"));
const { data, model, maneuver, soc, steps } = JSON.parse(require("fs").readFileSync(0, "utf8"));
const sim = new P.Simulator(new P[model](data.params));
const controller = new P.Controller(data.params, data.gains);
const ref = (k) => P.reference(data.maneuvers[maneuver], data.altitude, k * data.params.dt);
sim.reset(ref(0), soc);
const rows = [];
for (let k = 0; k < steps; k++) {
  const u = controller.command(ref(k), sim);
  rows.push([...sim.pos, ...sim.vel, ...sim.quat, ...sim.omega, ...u, sim.model.voltage, sim.model.soc]);
  sim.step(u);
}
console.log(JSON.stringify(rows));
