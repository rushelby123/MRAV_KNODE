// Evaluate the network exported to the page and print its output as JSON.
const path = require("path");
const P = require(path.join(__dirname, "..", "web", "physics.js"));
const { data, x, u, z } = JSON.parse(require("fs").readFileSync(0, "utf8"));
const model = new P.HybridModel(data.params, data.network);
console.log(JSON.stringify(x.map((state, i) => {
  model.voltage = z[i][0];
  return model.residual(state, u[i]);
})));
