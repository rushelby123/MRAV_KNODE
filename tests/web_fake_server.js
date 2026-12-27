// A stand-in for `knode-lab`, for checking the training tab of the page in a browser.
//     node tests/web_fake_server.js [port, 0 for a free one]
// It prints the port.
// It "trains" for two seconds and gives back the shipped model of "Wrong parameters" of the kind
// asked for, relabelled with the setup. A setup with a wind of 5 N "cannot be flown".
const http = require("http");
const fs = require("fs");
const path = require("path");
const web = path.join(__dirname, "..", "web");
const shipped = (kind) => JSON.parse(fs.readFileSync(path.join(web, "models", `wrong-parameters.${kind}.json`), "utf8"));
const runs = new Map();
const LAST = 20;
let job = null, jobs = 0;

function status() {
  const step = Math.min(LAST, Math.floor((Date.now() - job.started) / 100));
  if (job.state === "running" && job.setup.effects.wind === 5) Object.assign(job, { state: "failed", error: "this setup cannot be flown" });
  if (job.state === "running" && step === LAST) {
    const hash = (runs.size + 1).toString(16).padStart(12, "0");
    runs.set(hash, { ...shipped(job.model), setup: job.setup, hash, seconds: 2, commit: "fake", data: { source: "generated", noise: job.noise, seed: 0 } });
    Object.assign(job, { state: "done", hash });
  }
  return {
    state: job.state, hash: job.hash ?? null, error: job.error ?? null,
    progress: { phase: "horizon 0", step, steps: LAST, loss: 1 / (step + 1), physics_loss: 1, elapsed: step / 10 },
  };
}
const listed = ({ hash, setup, model, seed, seconds, metrics, commit, version, data, name = "" }) => ({ hash, name, setup, model, seed, seconds, metrics, commit, version, noise: data.noise });

http.createServer((req, res) => {
  const url = new URL(req.url, "http://127.0.0.1");
  let body = "";
  req.on("data", (chunk) => (body += chunk));
  req.on("end", () => {
    const send = (code, value, type = "application/json") => {
      res.writeHead(code, { "Content-Type": type });
      res.end(type === "application/json" ? JSON.stringify(value) : value);
    };
    const [, api, what, id, action] = url.pathname.split("/");
    if (url.pathname === "/") return send(200, fs.readFileSync(path.join(web, "index.html")), "text/html");
    if (api !== "api") return send(404, { error: "not found" });
    if (what === "status") return send(200, { lab: true, commit: "fake", models: ["linear", "linear+network", "paper"] });
    if (what === "runs" && req.method === "PATCH") {
      runs.get(id).name = JSON.parse(body).name;
      return send(200, listed(runs.get(id)));
    }
    if (what === "runs") return send(200, [...runs.values()].map(listed));
    if (what === "runs.csv") return send(200, "hash\n" + url.searchParams.getAll("hash").join("\n"), "text/csv");
    if (what === "runs.json") return send(200, url.searchParams.getAll("hash").map((h) => runs.get(h)));
    if (what === "model") {
      const found = runs.get(url.searchParams.get("hash"));
      return found ? send(200, found) : send(404, { error: "no such run" });
    }
    if (what === "train") {
      if (job && job.state === "running") return send(409, { error: "a job is already running" });
      job = { ...JSON.parse(body), state: "running", started: Date.now(), id: `a${++jobs}` };
      return send(200, { job: job.id });
    }
    if (what === "jobs" && job && id === job.id) {
      if (action === "stop") job.state = "stopped";
      return send(200, status());
    }
    return send(404, { error: "not found" });
  });
}).listen(Number(process.argv[2] || 8765), "127.0.0.1", function () { console.log(this.address().port); });
