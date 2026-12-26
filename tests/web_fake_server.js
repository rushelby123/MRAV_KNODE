// A stand-in for `knode-lab`, for checking the page's server features in a browser.
//     node tests/web_fake_server.js [port]
// It "trains" for three seconds and returns the shipped linear model relabelled with the setup.
const http = require("http");
const fs = require("fs");
const path = require("path");
const Lab = require(path.join(__dirname, "..", "web", "lab.js"));
const web = path.join(__dirname, "..", "web");
const base = JSON.parse(fs.readFileSync(path.join(web, "models", "MG-1.linear.json"), "utf8"));
const runs = new Map();
let job = null;

function status() {
  const step = Math.min(30, Math.floor((Date.now() - job.started) / 100));
  if (job.state === "running" && step === 30) {
    job.state = "done";
    const hash = "fake" + runs.size;
    runs.set(hash, {
      ...base, temporary: false, setup: job.setup, key: Lab.setupKey(job.setup), model: job.model,
      hash, seconds: 3, commit: "fake",
    });
    job.hash = hash;
  }
  return {
    state: job.state, hash: job.hash, error: null,
    progress: { phase: "least squares", step, steps: 30, loss: 1 / (step + 1), physics_loss: 1, elapsed: step / 10 },
  };
}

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
      return send(200, runs.get(id));
    }
    if (what === "runs") return send(200, [...runs.values()]);
    if (what === "runs.csv") return send(200, "hash\n" + url.searchParams.getAll("hash").join("\n"), "text/csv");
    if (what === "runs.json") return send(200, url.searchParams.getAll("hash").map((h) => runs.get(h)));
    if (what === "model") {
      const found = [...runs.values()].find((r) => r.key === url.searchParams.get("key") && r.model === url.searchParams.get("model"));
      return found ? send(200, found) : send(404, { error: "no such model" });
    }
    if (what === "train") {
      if (job && job.state === "running") return send(409, { error: "a job is already running" });
      job = { ...JSON.parse(body), state: "running", started: Date.now(), id: "j1" };
      return send(200, { job: job.id });
    }
    if (what === "jobs" && job && id === job.id) {
      if (action === "stop") job.state = "stopped";
      return send(200, status());
    }
    return send(404, { error: "not found" });
  });
}).listen(Number(process.argv[2] || 8765), "127.0.0.1");
