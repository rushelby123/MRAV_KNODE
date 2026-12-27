// "Train your own": edit a setup, train a model for it on the local lab, keep and compare the runs.
// app.js creates it when the tab is opened for the first time, and shares its helpers through `app`.
// Data never goes through innerHTML.
const Trainer = {
  create(app) {
    "use strict";
    const { $, node, fillTable, KINDS, colourVar, sameFlights, noiseOf, newtons } = app;
    const SETUPS = [...DATA.experiments, ...DATA.starts];
    // Measured with the lab on a laptop (Core i7-1355U, no GPU), flights and test included: 5 to 7 s
    // for the linear fit, 52 to 92 s for a network.
    const EXPECTED = { linear: "about 10 seconds", paper: "one to two minutes", "linear+network": "one to two minutes" };
    const PHASES = { flights: "flying the training flights", lag: "looking for the motor lag" };
    const server = { lab: false, runs: [], job: null };
    const fetched = new Map(); // hash -> model of a run of the lab
    const chosen = new Set(); // hashes of the runs to compare
    let setup = null, timer = null;

    const button = (text, onclick, attrs) => node("button", text, { type: "button", onclick, ...attrs });
    const platform = () => Lab.PLATFORMS[setup.platform];
    const setupName = (s) => SETUPS.find((e) => Lab.modelKey(e.setup) === Lab.modelKey(s))?.name
      || `Custom ${s.platform === "quadrotor" ? "quadrotor" : "hexarotor"}`;

    // ---------- the lab, if there is one ----------
    async function api(path, options) {
      const response = await fetch(path, options);
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.error || `the lab answered ${response.status}`);
      return body;
    }
    const send = (method, path, body) => api(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    async function connect() {
      // Opened as a file, there is nothing to ask.
      if (location.protocol.startsWith("http")) {
        server.lab = await api("api/status").then((s) => !!s.lab, () => false);
        await loadRuns();
      }
      draw();
    }
    async function loadRuns() {
      if (server.lab) await api("api/runs").then((runs) => { server.runs = runs; }, (error) => complain(error.message));
    }
    function complain(message) {
      $("trainError").textContent = message;
      $("trainError").hidden = !message;
    }

    // ---------- the trained models of a setup ----------
    const isOld = (r) => (r.version ?? 1) !== DATA.version[r.setup.platform] && r.model !== "thesis";
    // [trained on clean data, with sensor noise], by kind: the newest run of the lab, or the model
    // shipped with the page.
    function known(of) {
      const found = app.shipped(of), key = Lab.modelKey(of);
      for (const r of server.runs) if (!isOld(r) && Lab.modelKey(r.setup) === key) found[noiseOf(r)][r.model] = r;
      return found;
    }
    async function load(r) {
      if ("nets" in r) return r;
      if (!fetched.has(r.hash)) fetched.set(r.hash, await api("api/model?hash=" + encodeURIComponent(r.hash)));
      return fetched.get(r.hash);
    }
    // Put the setup among the cards of the first two tabs. `picked`: a run to use for its kind.
    async function publish(of, picked) {
      const records = known(of);
      if (picked) records[noiseOf(picked)][picked.model] = picked;
      const fixed = app.experiments.find((e) => e.id !== "mine" && Lab.modelKey(e.setup) === Lab.modelKey(of));
      const own = records.some((set) => Object.values(set).some((r) => !("nets" in r)));
      if (fixed && !own) return fixed;
      const models = [];
      for (const set of records) models.push(Object.fromEntries(await Promise.all(Object.entries(set).map(async ([k, r]) => [k, await load(r)]))));
      const known_ = SETUPS.find((e) => Lab.modelKey(e.setup) === Lab.modelKey(of));
      const drone = of.platform === "quadrotor" ? "Quadrotor" : "Hexarotor";
      return app.addMine({ setup: structuredClone(of), models, about: `${drone}. ${known_ ? known_.name : "Your setup"}.` });
    }
    async function open(tab, of, picked) {
      try {
        const experiment = await publish(of, picked);
        const set = Object.keys(experiment.models[0]).length ? experiment.models[0] : experiment.models[1];
        const kind = picked?.model || (set[$("trainModel").value] ? $("trainModel").value : Object.keys(KINDS).find((k) => set[k]));
        app.show(experiment, kind, tab);
      } catch (error) {
        complain("Could not open the model: " + error.message);
      }
    }

    // ---------- 1 and 2: the setup ----------
    function use(next) {
      const other = !setup || setup.platform !== next.platform;
      setup = structuredClone(next);
      complain("");
      if (other) buildControls();
      draw();
    }
    function changed(editing) {
      complain("");
      syncSetup(editing);
      clearTimeout(timer);
      timer = setTimeout(draw, 150);
    }
    const percent = (v) => Math.round(v * 1000) / 10;
    const units = (spec) => (spec.unit ? " " + spec.unit : "");
    const values = (spec, params) => spec.value(params).map((v) => v.toFixed(spec.digits)).join(", ") + units(spec);

    // Error table and switches of the platform.
    function buildControls() {
      const head = node("tr");
      for (const h of ["Parameter", "True value", "Error (%)", "Model believes"]) head.append(node("th", h));
      $("errors").replaceChildren(head);
      $("effects").replaceChildren();
      for (const spec of platform().errors) {
        const slider = node("input", undefined, { type: "range", min: -50, max: 50, step: 0.5, id: "slide-" + spec.key });
        const field = node("input", undefined, { type: "number", min: -90, max: 200, step: 0.5, id: "error-" + spec.key });
        slider.setAttribute("aria-label", `Error on ${spec.label}, slider`);
        field.setAttribute("aria-label", `Error on ${spec.label}, percent`);
        const set = (value) => {
          setup.errors = { ...setup.errors, [spec.key]: Math.min(Math.max(value, -90), 200) / 100 };
          changed(spec.key);
        };
        slider.oninput = () => set(Number(slider.value));
        field.oninput = () => { if (field.value !== "" && Number.isFinite(Number(field.value))) set(Number(field.value)); };
        const cell = node("div", undefined, { className: "errorcell" }), td = node("td"), tr = node("tr");
        cell.append(slider, field);
        td.append(cell);
        tr.append(node("td", spec.label), node("td", values(spec, DATA[setup.platform].params)), td, node("td", "", { id: "believes-" + spec.key }));
        $("errors").append(tr);
      }
      for (const spec of platform().effects) {
        const row = node("div", undefined, { className: "switch" });
        const on = node("input", undefined, { type: "checkbox", id: "on-" + spec.key });
        let field = node("span", "");
        const set = (value) => {
          setup.effects = { ...setup.effects, [spec.key]: value };
          changed();
        };
        if (!spec.toggle) {
          field = node("span", undefined, { className: "row" });
          const input = node("input", undefined, { type: "number", min: spec.min, max: spec.max, step: spec.step, id: "value-" + spec.key, value: spec.start });
          input.setAttribute("aria-label", `${spec.label}, strength in ${spec.unit}`);
          input.oninput = () => {
            const v = Number(input.value);
            if (input.value !== "" && v >= spec.min && v <= spec.max) set(v);
          };
          field.append(input, node("span", spec.unit, { className: "small muted" }));
        }
        on.onchange = () => set(!on.checked ? 0 : spec.toggle ? 1 : Number($("value-" + spec.key).value) || spec.start);
        row.append(on, node("label", spec.label, { htmlFor: "on-" + spec.key }), field);
        $("effects").append(row);
      }
      for (const n of $("lab").querySelectorAll("[data-only]")) n.hidden = n.dataset.only !== setup.platform;
    }
    function syncSetup(editing) {
      const { errors = {}, effects = {} } = setup;
      const believes = Lab.RIGS[setup.platform].believed(DATA[setup.platform].params, errors);
      for (const spec of platform().errors) {
        const value = percent(errors[spec.key] || 0);
        $("slide-" + spec.key).value = value;
        if (editing !== spec.key || document.activeElement !== $("error-" + spec.key)) $("error-" + spec.key).value = value;
        $("believes-" + spec.key).textContent = values(spec, believes);
      }
      for (const spec of platform().effects) {
        const value = effects[spec.key] || 0;
        $("on-" + spec.key).checked = value !== 0;
        if (!spec.toggle && value !== 0 && document.activeElement !== $("value-" + spec.key)) $("value-" + spec.key).value = value;
      }
      const same = SETUPS.find((e) => Lab.modelKey(e.setup) === Lab.modelKey(setup));
      for (const b of $("starts").children) b.setAttribute("aria-pressed", String(b.dataset.id === same?.id));
      $("moreStarts").value = DATA.starts.some((e) => e === same) ? same.id : "";
    }

    // ---------- 3: training ----------
    // The charge at takeoff is not part of the problem (see Lab.modelKey).
    function clean() {
      const own = Lab.clean(setup);
      if (own.effects.battery) own.effects.battery = 1;
      return own;
    }
    async function train() {
      const kind = $("trainModel").value, noise = $("trainNoise").checked ? 1 : 0, own = clean();
      // Every model comes with a linear fit of the same setup, to be compared with.
      const kinds = kind === "linear" || known(own)[noise].linear ? [kind] : ["linear", kind];
      const job = (server.job = { setup: own, noise, kinds, at: 0, id: null, stopping: false });
      complain("");
      draw();
      $("stop").focus();
      try {
        for (; job.at < kinds.length && !job.stopping; job.at++) {
          job.id = (await send("POST", "api/train", { setup: own, model: kinds[job.at], seed: 0, noise })).job;
          const answer = await follow(job);
          if (answer.state === "failed") throw new Error(answer.error || "unknown error");
        }
      } catch (error) {
        complain("Training failed. " + error.message[0].toUpperCase() + error.message.slice(1));
      }
      server.job = null;
      await loadRuns();
      // The setup takes its place among the cards of the first two tabs, without leaving this one.
      if (Object.keys(known(own)[noise]).length) await publish(own).catch((error) => complain(error.message));
      draw();
      ($("lab").hidden ? null : $("result").hidden ? $("train") : $("openPredict"))?.focus();
    }
    async function follow(job) {
      for (;;) {
        if (job.stopping) await send("POST", `api/jobs/${encodeURIComponent(job.id)}/stop`, {}).catch(() => {});
        const answer = await api("api/jobs/" + encodeURIComponent(job.id));
        if (answer.state !== "running") return answer;
        showProgress(job, answer.progress || {});
        await new Promise((done) => setTimeout(done, 500));
      }
    }
    function showProgress(job, p) {
      const part = p.steps ? Math.min(p.step / p.steps, 1) : 0, elapsed = Number(p.elapsed || 0);
      $("bar").value = part;
      const what = `${job.kinds.length > 1 ? `${job.at + 1} of ${job.kinds.length}, ` : ""}${KINDS[job.kinds[job.at]].name.toLowerCase()}`;
      const left = !PHASES[p.phase] && part > 0.05 ? `, about ${Math.max(1, Math.round((elapsed * (1 - part)) / part))} s left` : "";
      const loss = Number.isFinite(p.loss) ? ` Loss ${p.loss.toExponential(1)}, physics alone ${Number(p.physics_loss).toExponential(1)}.` : "";
      $("progress").textContent = job.stopping ? "Stopping…" : `${what}: ${PHASES[p.phase] || "training"}, ${elapsed.toFixed(0)} s${left}.${loss}`;
    }
    function drawTraining() {
      const job = server.job, kind = $("trainModel").value;
      $("offline").hidden = server.lab;
      $("train").disabled = !server.lab || !!job;
      $("train").hidden = !!job;
      $("stop").hidden = $("bar").hidden = !job;
      $("progress").textContent = job ? "Starting…" : "";
      $("expected").textContent = job ? `Training for: ${setupName(job.setup)}` : `Expected time: ${EXPECTED[kind]}, on this computer's processor.`;
    }
    // What is already trained for the setup on screen.
    function drawResult() {
      const [plain, withNoise] = known(setup), noise = $("trainNoise").checked ? 1 : 0;
      const set = [plain, withNoise][noise], kind = $("trainModel").value;
      const kinds = [kind, "linear"].filter((k, i, all) => set[k]?.metrics?.free?.model?.position && all.indexOf(k) === i);
      $("result").hidden = !kinds.length || !!server.job;
      if ($("result").hidden) return;
      const base = set[kinds[0]].metrics, last = base.horizons.length - 1;
      const position = [`physics ${Lab.length(base.free.physics.position[last])}`, ...kinds.map((k) => `${KINDS[k].name.toLowerCase()} ${Lab.length(set[k].metrics.free.model.position[last])}`)];
      const force = [`MO ${newtons(base.observer.wrench.physics.force)}`, ...kinds.map((k) => `NeMO (${KINDS[k].tag}) ${newtons(set[k].metrics.observer.wrench.model.force)}`)];
      $("resultText").textContent = `Trained${noise ? " with sensor noise" : ""} for this setup. Position error on test flights after ${base.horizons[last]} s: ${position.join(", ")}. Error of the estimated push: ${force.join(", ")}.`;
    }

    // ---------- runs ----------
    const rows = () => (server.lab ? server.runs : DATA.models);
    const at = (r, quantity, horizon) => {
      const i = r.metrics?.horizons?.indexOf(horizon) ?? -1;
      const value = i < 0 ? undefined : r.metrics.free?.model?.[quantity]?.[i];
      return Number.isFinite(value) ? value : null;
    };
    const pushed = (r, split) => r.metrics?.observer?.[split]?.model?.force ?? null;
    const runName = (r) => r.name || `${setupName(r.setup)}, ${KINDS[r.model]?.name.toLowerCase() || r.model}`;

    function drawRuns() {
      $("runsNote").textContent = `${server.lab ? "Runs stored by the lab" : "Models shipped with this page"} for the setup above. Position error in free flight and error of the estimated push, on test flights. Select two or more to compare them.`;
      const active = document.activeElement, label = active && ($("runs").contains(active) || $("others").contains(active)) ? active.getAttribute("aria-label") : null;
      const head = ["Compare", "Name", "Setup", "Model", "Training", "0.5 s", "1 s", "2 s", "Push", "Seed", "Commit", ""];
      const line = (r) => {
        const box = node("input", undefined, { type: "checkbox", checked: chosen.has(r.hash) });
        box.setAttribute("aria-label", "Compare " + runName(r));
        box.onchange = () => { box.checked ? chosen.add(r.hash) : chosen.delete(r.hash); drawCompare(); };
        let name = runName(r);
        if (server.lab) {
          name = node("input", undefined, { type: "text", value: runName(r), size: 22 });
          name.setAttribute("aria-label", "Name of run " + r.hash);
          name.onchange = async () => {
            await send("PATCH", "api/runs/" + encodeURIComponent(r.hash), { name: name.value }).catch((error) => complain(error.message));
            await loadRuns();
            drawRuns();
          };
        }
        const cell = (h) => (at(r, "position", h) === null ? "—" : Lab.length(at(r, "position", h)));
        const how = `${Number.isFinite(r.seconds) ? `${r.seconds.toFixed(0)} s` : "—"}${isOld(r) ? ", older training" : ""}`;
        const show = button("Open", () => open("predict", r.setup, r));
        show.setAttribute("aria-label", "Open " + runName(r));
        return [box, name, setupName(r.setup), (KINDS[r.model]?.name || r.model) + (noiseOf(r) ? ", noisy sensors" : ""), how,
          cell(0.5), cell(1), cell(2), newtons(pushed(r, "wrench")), String(r.seed ?? "—"), r.commit || "—", show];
      };
      const here = (r) => Lab.modelKey(r.setup) === Lab.modelKey(setup), others = rows().filter((r) => !here(r));
      fillTable("runs", head, rows().filter(here).map(line));
      fillTable("others", head, others.map(line));
      $("othersBox").hidden = !others.length;
      $("othersTitle").textContent = `Other setups (${others.length})`;
      if (label) [...$("lab").querySelectorAll("[aria-label]")].find((n) => n.getAttribute("aria-label") === label)?.focus();
      drawCompare();
    }
    function drawCompare() {
      const picked = rows().filter((r) => chosen.has(r.hash) && at(r, "position", 2) !== null);
      $("compare").hidden = picked.length < 2;
      if (picked.length < 2) return;
      const best = picked.reduce((a, b) => (at(b, "position", 2) < at(a, "position", 2) ? b : a));
      $("title-compare").textContent = picked.every((r) => sameFlights(r, picked[0]))
        ? `Smallest position error at 2 s: ${runName(best)}`
        : "These runs were scored on different flights or setups: compare each with its own physics, not with each other";
      const seen = new Map();
      Charts.errorChart($("plot-compare"), {
        horizons: picked[0].metrics.horizons, unit: "cm", least: 0.01,
        series: picked.map((r) => {
          const n = seen.get(r.model) || 0;
          seen.set(r.model, n + 1);
          return { name: runName(r).slice(0, 22), color: colourVar(r.model), dash: n > 0 || r.model === "linear", values: r.metrics.free.model.position.map((v) => 100 * v) };
        }),
      });
    }

    function download(name, type, text) {
      const link = node("a", undefined, { href: URL.createObjectURL(new Blob([text], { type })), download: name });
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }
    // The same columns as the lab, src/knode_lab/store.py.
    function exportRuns(format) {
      const picked = chosen.size ? rows().filter((r) => chosen.has(r.hash)) : rows();
      if (server.lab) {
        const list = picked.map((r) => "hash=" + encodeURIComponent(r.hash)).join("&");
        return node("a", undefined, { href: `api/runs.${format}?${list}`, download: "runs." + format }).click();
      }
      if (format === "json") {
        const kept = ["hash", "setup", "model", "seed", "seconds", "commit", "data", "metrics"];
        return download("runs.json", "application/json", JSON.stringify(picked.map((r) => ({ name: runName(r), ...Object.fromEntries(kept.map((k) => [k, r[k]])) })), null, 2));
      }
      // A leading quote stops a spreadsheet from reading a text cell as a formula.
      const quote = (v) => {
        const text = String(v ?? "");
        return `"${(/^[=+\-@]/.test(text) && typeof v !== "number" ? "'" + text : text).replace(/"/g, '""')}"`;
      };
      const horizons = [0.1, 0.5, 1, 2], quantities = ["linear", "angular", "position"], splits = ["free", "wrench"];
      const head = ["hash", "name", "setup", "model", "seed", "data_source", "data_noise", "data_seed", "seconds", "commit",
        ...horizons.flatMap((h) => quantities.map((q) => `${q}_${h}s`)), ...splits.map((s) => `observer_force_${s}`)];
      const lines = picked.map((r) => [r.hash, runName(r), Lab.setupKey(r.setup), r.model, r.seed, r.data?.source, r.data?.noise, r.data?.seed, r.seconds, r.commit,
        ...horizons.flatMap((h) => quantities.map((q) => at(r, q, h))), ...splits.map((s) => pushed(r, s))]);
      download("runs.csv", "text/csv", [head, ...lines].map((l) => l.map(quote).join(",")).join("\n") + "\n");
    }

    // ---------- all together ----------
    function draw() {
      syncSetup();
      drawTraining();
      drawResult();
      drawRuns();
    }
    for (const e of DATA.experiments) {
      const b = button(e.name, () => use(e.setup));
      b.dataset.id = e.id;
      $("starts").append(b);
    }
    $("moreStarts").append(node("option", "another setup", { value: "", disabled: true }), ...DATA.starts.map((e) => node("option", e.name, { value: e.id })));
    $("moreStarts").onchange = () => use(DATA.starts.find((e) => e.id === $("moreStarts").value).setup);
    $("trainModel").append(...["paper", "linear", "linear+network"].map((k) => node("option", KINDS[k].name, { value: k })));
    $("trainModel").onchange = $("trainNoise").onchange = () => { drawTraining(); drawResult(); };
    $("train").onclick = train;
    $("stop").onclick = () => { if (server.job) server.job.stopping = true; $("progress").textContent = "Stopping…"; };
    $("openPredict").onclick = () => open("predict", setup);
    $("openWrench").onclick = () => open("wrench", setup);
    $("json").onclick = () => exportRuns("json");
    $("csv").onclick = () => exportRuns("csv");

    use(app.chosen.setup);
    connect();
    return {
      open: () => draw(),
      resize: () => { if (!$("lab").hidden) drawCompare(); },
      get lab() { return server.lab; },
      get job() { return server.job; },
    };
  },
};
