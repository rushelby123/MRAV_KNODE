// Checks of the simulator of the built page in a real browser:
//   PLAYWRIGHT=/path/to/playwright-core node web/check.mjs
// what a visitor sees first, that no choice of the first two tabs is without a trained model, that
// the wrench tab has no ghosts, and the whole training tab, without a lab and with a fake one.
// Exit code 1 if something fails.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT || "playwright-core");
const url = new URL("index.html", import.meta.url).href;
const lab = spawn("node", [fileURLToPath(new URL("../tests/web_fake_server.js", import.meta.url)), "0"], { stdio: ["ignore", "pipe", "inherit"] });
const port = await new Promise((done) => lab.stdout.once("data", (line) => done(Number(line))));
const browser = await chromium.launch({ executablePath: process.env.CHROME || "/usr/bin/google-chrome", args: ["--use-angle=gl-egl", "--ignore-gpu-blocklist"] });
const problems = [];
const check = (fine, what) => fine || problems.push(what);

async function open(name, query = "", { base = url, width = 1366, height = 768 } = {}) {
  const page = await browser.newPage({ viewport: { width, height } });
  page.on("pageerror", (e) => problems.push(`${name}: ${e.message}`));
  page.on("console", (m) => m.type() === "error" && problems.push(`${name}: ${m.text()}`));
  await page.goto(`${base}${query}#simulator`);
  await page.waitForFunction(() => window.demo);
  return page;
}
const text = (page, id) => page.evaluate((i) => document.getElementById(i).textContent, id);

// What the visitor sees: the free run plays by itself, then freezes, with both ghosts in view.
async function opening() {
  for (const [width, height] of [[1366, 768], [390, 844]]) {
    const name = `opening, ${width} px`;
    const page = await open(name, "", { width, height });
    await page.locator("#stage").scrollIntoViewIfNeeded();
    await page.waitForFunction(() => demo.flight.stopped, null, { timeout: 20000 });
    const seen = await page.evaluate(() => {
      const { flight, scene } = demo, box = document.getElementById("stage");
      const at = (x) => scene.project(x.slice(0, 3));
      const inside = (p) => p.x > 0 && p.y > 0 && p.x < box.clientWidth && p.y < box.clientHeight;
      const ghost = (key) => flight.ghosts.find((g) => g.key === key).state, real = at(flight.real.state);
      const far = (key) => Math.hypot(at(ghost(key)).x - real.x, at(ghost(key)).y - real.y);
      return { inside: ["physics", "learned"].every((k) => inside(at(ghost(k)))) && inside(real), physics: far("physics"), learned: far("learned"), numbers: flight.numbers(), t: flight.t };
    });
    check(seen.inside, `${name}: a drone is out of the picture`);
    check(seen.physics > 100 && seen.learned < 10, `${name}: ghosts at ${seen.physics} and ${seen.learned} pixels from the real drone`);
    check(seen.numbers.linear, `${name}: no linear baseline`);
    check(Math.abs(seen.t - 2) < 1e-9, `${name}: frozen at ${seen.t} s`);
    console.log(`${name}: physics ${seen.numbers.physics.dist.toFixed(2)} m, learned ${(100 * seen.numbers.learned.dist).toFixed(3)} cm`);
    await page.close();
  }
}

// Every experiment, model, maneuver and switch of the first two tabs has a trained model.
async function choices() {
  const page = await open("choices", "?simple&paused");
  const count = await page.evaluate(() => {
    const $ = (id) => document.getElementById(id), wrong = [];
    const set = (input) => { input.checked = true; input.dispatchEvent(new Event("change")); };
    let count = 0;
    const look = (where) => {
      count++;
      const { flight, config } = demo;
      if (!flight.model) wrong.push(`${where}: no learned model`);
      const estimates = Object.keys(flight.estimates);
      if (config.tab === "wrench" && (flight.ghosts.length || !(estimates.includes("physics") && estimates.includes("learned")))) wrong.push(`${where}: ghosts, or no estimate`);
      if (config.tab === "predict" && flight.ghosts.length < 2) wrong.push(`${where}: no ghosts`);
      if (/not trained|undefined|NaN|null/i.test($("live").innerText)) wrong.push(`${where}: ${$("live").innerText.match(/.{0,40}(not trained|undefined|NaN|null).{0,40}/i)[0]}`);
    };
    for (const tab of ["predict", "wrench"]) {
      $("tab-" + tab).click();
      for (const id of [...document.getElementsByName("experiment")].map((i) => i.value)) {
        set([...document.getElementsByName("experiment")].find((i) => i.value === id));
        for (const kind of [...$("model").options].map((o) => o.value)) {
          $("model").value = kind;
          $("model").dispatchEvent(new Event("change"));
          for (const m of tab === "predict" ? ["hover", "aggressive"] : ["hover"]) {
            set([...document.getElementsByName("maneuver")].find((i) => i.value === m));
            look(`${tab}, ${id}, ${kind}, ${m}`);
          }
        }
        if (tab === "predict") for (const mode of ["short", "closed", "free"]) { set([...document.getElementsByName("mode")].find((i) => i.value === mode)); look(`${id}, ${mode}`); }
        else if ($("noisy").disabled) wrong.push(`${id}: no model trained with noise`);
        else {
          $("noisy").click();
          look(`${id}, noise`);
          if ((demo.flight.model.data?.noise ?? 0) !== 1) wrong.push(`${id}: noisy sensors with a model trained without noise`);
          $("noisy").click();
        }
      }
    }
    return { count, wrong };
  });
  problems.push(...count.wrong);
  console.log(`choices: ${count.count} combinations, all with a trained model`);
  // The switch changes what the observers see: nobody pushes, so all that NeMO reads is error.
  const read = await page.evaluate(() => {
    const $ = (id) => document.getElementById(id);
    $("tab-wrench").click();
    return [false, true].map((on) => {
      if ($("noisy").checked !== on) $("noisy").click();
      while (demo.flight.t < 4) demo.flight.step();
      return demo.flight.errors().learned.force;
    });
  });
  check(read[1] > 3 * read[0], `noisy sensors: NeMO is off by ${read[1]} N, without noise by ${read[0]}`);
  await page.evaluate(() => { document.getElementById("noisy").click(); document.getElementById("tab-predict").click(); });
  // Arrow keys move between the tabs.
  await page.focus("#tab-predict");
  for (const wanted of ["tab-wrench", "tab-train", "tab-predict"]) {
    await page.keyboard.press("ArrowRight");
    check(await page.evaluate((w) => document.activeElement.id === w && document.activeElement.ariaSelected === "true", wanted), `keyboard: ${wanted} not reached`);
  }
  await page.close();
}

async function staticTraining() {
  const page = await open("page without lab", "?simple&paused&tab=train", { width: 390, height: 844 });
  check(await page.locator("#offline").isVisible() && await page.locator("#train").isDisabled(), "without a lab: the reader is not told how to start it");
  check((await page.locator("#errors tr").count()) === 7, "without a lab: no table of the errors");
  // The shipped models of the other setups can be opened from here.
  await page.selectOption("#moreStarts", "MG-2");
  await page.waitForFunction(() => !document.getElementById("result").hidden);
  await page.click("#openWrench");
  check((await text(page, "experiments")).includes("Mine"), "without a lab: no card for MG-2");
  for (const tab of ["predict", "wrench", "train"]) {
    await page.click("#tab-" + tab);
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${tab} at 390 px: wider than the window`);
  }
  await page.close();
}

async function training() {
  const page = await open("training", "?simple&paused&tab=train", { base: `http://127.0.0.1:${port}/` });
  await page.waitForFunction(() => demo.trainer.lab);
  await page.fill("#error-mass", "-30");
  await page.waitForFunction(() => document.getElementById("result").hidden);
  await page.click("#train");
  await page.waitForFunction(() => document.getElementById("progress").textContent.includes("1 of 2, linear fit"));
  await page.waitForFunction(() => document.getElementById("progress").textContent.includes("2 of 2, network"));
  await page.waitForSelector("#openPredict", { timeout: 20000 });
  const runs = await page.locator("#runs input[type=checkbox]").count();
  check(runs === 2, `training: ${runs} runs instead of two`);
  await page.click("#openPredict");
  const mine = await page.evaluate(() => ({ id: demo.config.experiment.id, mass: demo.flight.numbers(), kind: demo.flight.model.model, facts: document.getElementById("facts").textContent }));
  check(mine.id === "mine" && mine.kind === "paper" && mine.facts.includes("the model believes 1.97 kg"), `training: opened ${JSON.stringify(mine)}`);
  await page.click("#tab-wrench");
  check(await page.evaluate(() => demo.config.experiment.id === "mine" && document.getElementById("noisy").disabled), "training: the wrench tab lost the setup, or offers noise without a model");

  // A setup that cannot be flown says so, and stopping works.
  await page.click("#tab-train");
  await page.check("#on-wind");
  await page.fill("#value-wind", "5");
  await page.click("#train");
  await page.waitForFunction(() => !document.getElementById("trainError").hidden);
  check((await text(page, "trainError")).includes("cannot be flown"), `training: ${await text(page, "trainError")}`);
  await page.uncheck("#on-wind");
  await page.fill("#error-mass", "10");
  await page.waitForFunction(() => document.getElementById("result").hidden);
  await page.click("#train");
  await page.click("#stop");
  // The button returns once the page has read the runs again, a moment after the job ends.
  check(await page.waitForSelector("#train:enabled", { timeout: 10000 }).catch(() => null), "training: Train is not available after a stop");
  console.log(`training: ${await page.locator("#othersTitle").textContent()}`);
  await page.close();
}

try {
  await Promise.all([opening(), choices(), staticTraining(), training()].map((c) => c.catch((e) => problems.push(e.message.split("\n").slice(0, 3).join(" ")))));
} finally {
  await browser.close();
  lab.kill();
}
if (problems.length) { console.error([...new Set(problems)].join("\n")); process.exitCode = 1; } else console.log("no problem found");
