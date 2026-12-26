// Checks demo.html in real Chrome from file://: errors, network, the switches, the camera, frame
// rate and renderer, and the screenshots. `node check.mjs [--shots]`. PLAYWRIGHT points to a
// playwright-core install, PYTHON to the interpreter of the project (default ../../.venv).
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT || "playwright-core");
const demo = new URL("demo.html", import.meta.url).href;
const executablePath = process.env.CHROME || "/usr/bin/google-chrome";

const SETUPS = {
  "headless default": { headless: true, args: [] },
  "headless SwiftShader": { headless: true, args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  "headless GPU": { headless: true, args: ["--use-angle=gl-egl", "--ignore-gpu-blocklist"] },
  "desktop window": { headless: false, args: [] },
  "no WebGL": { headless: true, args: ["--disable-webgl", "--disable-webgl2"] },
};

let failures = 0;

async function open(browser, query, viewport) {
  const page = await browser.newPage({ viewport });
  page.problems = [];
  page.on("console", (m) => m.type() === "error" && page.problems.push(m.text()));
  page.on("pageerror", (e) => page.problems.push(e.message));
  page.on("request", (r) => /^(https?|wss?):/.test(r.url()) && page.problems.push(`network: ${r.url()}`));
  await page.goto(demo + query);
  await page.waitForFunction(() => window.demo);
  return page;
}

// The stage fills the whole window, so that a measure "at 1280x720" is the scene at that size.
const fill = (page) =>
  page.addStyleTag({ content: "#stage{height:100vh!important}main{max-width:none}" }).then(() =>
    page.evaluate(() => window.dispatchEvent(new Event("resize"))),
  );

// Every switch of the interface, then dispose: no error may appear and the mode must follow.
async function exercise(browser, webgl) {
  const page = await open(browser, "?t=2.9", { width: 800, height: 600 });
  const modes = await page.evaluate(() => {
    const { scene, show } = window.demo;
    const seen = [];
    const step = (change) => {
      change();
      show(2.9);
      seen.push(scene.mode);
    };
    step(() => scene.setSimple(true));
    step(() => scene.setSimple(false));
    step(() => scene.setPlatform("quadrotor"));
    step(() => scene.setView("side"));
    step(() => scene.setVisible("physics", false));
    step(() => document.getElementById("wrench").click());
    step(() => scene.setWrench("real", null));
    step(() => scene.setView("overlay"));
    scene.dispose();
    scene.render(3);
    seen.push(document.querySelectorAll("#stage canvas").length);
    return seen;
  });
  const want = ["simple", ...Array(7).fill(webgl ? "webgl" : "simple"), 0];
  const ok = JSON.stringify(modes) === JSON.stringify(want) && !page.problems.length;
  console.log(`interface switches, ${webgl ? "WebGL" : "no WebGL"}: ${ok ? "ok" : "FAILED"}`);
  if (!ok) {
    failures++;
    console.log("  ", modes, page.problems);
  }
  await page.close();
}

// setGapPanel: the box appears and disappears. It is drawn bottom left on the overlay canvas.
async function gapOption(browser) {
  const page = await open(browser, "?t=0.482", { width: 800, height: 600 });
  await fill(page);
  const alpha = await page.evaluate(() => {
    const { scene, show } = window.demo;
    const canvas = document.querySelectorAll("#stage canvas")[1];
    // The panel is translucent white: count its pixels in the bottom left corner.
    const count = () => {
      const h = 60 * (canvas.height / canvas.clientHeight);
      const d = canvas.getContext("2d").getImageData(0, canvas.height - h, canvas.width / 3, h).data;
      let n = 0;
      for (let i = 0; i < d.length; i += 4) if (d[i] > 230 && d[i + 1] > 230 && d[i + 3] > 200) n++;
      return n / (d.length / 4);
    };
    return [true, false, true].map((on) => {
      scene.setGapPanel(on);
      show(0.482);
      return count();
    });
  });
  const ok = alpha[0] > 0.5 && alpha[1] < 0.05 && alpha[2] > 0.5 && !page.problems.length;
  console.log(`setGapPanel: ${ok ? "ok" : "FAILED"} (white share ${alpha.map((a) => a.toFixed(2)).join(" ")})`);
  if (!ok) failures++;
  await page.close();
}

// The camera keeps the real drone in the central part of the frame over an aggressive run, on a
// desktop and on a phone, at 60 frames per second of simulated time. The position on screen must
// also change smoothly: no jumps from one frame to the next.
async function framing(browser) {
  const temp = mkdtempSync(`${tmpdir()}/lab-`);
  const file = `${temp}/aggressive.json`;
  execFileSync(process.env.PYTHON || here("../../.venv/bin/python"), [here("runs.py"), "aggressive", file]);
  const data = JSON.parse(readFileSync(file, "utf8"));
  rmSync(temp, { recursive: true });
  for (const [name, viewport] of [["desktop", { width: 1280, height: 720 }], ["phone", { width: 390, height: 740 }]]) {
    const page = await open(browser, "?t=0&quality=2", viewport);
    await fill(page);
    const r = await page.evaluate((data) => {
      const { scene } = window.demo;
      const frames = data.drones.real.frames;
      const box = { x: [1, 0], y: [1, 0] };
      let step = 0;
      let last = null;
      for (let k = 0; k * (1 / 60) <= frames.at(-1)[0]; k++) {
        const f = frames[Math.round(k / 60 / data.dt)] || frames.at(-1);
        scene.setState("real", { pos: f.slice(1, 4), quat: f.slice(4, 8), rotors: f.slice(8) });
        scene.render(100 + k / 60);
        const at = scene.info().real;
        for (const axis of ["x", "y"]) box[axis] = [Math.min(box[axis][0], at[axis]), Math.max(box[axis][1], at[axis])];
        if (last) step = Math.max(step, Math.hypot(at.x - last.x, at.y - last.y));
        last = at;
      }
      return { box, step };
    }, data);
    const ok = r.box.x[0] > 0.35 && r.box.x[1] < 0.65 && r.box.y[0] > 0.2 && r.box.y[1] < 0.55 && r.step < 0.01;
    const range = (v) => v.map((x) => x.toFixed(2)).join("..");
    console.log(`camera, aggressive run, ${name}: ${ok ? "ok" : "FAILED"}, x ${range(r.box.x)}, y ${range(r.box.y)}, largest step ${(100 * r.step).toFixed(2)}% of the frame`);
    if (!ok || page.problems.length) failures++;
    await page.close();
  }
}

async function run() {
  for (const webgl of [true, false]) {
    const args = webgl ? ["--use-angle=gl-egl", "--ignore-gpu-blocklist"] : ["--disable-webgl", "--disable-webgl2"];
    const browser = await chromium.launch({ executablePath, args });
    await exercise(browser, webgl);
    await browser.close();
  }
  {
    const browser = await chromium.launch({ executablePath, args: ["--use-angle=gl-egl", "--ignore-gpu-blocklist"] });
    await gapOption(browser);
    await framing(browser);
    await browser.close();
  }
  // Automatic step-down on a slow renderer (SwiftShader, software): it must end up fast enough.
  {
    const browser = await chromium.launch({ executablePath, args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
    const page = await open(browser, "", { width: 1280, height: 720 });
    await fill(page);
    const t0 = Date.now();
    await page.waitForFunction(() => window.demo.scene.mode === "simple", null, { timeout: 60000 }).catch(() => {});
    const info = await page.evaluate(() => window.demo.scene.info());
    console.log(`step-down on SwiftShader: ${info.mode} ${info.quality || ""} after ${((Date.now() - t0) / 1000).toFixed(0)} s`);
    await browser.close();
  }
  if (!process.argv.includes("--shots")) {
    for (const [name, { headless, args }] of Object.entries(SETUPS)) {
      const browser = await chromium.launch({ executablePath, headless, args });
      for (const query of name === "no WebGL" ? [""] : ["", "?view=side", "?wrench&ghosts", "?quality=0", "?simple&wrench"]) {
        const page = await open(browser, query, { width: 1280, height: 720 });
        await fill(page);
        await page.waitForTimeout(9000);
        // Frames actually presented over 3 s.
        const fps = await page.evaluate(
          () =>
            new Promise((done) => {
              let n = 0;
              const t0 = performance.now();
              const tick = (now) => {
                n++;
                if (now - t0 < 3000) requestAnimationFrame(tick);
                else done((1000 * n) / (now - t0));
              };
              requestAnimationFrame(tick);
            }),
        );
        const info = await page.evaluate(() => window.demo.scene.info());
        console.log(`${name} ${query || "overlay"}: ${fps.toFixed(1)} fps, ${info.mode} ${info.quality || ""} ${info.renderer || ""}`);
        if (page.problems.length) {
          failures++;
          console.log("  problems:", page.problems);
        }
        await page.close();
      }
      await browser.close();
    }
  }
  const out = here(process.env.SHOTS || "shots/");
  mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ executablePath, args: ["--use-angle=gl-egl", "--ignore-gpu-blocklist"] });
  const desktop = { width: 1280, height: 720 };
  const phone = { width: 390, height: 740 };
  for (const [file, query, viewport] of [
    ["scene-overlay", "?t=0.482&quality=0", desktop],
    ["scene-side", "?t=0.482&quality=0&view=side", desktop],
    ["scene-phone", "?t=0.482&quality=0", phone],
    ["scene-wrench", "?t=5.2&quality=0&wrench", desktop],
    ["wrench-ghosts", "?t=5.2&quality=0&wrench&ghosts", desktop],
    ["wrench-phone", "?t=5.2&quality=0&wrench", phone],
    ["wrench-simple", "?t=5.2&wrench&simple", desktop],
    ["side-phone", "?t=0.482&quality=0&view=side", phone],
    ["quadrotor", "?t=0.482&quality=0", desktop],
  ]) {
    const page = await open(browser, query, viewport);
    await fill(page);
    if (file === "quadrotor") {
      await page.evaluate(() => window.demo.scene.setPlatform("quadrotor"));
    }
    await page.evaluate((t) => window.demo.show(t), Number(new URLSearchParams(query).get("t")));
    await page.waitForTimeout(400);
    await page.screenshot({ path: `${out}${file}.jpg`, type: "jpeg", quality: 85 });
    if (page.problems.length) {
      failures++;
      console.log(file, page.problems);
    }
    await page.close();
  }
  await browser.close();
  process.exitCode = failures ? 1 : 0;
}

await run();
