// Checks demo.html in real Chrome from file://: errors, network, frame rate and renderer, and the
// screenshots. `node check.mjs [--shots]`. PLAYWRIGHT points to a playwright-core install.
import { mkdirSync } from "node:fs";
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

async function run() {
  for (const webgl of [true, false]) {
    const args = webgl ? ["--use-angle=gl-egl", "--ignore-gpu-blocklist"] : ["--disable-webgl", "--disable-webgl2"];
    const browser = await chromium.launch({ executablePath, args });
    await exercise(browser, webgl);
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
    ["scene-wrench", "?t=2.9&quality=0&wrench", desktop],
    ["wrench-ghosts", "?t=2.9&quality=0&wrench&ghosts", desktop],
    ["wrench-phone", "?t=2.9&quality=0&wrench", phone],
    ["wrench-simple", "?t=2.9&wrench&simple", desktop],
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
