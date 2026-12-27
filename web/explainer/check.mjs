// Checks of the built page in a real browser, for what the Python tests cannot see:
//   PLAYWRIGHT=/path/to/playwright-core node check.mjs
// no line of the explanation thicker than 1.5 px, no console error, nothing wider than the window,
// the whole talk forward and back with the keys of a remote, and the two films step by step. Exit
// code 1 if something fails.
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT || "playwright-core");
const url = new URL("../index.html", import.meta.url).href;
const browser = await chromium.launch({
  executablePath: process.env.CHROME || "/usr/bin/google-chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
const problems = [];
const thick = () => [...document.querySelectorAll(".explain svg *")].filter((n) => {
  const s = getComputedStyle(n);
  if (s.stroke === "none" || s.stroke === "rgba(0, 0, 0, 0)" || s.strokeOpacity === "0" || n.closest(".katex, .hit") || !n.getClientRects().length) return false;
  const zoom = s.vectorEffect === "non-scaling-stroke" ? 1 : n.getScreenCTM()?.a ?? 1;
  // The box of a plot is measured in whole pixels: its lines may grow by a thousandth.
  return parseFloat(s.strokeWidth) * zoom > 1.51;
}).map((n) => `${n.closest("[id]").id} ${n.tagName}.${n.className.baseVal} ${getComputedStyle(n).strokeWidth}`);

for (const [width, height] of [[1920, 1080], [1280, 720], [390, 844]]) {
  const page = await browser.newPage({ viewport: { width, height } });
  const fail = (what) => problems.push(`${width}x${height}: ${what}`);
  page.on("pageerror", (e) => fail(e.message));
  page.on("console", (m) => m.type() === "error" && fail(m.text()));
  await page.addInitScript(() => { Element.prototype.requestFullscreen = undefined; });
  await page.goto(url);
  await page.evaluate(() => document.fonts.ready);
  // The plots are drawn again one frame after a change of size.
  const settle = () => page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(done, 30)))));
  const lines = async (where) => { await settle(); for (const l of new Set(await page.evaluate(thick))) fail(`${where}: thick line, ${l}`); };
  await lines("page");
  if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)) fail("the page is wider than the window");
  await page.click("#present");
  const now = () => page.evaluate(() => document.querySelector(".now").id);
  const visited = [];
  let presses = 0;
  while (presses < 80) {
    const id = await now();
    if (visited.at(-1) !== id) { visited.push(id); await lines(`talk, ${id}`); }
    if (id === "simulator") break;
    await page.keyboard.press(["ArrowRight", " ", "PageDown"][presses++ % 3]);
  }
  if (visited.length !== 15) fail(`screens reached: ${visited}`);
  for (let i = 0; i < presses; i++) await page.keyboard.press(i % 2 ? "PageUp" : "ArrowLeft");
  if ((await now()) !== "problem") fail(`going back ends on ${await now()}`);
  await page.keyboard.press("Escape");
  if (await page.evaluate(() => document.body.classList.contains("talk") || document.querySelector(".later"))) fail("Escape does not restore the page");
  console.log(`${width}x${height}: ${visited.length} screens, ${presses} key presses`);
  await page.close();
}

// The two films of the talk: what each step shows, and that nothing is told before its step.
await Promise.all(["no-preference", "reduce"].map(async (reducedMotion) => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, reducedMotion });
  const expect = (what, right, found) => right || problems.push(`films, ${reducedMotion}: ${what}, found ${JSON.stringify(found)}`);
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  await page.addInitScript(() => { Element.prototype.requestFullscreen = undefined; });
  await page.goto(url);
  await page.click("#present");
  const next = () => page.keyboard.press("ArrowRight");
  const reach = async (id) => { for (let i = 0; i < 80 && (await page.evaluate(() => document.querySelector(".now").id)) !== id; i++) await next(); };
  const words = (id) => page.evaluate((id) => [...document.querySelectorAll(`#${id} .drawing .word`)].map((n) => n.textContent), id);
  const shown = (query) => page.evaluate((q) => !document.querySelector(q).classList.contains("later"), query);
  const wait = (text, id) => page.waitForFunction(([t, i]) => [...document.querySelectorAll(`#${i} .drawing .word`)].some((n) => new RegExp(t).test(n.textContent)), [text, id], { timeout: 20000 }).catch(() => {});

  await reach("predict");
  let now = await words("predict");
  expect("the start tells no result", now.length === 3 && !now.some((w) => /\d/.test(w)), now);
  await next();
  await wait(" m$", "predict");
  now = await words("predict");
  expect("the physics is metres away", now.some((w) => /^[1-9]\.\d\d m$/.test(w)), now);
  expect("network and linear fit are within a millimetre", ["network", "linear fit"].every((name) => now.some((w) => w.includes(name) && /(under )?0\.\d mm away$/.test(w))), now);
  expect("the bridge waits", !(await shown("#predict .bridge")), "it shows");
  await next();
  expect("the bridge comes", await shown("#predict .bridge"), "it does not show");

  await reach("wrench");
  const moment = () => page.evaluate(() => [...document.querySelectorAll("#wrench .choice input")].findIndex((n) => n.checked));
  now = await words("wrench");
  expect("nobody pushes: only MO reports a force", now.length === 2 && now.includes("MO") && now.includes("NeMO: no force") && (await moment()) === 0, now);
  await next();
  await wait("^push$", "wrench");
  now = await words("wrench");
  expect("somebody pushes: three arrows", now.length === 3 && ["MO", "NeMO", "push"].every((w) => now.includes(w)) && (await moment()) === 1, now);
  expect("the numbers wait", !(await shown("#wrench .scores")), "they show");
  await next();
  expect("the numbers come", await shown("#wrench .scores"), "they do not show");
  await page.close();
}).concat((async () => {
  // In a window lower than the drawing, such as a phone on its side, scrolling starts them too.
  const page = await browser.newPage({ viewport: { width: 740, height: 320 } });
  await page.goto(url);
  for (const [id, end] of [["fig-predict", "away"], ["fig-wrench", "push"]]) {
    await page.evaluate((i) => document.getElementById(i).scrollIntoView({ block: "center", behavior: "instant" }), id);
    const plays = page.waitForFunction(([i, w]) => [...document.querySelectorAll(`#${i} .word`)].some((n) => n.textContent.endsWith(w)), [id, end], { timeout: 20000 });
    await plays.catch(() => problems.push(`740x320: ${id} does not play`));
  }
  await page.close();
})()));
await browser.close();
if (problems.length) { console.error([...new Set(problems)].join("\n")); process.exitCode = 1; } else console.log("no problem found");
