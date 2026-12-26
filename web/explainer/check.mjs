// Checks of the built page in a real browser, for what the Python tests cannot see:
//   PLAYWRIGHT=/path/to/playwright-core node check.mjs
// no line of the explanation thicker than 1.5 px, no console error, nothing wider than the window,
// and the whole talk forward and back with the keys of a remote. Exit code 1 if something fails.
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
  if (visited.length !== 14) fail(`screens reached: ${visited}`);
  for (let i = 0; i < presses; i++) await page.keyboard.press(i % 2 ? "PageUp" : "ArrowLeft");
  if ((await now()) !== "problem") fail(`going back ends on ${await now()}`);
  await page.keyboard.press("Escape");
  if (await page.evaluate(() => document.body.classList.contains("talk") || document.querySelector(".later"))) fail("Escape does not restore the page");
  console.log(`${width}x${height}: ${visited.length} screens, ${presses} key presses`);
  await page.close();
}
await browser.close();
if (problems.length) { console.error([...new Set(problems)].join("\n")); process.exitCode = 1; } else console.log("no problem found");
