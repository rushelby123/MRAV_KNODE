// The pictures of the overview of a talk: every screen fully built, taken from the built page.
//   PLAYWRIGHT=/path/to/playwright-core node thumbs.mjs
// Run it after web/build.py, then web/build.py again, which puts the pictures in the page. stamp.txt
// records the screens they were made from (dist/explainer.html).
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT || "playwright-core");
const out = new URL("thumbs/", import.meta.url);
const WIDTH = 384, HEIGHT = 216, LARGEST = 10000; // px, px, bytes

const browser = await chromium.launch({
  executablePath: process.env.CHROME || "/usr/bin/google-chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, reducedMotion: "reduce", colorScheme: "light" });
await page.addInitScript(() => { Element.prototype.requestFullscreen = undefined; });
await page.goto(new URL("../index.html", import.meta.url).href);
await page.evaluate(() => document.fonts.ready);
await page.click("#present");
await page.click("#talkpaths button:nth-of-type(2)");
await page.addStyleTag({ content: "#talkbar { visibility: hidden }" });
const now = () => page.evaluate(() => document.querySelector(".now").id);
const count = await page.evaluate(() => document.querySelectorAll(".screen, #simulator").length);
for (let i = 0; i < 80 && (await now()) !== "closing"; i++) await page.keyboard.press("ArrowRight");
// Backwards, every screen is entered at its last step.
const pictures = new Map();
for (let i = 0; i < 80 && pictures.size < count; i++) {
  const id = await now();
  if (!pictures.has(id)) {
    await page.waitForTimeout(id === "simulator" ? 4000 : 800);
    pictures.set(id, await page.screenshot());
  }
  await page.keyboard.press("ArrowLeft");
}
if (pictures.size !== count) throw new Error(`only ${pictures.size} of ${count} screens reached`);

mkdirSync(out, { recursive: true });
const small = await browser.newPage();
for (const [id, png] of pictures) {
  let data;
  for (let quality = 0.9; quality > 0.2; quality -= 0.05) {
    const url = await small.evaluate(async ([source, w, h, q]) => {
      const blob = await (await fetch(source)).blob();
      const picture = await createImageBitmap(blob, { resizeWidth: w, resizeHeight: h, resizeQuality: "high" });
      const canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
      canvas.getContext("2d").drawImage(picture, 0, 0);
      return canvas.toDataURL("image/webp", q);
    }, [`data:image/png;base64,${png.toString("base64")}`, WIDTH, HEIGHT, quality]);
    data = Buffer.from(url.split(",")[1], "base64");
    if (data.length <= LARGEST) break;
  }
  writeFileSync(new URL(`${id}.webp`, out), data);
  console.log(`${id}: ${(data.length / 1000).toFixed(1)} kB`);
}
const sections = readFileSync(new URL("dist/explainer.html", import.meta.url));
writeFileSync(new URL("stamp.txt", out), createHash("sha256").update(sections).digest("hex").slice(0, 16) + "\n");
await browser.close();
