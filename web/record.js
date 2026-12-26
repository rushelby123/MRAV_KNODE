// Record the README animation: node web/record.js FRAMES_DIR (needs playwright-core and Chrome).
const path = require("path");
const { chromium } = require("playwright-core");
(async () => {
  const out = process.argv[2];
  const browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage({ viewport: { width: 1000, height: 760 }, colorScheme: "light" });
  await page.goto("file://" + path.join(__dirname, "index.html") + "?paused&mode=free&maneuver=circle");
  const stage = page.locator(".stagewrap");
  for (let i = 0; i < 60; i++) {
    await page.evaluate(() => demo.run(1 / 30));
    await stage.screenshot({ path: path.join(out, String(i).padStart(3, "0") + ".png") });
  }
  await browser.close();
})();
