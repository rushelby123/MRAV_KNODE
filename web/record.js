// Record the README animation: node web/record.js FRAMES_DIR (needs playwright-core and Chrome).
const path = require("path");
const { chromium } = require("playwright-core");
(async () => {
  const out = process.argv[2];
  const browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage({ viewport: { width: 1000, height: 760 }, colorScheme: "light" });
  await page.goto("file://" + path.join(__dirname, "index.html") + "?paused&maneuver=circle&soc=80");
  await page.addStyleTag({ content: "h1, .lead, .controls, .charts, footer { display: none !important } main { padding: 16px !important } .verdict { margin-bottom: 0 }" });
  const main = page.locator("main");
  for (let i = 0; i < 60; i++) {
    await page.evaluate(() => { for (let k = 0; k < 2; k++) demo.run(1 / 30); });
    await main.screenshot({ path: path.join(out, String(i).padStart(3, "0") + ".png") });
  }
  await browser.close();
})();
