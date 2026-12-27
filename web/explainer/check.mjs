// Checks of the built page in a real browser, for what the Python tests cannot see:
//   PLAYWRIGHT=/path/to/playwright-core node check.mjs
// no line of the explanation thicker than 1.5 px, no console error, nothing wider than the window,
// the whole talk forward and back with the keys of a remote, its two paths, the detours from the
// overview, and the two films step by step. Exit code 1 if something fails.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT || "playwright-core");
const url = new URL("../index.html", import.meta.url).href;
const browser = await chromium.launch({
  executablePath: process.env.CHROME || "/usr/bin/google-chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
const problems = [];
// The keys that talk.js acts on: each must be in its list of shortcuts.
const talkjs = readFileSync(new URL("talk.js", import.meta.url), "utf8");
const listed = (name) => JSON.parse(`[${new RegExp(`${name} = \\[([^\\]]*)\\]`).exec(talkjs)[1]}]`);
const KEYS = [...listed("FORWARD"), ...listed("BACK"), "Escape",
  ...[.../const shortcut = \{(.*?)\}\[key\]/.exec(talkjs)[1].matchAll(/(?:^\s*|, )"?([a-z?])"?:/g)].map((m) => m[1])];
const SHORT = ["problem", "reality", "knode", "training", "predict", "wrench", "closing"];
const present = async (page, which) => {
  await page.click("#present");
  await page.click(`#talkpaths button:nth-of-type(${which === "short" ? 1 : 2})`);
};

// The two paths and the detours, with the keys of a remote and the shortcuts.
async function paths(page, fail) {
  const press = (key) => page.keyboard.press(key);
  const state = () => page.evaluate(() => ({
    id: document.querySelector(".now")?.id,
    later: document.querySelectorAll(".now .later, .now .gone").length,
    count: document.querySelector("#talkbar span").textContent,
    home: !document.querySelector("#talkbar .home").hidden,
    open: document.querySelector("dialog[open]")?.id || "",
    talk: document.body.classList.contains("talk"),
  }));
  const same = (a, b) => a.id === b.id && a.later === b.later && a.count === b.count;
  const expect = (right, what, found) => right || fail(`${what}: ${JSON.stringify(found)}`);

  // Present: the short path is the default.
  await page.click("#present");
  await press("Enter");
  let now = await state();
  expect(now.talk && now.id === "problem" && now.count === "1 / 7", "Enter does not start the short path", now);
  await press("Escape");

  for (const which of ["short", "full"]) {
    await present(page, which);
    const total = which === "short" ? SHORT.length : 16;
    const seen = [];
    let presses = 0;
    for (; presses < 90; presses++) {
      now = await state();
      if (seen.at(-1) !== now.id) {
        seen.push(now.id);
        expect(now.count === `${seen.length} / ${total}` && !now.home, `${which} path, counter`, now);
      }
      if (now.id === "closing") break;
      await press("PageDown");
    }
    expect(seen.length === total && (which === "full" || String(seen) === String(SHORT)), `${which} path`, seen);
    await press("PageDown");
    expect((await state()).id === "closing", `${which} path does not end on the closing screen`, await state());
    for (let i = 0; i < presses; i++) await press("PageUp");
    now = await state();
    expect(now.id === "problem" && now.count === `1 / ${total}`, `${which} path, going back ends`, now);
    await press("Escape");
  }

  // Every backup screen, from the start of a screen and from the middle of a build.
  await present(page, "short");
  const all = await page.evaluate(() => [...document.querySelectorAll(".screen, #simulator")].map((s) => s.id));
  const backup = all.filter((id) => !SHORT.includes(id));
  const jump = async (id) => {
    for (const key of ["o", ...String(all.indexOf(id) + 1), "Enter"]) await press(key);
  };
  const origins = [];
  origins.push(await state());
  // The middle of a build: the numbers of screen 14 still wait.
  for (let i = 0; i < 40 && !((await state()).id === "wrench"); i++) await press("PageDown");
  await press("PageDown");
  origins.push(await state());
  expect(origins[1].id === "wrench" && origins[1].later > 0, "no build step to come back to", origins[1]);
  for (const origin of [origins[1], null]) {
    if (!origin) for (let i = 0; i < 40 && (await state()).id !== "problem"; i++) await press("PageUp");
    const from = await state();
    for (const id of backup) {
      await jump(id);
      now = await state();
      expect(now.id === id && now.count === "Backup" && now.home && !now.open, `jump to ${id}`, now);
      await press("b");
      now = await state();
      expect(same(now, from), `B from ${id} does not return`, [from, now]);
      // Past either end of a backup screen.
      for (const key of ["PageDown", "PageUp"]) {
        await jump(id);
        let i = 0;
        for (; i < 20 && (await state()).count === "Backup"; i++) await press(key);
        now = await state();
        expect(same(now, from) && (key === "PageDown" || i === 1), `${key} past ${id} does not return`, [from, now]);
      }
    }
    // A second jump does not overwrite the point to return to, and the button returns too.
    await jump(backup[0]);
    await jump(backup[1]);
    await page.click("#talkbar .home");
    expect(same(await state(), from), "after two jumps, Back to the talk", await state());
  }
  // One press too many on a screen of the path does not lose the point.
  const left = await state();
  await jump("training");
  for (let i = 0; i < 20 && (await state()).id === "training"; i++) await press("PageDown");
  now = await state();
  await press("b");
  expect(now.id === "predict" && same(await state(), left), "B after moving on", [now, await state()]);
  // After moving on, the next jump begins a new detour.
  await jump("closing");
  await press("PageUp");
  now = await state();
  await jump(backup[0]);
  await press("b");
  expect(same(await state(), now) && now.id === "wrench", "B after a second detour", await state());

  // The overview and the shortcuts close without leaving the talk or touching the screen.
  const before = await state();
  for (const [opens, closes] of [["o", "Escape"], ["o", "o"], ["?", "Escape"], ["?", "?"]]) {
    await press(opens);
    for (const key of ["ArrowRight", "PageDown", "ArrowLeft", "b"]) await press(key);
    expect((await state()).open === (opens === "o" ? "overview" : "shortcuts") && same(await state(), before), `behind ${opens}`, await state());
    await press(closes);
    now = await state();
    expect(now.talk && !now.open && same(now, before), `${closes} after ${opens}`, now);
  }
  await press("o");
  const tiles = await page.evaluate(() => [...document.querySelectorAll("#overview li button")].map((b) => ({ picture: !!b.querySelector("img"), short: !!b.querySelector("em"), current: b.getAttribute("aria-current") === "true", focus: b === document.activeElement })));
  expect(tiles.length === 16 && tiles.every((t) => t.picture) && tiles.filter((t) => t.short).length === 7, "the overview", tiles);
  expect(tiles.findIndex((t) => t.current) === all.indexOf("wrench") && tiles[all.indexOf("wrench")].focus, "the current screen is not selected", tiles);
  await press("ArrowLeft");
  await press("Enter");
  expect((await state()).id === all[all.indexOf("wrench") - 1], "arrows and Enter in the overview", await state());
  await press("b");
  await press("o");
  await page.click("#overview li:nth-child(2) button");
  expect((await state()).id === all[1], "a click in the overview", await state());
  await press("b");

  await press("?");
  const keys = await page.evaluate(() => [...document.querySelectorAll("#shortcuts dt")].flatMap((n) => (n.dataset.keys === " " ? [" "] : n.dataset.keys.split(" "))));
  expect(KEYS.length >= 11 && KEYS.every((k) => keys.includes(k)), "shortcuts that are not listed", KEYS.filter((k) => !keys.includes(k)));
  await press("?");

  // The simulator: its controls keep their keys, the shortcuts work all the same.
  await jump("simulator");
  const covered = await page.evaluate(() => {
    const bar = document.getElementById("talkbar").getBoundingClientRect(), sim = document.getElementById("simulator").getBoundingClientRect();
    return { under: sim.bottom - bar.top, left: bar.left, right: bar.right - innerWidth, height: bar.height };
  });
  expect(covered.under <= 0.5 && covered.left >= 0 && covered.right <= 0 && covered.height < 44, "the bar in the simulator", covered);
  for (const control of ["#restart", "#maneuver input", "#tab-predict"]) {
    await page.focus(control);
    await press("o");
    expect((await state()).open === "overview", `O with ${control} in focus`, await state());
    await press("Escape");
    await page.focus(control);
    await press("?");
    expect((await state()).open === "shortcuts", `? with ${control} in focus`, await state());
    await press("?");
    await page.focus(control);
    await press("b");
    expect((await state()).id === "wrench", `B with ${control} in focus`, await state());
    await jump("simulator");
  }
  await page.focus("#model");
  await press("o");
  expect(!(await state()).open, "O in a select opens the overview", await state());
  await press("Escape");
  expect(!(await state()).talk && !(await page.evaluate(() => document.querySelector("dialog[open]"))), "Escape does not leave", await state());
}
const settled = (page) => page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(done, 30)))));
const thick = () => [...document.querySelectorAll(".explain svg *")].filter((n) => {
  const s = getComputedStyle(n);
  if (s.stroke === "none" || s.stroke === "rgba(0, 0, 0, 0)" || s.strokeOpacity === "0" || n.closest(".katex, .hit") || !n.getClientRects().length) return false;
  const zoom = s.vectorEffect === "non-scaling-stroke" ? 1 : n.getScreenCTM()?.a ?? 1;
  // The box of a plot is measured in whole pixels: its lines may grow by a thousandth.
  return parseFloat(s.strokeWidth) * zoom > 1.51;
}).map((n) => `${n.closest("[id]").id} ${n.tagName}.${n.className.baseVal} ${getComputedStyle(n).strokeWidth}`);

await Promise.all([[1920, 1080], [1280, 720], [390, 844]].map(async ([width, height]) => {
  const page = await browser.newPage({ viewport: { width, height } });
  const fail = (what) => problems.push(`${width}x${height}: ${what}`);
  page.on("pageerror", (e) => fail(e.message));
  page.on("console", (m) => m.type() === "error" && fail(m.text()));
  await page.addInitScript(() => { Element.prototype.requestFullscreen = undefined; });
  await page.goto(url);
  await page.evaluate(() => document.fonts.ready);
  // The plots are drawn again one frame after a change of size.
  const settle = () => settled(page);
  const lines = async (where) => { await settle(); for (const l of new Set(await page.evaluate(thick))) fail(`${where}: thick line, ${l}`); };
  await lines("page");
  if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)) fail("the page is wider than the window");
  await present(page, "full");
  const now = () => page.evaluate(() => document.querySelector(".now").id);
  const visited = [];
  let presses = 0;
  while (presses < 80) {
    const id = await now();
    if (visited.at(-1) !== id) { visited.push(id); await lines(`talk, ${id}`); }
    if (id === "closing") break;
    await page.keyboard.press(["ArrowRight", " ", "PageDown"][presses++ % 3]);
  }
  if (visited.length !== 16) fail(`screens reached: ${visited}`);
  for (let i = 0; i < presses; i++) await page.keyboard.press(i % 2 ? "PageUp" : "ArrowLeft");
  if ((await now()) !== "problem") fail(`going back ends on ${await now()}`);
  await page.keyboard.press("Escape");
  if (await page.evaluate(() => document.body.classList.contains("talk") || document.querySelector(".later"))) fail("Escape does not restore the page");
  console.log(`${width}x${height}: ${visited.length} screens, ${presses} key presses`);
  await paths(page, fail);
  await page.close();
}));

// How long a detour takes, one page at a time so that nothing competes with it: from O to each
// backup screen, built, and from B to the talk.
for (const [width, height] of [[1280, 720], [1920, 1080]]) {
  const page = await browser.newPage({ viewport: { width, height } });
  await page.addInitScript(() => { Element.prototype.requestFullscreen = undefined; });
  await page.goto(url);
  await present(page, "short");
  const all = await page.evaluate(() => [...document.querySelectorAll(".screen, #simulator")].map((s) => s.id));
  const slowest = { "O to a backup screen": 0, "B to the talk": 0 };
  const timed = async (name, keys) => {
    const began = Date.now();
    for (const key of keys) await page.keyboard.press(key);
    await settled(page);
    slowest[name] = Math.max(slowest[name], Date.now() - began);
  };
  for (const [i, id] of all.entries()) {
    if (SHORT.includes(id)) continue;
    await timed("O to a backup screen", ["o", ...String(i + 1), "Enter"]);
    await timed("B to the talk", ["b"]);
  }
  console.log(`${width}x${height}: ${Object.entries(slowest).map(([k, v]) => `${k} at most ${v} ms`).join(", ")}`);
  for (const [k, v] of Object.entries(slowest)) if (v > 2000) problems.push(`${width}x${height}: ${k} takes ${v} ms`);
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
  await present(page, "full");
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
