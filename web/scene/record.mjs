// Writes docs/images/lab.gif and lab.mp4 from a simulated run: `node record.mjs` in web/scene,
// after `node build.mjs`. Every frame is drawn at a fixed time, so a slow machine gives the same
// video. Needs Chrome, ffmpeg, playwright-core (PLAYWRIGHT) and the project's Python (PYTHON).
// `node record.mjs stills DIR` only writes a few frames, to look at them.
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT || "playwright-core");
const images = here("../../docs/images/");

// Each clip: [run, from, to] in seconds of simulated time. Clips are joined by a dip of `fade`
// seconds, to black and back, so that two texts are never on top of each other; the GIF also
// joins its end to its start, so that the loop has no cut.
const OUTPUTS = {
  gif: { fps: 10, fade: 0.3, loop: true, clips: [["free", 2.0, 4.0], ["push", 1.0, 6.0]] },
  mp4: { fps: 30, fade: 0.4, loop: false, clips: [["free", 0, 6.0], ["push", 0.4, 6.5]] },
};

const ffmpeg = (...args) => execFileSync("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", ...args], { stdio: "inherit" });
const png = (dir, name, k) => `${dir}/${name}${String(k).padStart(4, "0")}.png`;

const temp = mkdtempSync(`${tmpdir()}/lab-video-`);
execFileSync(process.env.PYTHON || here("../../.venv/bin/python"), [here("runs.py"), "video", `${temp}/runs.json`], { stdio: "inherit" });

const browser = await chromium.launch({
  executablePath: process.env.CHROME || "/usr/bin/google-chrome",
  args: ["--use-angle=gl-egl", "--ignore-gpu-blocklist"],
});
const page = await browser.newPage({ viewport: { width: 800, height: 450 }, deviceScaleFactor: 1.6 });
const problems = [];
page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
page.on("pageerror", (e) => problems.push(e.message));
await page.goto(new URL("video.html", import.meta.url).href);
await page.evaluate((data) => window.video.load(data), JSON.parse(readFileSync(`${temp}/runs.json`, "utf8")));

let clock = 0;
async function shoot(kind, t, path) {
  const mode = await page.evaluate(([k, at, c]) => window.video.frame(k, at, c), [kind, t, clock]);
  if (mode !== "webgl" || problems.length) throw new Error(`drawing failed: ${mode} ${problems.join("; ")}`);
  if (path) await page.screenshot({ path });
}

// The frames of one clip. The camera follows from the first one.
async function clip(dir, name, [kind, from, to], fps) {
  clock += 10;
  const count = Math.round((to - from) * fps);
  for (let k = 0; k < count; k++) {
    await shoot(kind, from + k / fps, png(dir, name, k));
    clock += 1 / fps;
  }
  return count;
}

function assemble(dir, { fps, fade, loop }, counts) {
  const n = Math.round(fade * fps);
  let out = 0;
  const put = (path) => copyFileSync(path, png(dir, "out", out++));
  const mix = (a, b) => {
    for (let k = 0; k < n; k++) {
      const w = (k + 1) / (n + 1);
      ffmpeg("-i", a(k), "-i", b(k), "-filter_complex", `[0]format=rgb24[a];[1]format=rgb24[b];[a][b]blend=all_expr='A*${Math.max(0, 1 - 2 * w)}+B*${Math.max(0, 2 * w - 1)}'`, "-frames:v", "1", png(dir, "out", out++));
    }
  };
  counts.forEach((count, i) => {
    const name = `clip${i}_`;
    const first = i === 0 && !loop ? 0 : n;
    const end = i === counts.length - 1 && !loop ? count : count - n;
    for (let k = first; k < end; k++) put(png(dir, name, k));
    const next = i + 1 < counts.length ? i + 1 : loop ? 0 : null;
    if (next !== null) mix((k) => png(dir, name, count - n + k), (k) => png(dir, `clip${next}_`, k));
  });
  return out;
}

if (process.argv[2] === "stills") {
  const dir = process.argv[3];
  mkdirSync(dir, { recursive: true });
  for (const [kind, t] of [["free", 2.5], ["free", 4.3], ["push", 1.8], ["push", 3.9], ["push", 5.2]]) {
    clock += 10;
    await shoot(kind, t, `${dir}/${kind}-${t}.png`);
  }
} else {
  mkdirSync(images, { recursive: true });
  for (const [format, spec] of Object.entries(OUTPUTS).filter(([f]) => !process.env.ONLY || f === process.env.ONLY)) {
    const dir = `${temp}/${format}`;
    mkdirSync(dir);
    const counts = [];
    for (const [i, c] of spec.clips.entries()) counts.push(await clip(dir, `clip${i}_`, c, spec.fps));
    const total = assemble(dir, spec, counts);
    const input = ["-framerate", String(spec.fps), "-i", `${dir}/out%04d.png`];
    const file = `${images}lab.${format}`;
    if (format === "gif") {
      ffmpeg(...input, "-filter_complex",
        // A light temporal denoise and no dithering keep the moving grass small enough.
        "scale=800:450:flags=lanczos,hqdn3d=4:3:0:0,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
        "-loop", "0", file);
    } else {
      ffmpeg(...input, "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", file);
    }
    console.log(`${file}: ${(total / spec.fps).toFixed(1)} s, ${total} frames, ${(statSync(file).size / 1e6).toFixed(1)} MB`);
  }
}
await browser.close();
if (process.env.KEEP) console.log(temp);
else rmSync(temp, { recursive: true });
