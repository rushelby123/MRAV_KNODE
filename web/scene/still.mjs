// The still of the drawing comparison (web/explainer/drawing-styles.html).
//   node still.mjs
// renders the Three.js hexarotor of the scene, light grey with a soft contact shadow, with the
// camera of web/explainer/drawing.js (so that the SVG annotations are registered with it), writes
// web/explainer/drawing-b.png, copies the needed labels into the comparison page, checks that no
// label covers a line, and saves docs/images/drawing-styles.png. PLAYWRIGHT points to a
// playwright-core install, NODE_MODULES to a folder with three and esbuild (default ./node_modules).
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const require = createRequire(import.meta.url);
const modules = process.env.NODE_MODULES || here("node_modules");
const { build } = require(join(modules, "esbuild"));
const { chromium } = require(process.env.PLAYWRIGHT || "playwright-core");
const Drawing = require("../explainer/drawing.js");

const page_ = here("../explainer/drawing-styles.html");
const png = here("../explainer/drawing-b.png");

// ---------- labels of the comparison page ----------
const math = JSON.parse(readFileSync(here("../explainer/dist/math.json"), "utf8"));
const labels = Object.fromEntries(["x_W", "y_W", "z_W", "x_B", "y_B", "z_B", "@p", "@FW", "@FB", "@FA", "@gammai"].map((k) => [k, math.labels[k]]));
const inline = `<!-- labels: written by web/scene/still.mjs from dist/math.json -->\n<script>const MATH = ${JSON.stringify({ labels }).replace(/</g, "\\u003c")};</script>\n<!-- /labels -->`;
writeFileSync(page_, readFileSync(page_, "utf8").replace(/<!-- labels[\s\S]*<!-- \/labels -->/, () => inline));

// ---------- render ----------
const entry = `
import * as THREE from "three";
import { buildDrone } from "./drone.js";

window.still = ({ camera: c, pose, spin, ground, width, height }) => {
  const ratio = 2, W = width * ratio, H = height * ratio;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setSize(W, H, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const camera = new THREE.PerspectiveCamera((2 * Math.atan(height / 2 / c.f) * 180) / Math.PI, width / height, 0.05, 40);
  camera.up.set(0, 0, 1);
  camera.position.set(...c.eye);
  camera.lookAt(...c.target);
  camera.setViewOffset(width, height, width / 2 - c.centre[0], height / 2 - c.centre[1], width, height);
  camera.updateProjectionMatrix();

  const model = buildDrone("hexarotor", { color: "#ffffff" });
  const set = (m, color, extra) => { m.color.set(color); Object.assign(m, extra); m.needsUpdate = true; };
  model.group.traverse((o) => {
    const m = o.material;
    if (!m) return;
    if (m.isMeshStandardMaterial) {
      const was = m.color.getHex();
      const grey = was === 0x1b1f24 ? 0xa9b0b8 : was === 0x9aa3ad ? 0xc6cbd1 : was === 0x14171b ? 0x6f7782 : 0xe4e7ea;
      set(m, grey, { roughness: 0.6, metalness: 0, transparent: false, opacity: 1, depthWrite: true });
    } else if (!m.map) set(m, 0xa0a8b1, { opacity: 0.8 });
    o.castShadow = o.receiveShadow = !m.transparent;
  });
  // Blades at the same angles as in the line drawing.
  model.spin(spin.map((a) => (a * Math.PI) / 180), []);
  const R = pose.R;
  const m4 = new THREE.Matrix4().set(R[0][0], R[0][1], R[0][2], pose.at[0], R[1][0], R[1][1], R[1][2], pose.at[1], R[2][0], R[2][1], R[2][2], pose.at[2], 0, 0, 0, 1);
  const body = new THREE.Group();
  body.applyMatrix4(m4);
  body.add(model.group);

  const scene = new THREE.Scene();
  scene.add(body, new THREE.HemisphereLight(0xffffff, 0x69727d, 1.9));
  const sun = new THREE.DirectionalLight(0xffffff, 1.8);
  sun.position.set(1.2, -0.9, 2.6);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -0.8, right: 0.8, top: 0.8, bottom: -0.8, near: 0.5, far: 6 });
  sun.shadow.radius = 5;
  sun.shadow.bias = -0.0003;
  sun.shadow.normalBias = 0.006;
  scene.add(sun);

  const out = document.createElement("canvas");
  out.width = W;
  out.height = H;
  const ctx = out.getContext("2d");

  // Contact shadow: the drone flattened on a plane below it, seen by the same camera, blurred.
  const black = new THREE.MeshBasicMaterial({ color: 0x1b1f24, side: THREE.DoubleSide });
  const flat = new THREE.Group();
  flat.position.z = ground;
  flat.scale.z = 1e-4;
  flat.add(body);
  scene.add(flat);
  scene.overrideMaterial = black;
  // The blur discs are invisible: keep them out of the silhouette.
  const hidden = [];
  model.group.traverse((o) => o.material?.map && (o.visible = false, hidden.push(o)));
  renderer.render(scene, camera);
  for (const [blur, alpha] of [[44, 0.13], [16, 0.04]]) {
    ctx.filter = "blur(" + blur + "px)";
    ctx.globalAlpha = alpha;
    ctx.drawImage(renderer.domElement, 0, 0);
  }
  ctx.filter = "none";
  ctx.globalAlpha = 1;

  scene.overrideMaterial = null;
  scene.add(body);
  renderer.render(scene, camera);
  ctx.drawImage(renderer.domElement, 0, 0);
  // Fewer levels in the soft gradients: a much smaller PNG, no visible banding.
  const image = ctx.getImageData(0, 0, W, H);
  for (let i = 0; i < image.data.length; i++) image.data[i] = Math.min(255, Math.round(image.data[i] / 3) * 3);
  ctx.putImageData(image, 0, 0);
  // Check of the registration: the camera and the SVG projection on the same points.
  const probe = [[0.39, 0, 0.1], [-0.3, 0.4, -0.2]].map((p) => {
    const v = new THREE.Vector3(...p).project(camera);
    return { p, at: [((v.x + 1) / 2) * width, ((1 - v.y) / 2) * height] };
  });
  return { url: out.toDataURL("image/png"), probe };
};
`;
const bundle = await build({
  stdin: { contents: entry, resolveDir: here("src"), loader: "js" },
  bundle: true,
  format: "iife",
  write: false,
  nodePaths: [modules],
});

const browser = await chromium.launch({
  executablePath: process.env.CHROME || "/usr/bin/google-chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
const tmp = mkdtempSync(join(tmpdir(), "still-"));
let failed = false;
try {
  const page = await browser.newPage();
  writeFileSync(join(tmp, "s.html"), "<!doctype html><body></body>");
  await page.goto(pathToFileURL(join(tmp, "s.html")).href);
  await page.addScriptTag({ content: bundle.outputFiles[0].text });
  const { FRAMES } = Drawing;
  const project = Drawing.view(FRAMES.view);
  const { url, probe } = await page.evaluate((o) => window.still(o), {
    camera: project.camera, pose: FRAMES.pose, spin: Drawing.SPIN, ground: FRAMES.ground, width: FRAMES.width, height: FRAMES.height,
  });
  const error = Math.max(...probe.map(({ p, at }) => Math.hypot(...project(p).map((v, i) => v - at[i]))));
  writeFileSync(png, Buffer.from(url.split(",")[1], "base64"));
  console.log(`drawing-b.png ${(statSync(png).size / 1024).toFixed(0)} kB, registration error ${error.toExponential(1)} units`);
  failed ||= error > 0.05;

  mkdirSync(here("../../docs/images"), { recursive: true });
  for (const [width, shot] of [[1100, here("../../docs/images/drawing-styles.png")], [390, process.env.SHOT_390]]) {
    const view = await browser.newPage({ viewport: { width, height: 300 } });
    const problems = [];
    view.on("console", (m) => m.type() === "error" && problems.push(m.text()));
    view.on("pageerror", (e) => problems.push(e.message));
    await view.goto(pathToFileURL(page_).href);
    await view.evaluate(() => document.fonts.ready);
    await view.waitForFunction(() => [...document.images].every((i) => i.complete && i.naturalWidth));
    problems.push(...(await view.evaluate(overlaps)));
    if (shot) await view.screenshot({ path: shot, fullPage: true });
    console.log(`${width} px: ${problems.length ? problems.join("\n  ") : "no label over a line, a part or another label"}`);
    failed ||= problems.length > 0;
    await view.close();
  }
} finally {
  await browser.close();
  rmSync(tmp, { recursive: true, force: true });
}
process.exitCode = failed ? 1 : 0;

// In the page: every label against the lines and outlines of its SVG, sampled every unit, the
// inside of the filled parts, the other labels, and the frame of the drawing. The render has its
// parts where style A has them, so A stands for both.
function overlaps() {
  const found = [];
  for (const box of document.querySelectorAll(".drawingbox")) {
    const svg = box.querySelector("svg"), frame = box.getBoundingClientRect(), matrix = svg.getScreenCTM();
    const points = [];
    for (const e of svg.querySelectorAll("path, line")) {
      const length = e.getTotalLength();
      for (let s = 0; s <= length; s += 1) points.push(e.getPointAtLength(s).matrixTransform(matrix));
    }
    const fills = [...svg.querySelectorAll(".drone path")].filter((e) => e.getAttribute("fill") !== "none");
    const labels = [...box.querySelectorAll(".mathlabel")].map((l) => ({ l, r: l.querySelector(".katex-html").getBoundingClientRect() }));
    labels.forEach(({ l, r }, i) => {
      const name = l.querySelector("annotation")?.textContent || l.textContent;
      const inside = (p) => p.x > r.left && p.x < r.right && p.y > r.top && p.y < r.bottom;
      if (points.some(inside)) found.push(`${name} over a line`);
      if (!l.classList.contains("onpart")) {
        const inverse = matrix.inverse();
        const covered = [0.1, 0.5, 0.9].some((u) => [0.2, 0.5, 0.8].some((v) => {
          const p = new DOMPoint(r.left + u * r.width, r.top + v * r.height).matrixTransform(inverse);
          return fills.some((e) => e.isPointInFill(p));
        }));
        if (covered) found.push(`${name} over a part`);
      }
      if (r.left < frame.left || r.right > frame.right || r.top < frame.top || r.bottom > frame.bottom) found.push(`${name} outside the drawing`);
      for (const other of labels.slice(i + 1)) {
        const o = other.r;
        if (r.left < o.right && o.left < r.right && r.top < o.bottom && o.top < r.bottom) found.push(`${name} over another label`);
      }
      if (parseFloat(getComputedStyle(l).fontSize) < 14) found.push(`${name} smaller than 14 px`);
    });
  }
  return found;
}
