// The stills of the drawings (web/explainer/stills/*.webp).
//   node still.mjs
// renders the Three.js hexarotor of the scene, light grey with a soft contact shadow and no
// outlines, with the cameras of web/explainer/drawing.js (so that the SVG on top is registered),
// copies the labels into the preview page web/explainer/drawing-styles.html, and checks every
// figure at 1000 and 340 px: no label over a line, a part or another label, no line above 1.5 px.
// PLAYWRIGHT points to a playwright-core install, NODE_MODULES to a folder with three and esbuild
// (default ./node_modules). SHOTS=dir also saves screenshots of every figure, light and dark.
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

const preview = here("../explainer/drawing-styles.html");
const TALK = JSON.parse(readFileSync(here("../../results/talk.json"), "utf8"));
const stills = here("../explainer/stills");

// ---------- labels of the preview page ----------
const math = JSON.parse(readFileSync(here("../explainer/dist/math.json"), "utf8"));
const wanted = [
  "x_W", "y_W", "z_W", "x_B", "y_B", "z_B", "@p", "@FW", "@FB", "@FA", "x_{A_i}", "y_{A_i}", "z_{A_i}", "@gammai", "@Omega", "@taui",
  "-@m\\,@g\\,@zW", "@fa", "@fe", "@taua", "@taue", "@omega", "-@omega\\times @J\\,@omega", ...[1, 2, 3, 4, 5, 6].map((i) => `@gamma{\\gamma_${i}}`), "@x", "@y", "@xbar", "@xhat", "@phi", "@fhat",
];
const missing = wanted.filter((k) => !math.labels[k]);
if (missing.length) throw new Error(`labels missing from dist/math.json: ${missing.join("  ")}`);
const labels = Object.fromEntries(wanted.map((k) => [k, math.labels[k]]));
const json = (v) => JSON.stringify(v).replace(/</g, "\\u003c");
const inline = `<!-- labels: written by web/scene/still.mjs from dist/math.json and results/talk.json -->\n<script>const MATH = ${json({ labels })};\nconst TALK = ${json({ paths: TALK.paths })};</script>\n<!-- /labels -->`;
writeFileSync(preview, readFileSync(preview, "utf8").replace(/<!-- labels[\s\S]*<!-- \/labels -->/, () => inline));

// ---------- render ----------
const entry = `
import * as THREE from "three";
import { buildDrone } from "./drone.js";
import { rotorLayout, setTilt } from "./geometry.js";

window.still = ({ camera: c, R, tilt, only, spin, width, height, others }) => {
  const ratio = 2, W = width * ratio, H = height * ratio;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setSize(W, H, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.localClippingEnabled = true;

  const camera = new THREE.PerspectiveCamera((2 * Math.atan(height / 2 / c.f) * 180) / Math.PI, width / height, 0.05, 40);
  camera.up.set(0, 0, 1);
  camera.position.set(...c.eye);
  camera.lookAt(...c.target);
  camera.setViewOffset(width, height, width / 2 - c.centre[0], height / 2 - c.centre[1], width, height);
  camera.updateProjectionMatrix();

  setTilt(tilt);
  const set = (m, color, extra) => { m.color.set(color); Object.assign(m, extra); m.needsUpdate = true; };
  // tint: the colour of a ghost; without it the light grey drone.
  const grey = (tint) => {
    const model = buildDrone("hexarotor", { color: "#ffffff" });
    model.group.traverse((o) => {
      const m = o.material;
      if (!m) return;
      if (m.isMeshStandardMaterial) {
        const was = m.color.getHex();
        const shade = was === 0x1b1f24 ? 0xaab1b9 : was === 0x9aa3ad ? 0xc6cbd1 : was === 0x14171b ? 0x848c96 : 0xe4e7ea;
        set(m, tint ?? shade, { roughness: 0.6, metalness: 0, transparent: false, opacity: 1, depthWrite: true });
      } else if (m.map) o.visible = false; // the blur disc: no fill
      else if (tint) o.visible = false; // the rings of a ghost are drawn in SVG
      else set(m, 0x8f98a3, { opacity: 0.4 }); // the rim: a very light ring
      o.castShadow = o.receiveShadow = !m.transparent && only === null; // no shadow stripes close up
    });
    return model;
  };
  const model = grey();
  // Thinner rings than in the flying scene.
  const thin = new THREE.TorusGeometry(0.1428, only === null ? 0.0016 : 0.0007, 6, 160);
  model.group.traverse((o) => o.geometry?.type === "TorusGeometry" && (o.geometry = thin));
  model.spin(spin.map((a) => (a * Math.PI) / 180), []);

  if (only !== null) {
    // Close-up: one rotor and the outer part of its arm.
    const rotor = rotorLayout("hexarotor")[only];
    const radial = new THREE.Vector3(Math.cos(rotor.angle), Math.sin(rotor.angle), 0);
    const side = new THREE.Vector3(-radial.y, radial.x, 0);
    const planes = [new THREE.Plane(radial, -0.21), new THREE.Plane(side, 0.07), new THREE.Plane(side.clone().negate(), 0.07)];
    model.group.children.forEach((child) => {
      if (child.isMesh) child.material.clippingPlanes = planes;
      else if (Math.hypot(child.position.x - rotor.pos[0], child.position.y - rotor.pos[1]) > 0.01) child.visible = false;
    });
  }

  const m4 = new THREE.Matrix4().set(R[0][0], R[0][1], R[0][2], 0, R[1][0], R[1][1], R[1][2], 0, R[2][0], R[2][1], R[2][2], 0, 0, 0, 0, 1);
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

  if (others) {
    // Screens 7 and 9: the ghosts first, each drawn whole and then made faint, the real one last.
    const place = (group, { R: q, at }) => {
      const holder = new THREE.Group();
      holder.applyMatrix4(new THREE.Matrix4().set(q[0][0], q[0][1], q[0][2], at[0], q[1][0], q[1][1], q[1][2], at[1], q[2][0], q[2][1], q[2][2], at[2], 0, 0, 0, 1));
      holder.add(group);
      return holder;
    };
    scene.remove(body);
    for (const other of others.filter((o) => o.tint)) {
      const ghost = grey(other.tint);
      ghost.group.traverse((o) => o.geometry?.type === "TorusGeometry" && (o.visible = false));
      ghost.spin(spin.map((a) => (a * Math.PI) / 180), []);
      const holder = place(ghost.group, other);
      scene.add(holder);
      renderer.render(scene, camera);
      ctx.globalAlpha = 0.3;
      ctx.drawImage(renderer.domElement, 0, 0);
      ctx.globalAlpha = 1;
      scene.remove(holder);
    }
    scene.add(place(model.group, others.find((o) => !o.tint)));
  } else if (only === null) {
    // Contact shadow: the drone flattened on a plane below it, seen by the same camera, blurred.
    const black = new THREE.MeshBasicMaterial({ color: 0x1b1f24, side: THREE.DoubleSide });
    const flat = new THREE.Group();
    flat.position.z = -0.21;
    flat.scale.z = 1e-4;
    flat.add(body);
    scene.add(flat);
    scene.overrideMaterial = black;
    const rims = [];
    model.group.traverse((o) => o.material?.transparent && o.visible && rims.push(o));
    rims.forEach((o) => (o.visible = false));
    renderer.render(scene, camera);
    ctx.filter = "blur(34px)";
    ctx.globalAlpha = 0.11;
    ctx.drawImage(renderer.domElement, 0, 0);
    ctx.filter = "none";
    ctx.globalAlpha = 1;
    // The shadow fades out before the frame instead of being cut by it.
    const edge = ctx.createLinearGradient(0, 0.82 * H, 0, 0.98 * H);
    edge.addColorStop(0, "rgba(0,0,0,0)");
    edge.addColorStop(1, "rgba(0,0,0,1)");
    ctx.globalCompositeOperation = "destination-out";
    ctx.fillStyle = edge;
    ctx.fillRect(0, 0.82 * H, W, 0.18 * H);
    ctx.globalCompositeOperation = "source-over";
    rims.forEach((o) => (o.visible = true));
    scene.overrideMaterial = null;
    scene.add(body);
  }
  renderer.render(scene, camera);
  ctx.drawImage(renderer.domElement, 0, 0);

  if (only !== null) {
    // The cut end of the arm fades out instead of stopping.
    const rotor = rotorLayout("hexarotor")[only];
    const px = (r) => {
      const v = new THREE.Vector3(r * Math.cos(rotor.angle), r * Math.sin(rotor.angle), 0).project(camera);
      return [((v.x + 1) / 2) * W, ((1 - v.y) / 2) * H];
    };
    const from = px(0.21), to = px(0.3);
    const fade = ctx.createLinearGradient(...from, ...to);
    fade.addColorStop(0, "rgba(0,0,0,1)");
    fade.addColorStop(1, "rgba(0,0,0,0)");
    ctx.globalCompositeOperation = "destination-out";
    ctx.fillStyle = fade;
    ctx.fillRect(0, 0, W, H);
  }
  // Check of the registration: the camera and the SVG projection on the same points.
  const probe = [[0.39, 0, 0.1], [-0.3, 0.4, -0.2]].map((p) => {
    const v = new THREE.Vector3(...p).project(camera);
    return { p, at: [((v.x + 1) / 2) * width, ((1 - v.y) / 2) * height] };
  });
  renderer.dispose();
  return { url: out.toDataURL("image/webp", 0.86), probe };
};
`;
// The tilt of the scene is a constant: make it settable, for the parallel rotors.
const tiltable = {
  name: "tilt",
  setup(b) {
    b.onLoad({ filter: /geometry\.js$/ }, ({ path }) => {
      const source = readFileSync(path, "utf8");
      const out = source.replace("const TILT =", "export const setTilt = (t) => (TILT = t);\nlet TILT =");
      if (out === source) throw new Error("TILT not found in geometry.js");
      return { contents: out, loader: "js" };
    });
  },
};
const bundle = await build({
  stdin: { contents: entry, resolveDir: here("src"), loader: "js" },
  bundle: true,
  format: "iife",
  write: false,
  nodePaths: [modules],
  plugins: [tiltable],
});

const browser = await chromium.launch({
  executablePath: process.env.CHROME || "/usr/bin/google-chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
const tmp = mkdtempSync(join(tmpdir(), "still-"));
let failed = false;
const uris = {};
try {
  const page = await browser.newPage();
  writeFileSync(join(tmp, "s.html"), "<!doctype html><body></body>");
  await page.goto(pathToFileURL(join(tmp, "s.html")).href);
  await page.addScriptTag({ content: bundle.outputFiles[0].text });
  mkdirSync(stills, { recursive: true });
  for (const [name, spec] of Object.entries(Drawing.FIGURES)) {
    const project = Drawing.view(spec.view);
    const { url, probe } = await page.evaluate((o) => window.still(o), {
      camera: project.camera, R: spec.R ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]], tilt: spec.tilt ?? Drawing.PARAMS.tilt, only: spec.only ?? null,
      spin: Drawing.SPIN, width: spec.width ?? Drawing.WIDTH, height: spec.height ?? Drawing.HEIGHT,
      others: spec.paths?.map((key) => ({
        at: TALK.paths[key].at(-1),
        R: Drawing.fromQuaternion(TALK.paths.end_attitude[key]),
        tint: { physics: "#e0782e", knode: "#4a8ae6" }[key] ?? null,
      })) ?? null,
    });
    const error = Math.max(...probe.map(({ p, at }) => Math.hypot(...project(p).map((v, i) => v - at[i]))));
    const file = join(stills, `${name}.webp`);
    writeFileSync(file, Buffer.from(url.split(",")[1], "base64"));
    uris[name] = url;
    console.log(`${name}.webp ${(statSync(file).size / 1024).toFixed(0)} kB, registration error ${error.toExponential(1)}`);
    failed ||= error > 0.05 || statSync(file).size > 60 * 1024;
  }

  for (const width of [1000, 340]) {
    for (const theme of process.env.SHOTS ? ["light", "dark"] : ["light"]) {
      const view = await browser.newPage({ viewport: { width: width + 32, height: 600 } });
      const problems = [];
      view.on("console", (m) => m.type() === "error" && problems.push(m.text()));
      view.on("pageerror", (e) => problems.push(e.message));
      await view.goto(`${pathToFileURL(preview).href}?theme=${theme}`);
      await view.evaluate(() => document.fonts.ready);
      await view.waitForFunction(() => [...document.images].every((i) => i.complete && i.naturalWidth));
      if (theme === "light") {
        problems.push(...(await view.evaluate(check, uris)));
        console.log(`${width} px: ${problems.length ? "\n  " + problems.join("\n  ") : "no label over a line, a part or another label"}`);
        failed ||= problems.length > 0;
      }
      if (process.env.SHOTS) {
        for (const figure of await view.$$("figure")) {
          const id = await figure.getAttribute("id");
          await figure.screenshot({ path: join(process.env.SHOTS, `${id}-${width}-${theme}.png`) });
        }
      }
      await view.close();
    }
  }
} finally {
  await browser.close();
  rmSync(tmp, { recursive: true, force: true });
}
process.exitCode = failed ? 1 : 0;

// In the page: every label against the lines of its SVG (sampled every unit), the opaque pixels of
// its still, the other labels and the frame of the drawing; every stroke against 1.5 px.
async function check(uris) {
  const found = [];
  for (const box of document.querySelectorAll(".drawingbox")) {
    const figure = box.closest("figure"), svg = box.querySelector("svg");
    const frame = box.getBoundingClientRect(), matrix = svg.getScreenCTM();
    const still = box.querySelector("img"), shown = still.getBoundingClientRect();
    const name = still.getAttribute("src").replace(/.*\/|\.webp$/g, "");
    const image = new Image();
    image.src = uris[name];
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = image.width;
    canvas.height = image.height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0);
    const alpha = ctx.getImageData(0, 0, image.width, image.height).data;
    const opaque = (x, y) => {
      const u = Math.round(((x - shown.left) / shown.width) * image.width), v = Math.round(((y - shown.top) / shown.height) * image.height);
      if (u < 0 || v < 0 || u >= image.width || v >= image.height) return false;
      return alpha[4 * (v * image.width + u) + 3] > 60;
    };
    const points = [];
    for (const e of svg.querySelectorAll("path, line")) {
      if (parseFloat(e.getAttribute("stroke-width")) > 1.5) found.push(`${figure.id}: a line of ${e.getAttribute("stroke-width")} px`);
      const length = e.getTotalLength();
      let out = false;
      for (let s = 0; s <= length; s += 1) {
        const p = e.getPointAtLength(s).matrixTransform(matrix);
        out ||= p.x < frame.left - 1 || p.x > frame.right + 1 || p.y < frame.top - 1 || p.y > frame.bottom + 1;
        points.push(p);
      }
      if (out) found.push(`${figure.id}: a line of ${e.parentNode.getAttribute("data-term")} leaves the drawing`);
    }
    const labels = [...box.querySelectorAll(".mathlabel")].map((l) => ({ l, r: (l.querySelector(".katex-html") || l).getBoundingClientRect() }));
    labels.forEach(({ l, r }, i) => {
      const what = `${figure.id}: ${(l.querySelector("annotation")?.textContent || l.textContent).replace(/\\htmlData\{[^}]*\}/g, "")}`;
      const inside = (p) => p.x > r.left + 1 && p.x < r.right - 1 && p.y > r.top + 1 && p.y < r.bottom - 1;
      if (points.some(inside)) found.push(`${what} over a line`);
      let covered = 0;
      for (let u = 0.1; u < 1; u += 0.2) for (let v = 0.15; v < 1; v += 0.175) covered += opaque(r.left + u * r.width, r.top + v * r.height);
      if (covered > 1) found.push(`${what} over a part`);
      if (r.left < frame.left - 1 || r.right > frame.right + 1 || r.top < frame.top - 1 || r.bottom > frame.bottom + 1) found.push(`${what} outside the drawing`);
      for (const other of labels.slice(i + 1)) {
        const o = other.r;
        if (r.left < o.right && o.left < r.right && r.top < o.bottom && o.top < r.bottom) found.push(`${what} over ${(other.l.querySelector("annotation")?.textContent || "").replace(/\\htmlData\{[^}]*\}/g, "")}`);
      }
      if (parseFloat(getComputedStyle(l).fontSize) < 14) found.push(`${what} smaller than 14 px`);
    });
  }
  return found;
}
