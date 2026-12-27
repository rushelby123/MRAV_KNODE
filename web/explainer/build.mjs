// Render every equation of the page at build time: content.json, sections.html and diagram.json
// become dist/explainer.html, dist/math.json and dist/katex.css (fonts included).
//
//   npm install && node build.mjs
//
// In LaTeX, @name is a symbol of content.json; @name{...} draws it differently. Both carry
// data-s="name", which the page uses for definitions and colours. In sections.html, $...$ is inline
// math <eq id="..."></eq> an equation and <sources of="...">
// the origin and the assumptions of some equations.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import katex from "katex";

const here = dirname(fileURLToPath(import.meta.url));
const read = (name) => readFileSync(join(here, name), "utf8");
const content = JSON.parse(read("content.json"));
const escape = (text) => text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

export function expand(tex) {
  let out = "", i = 0;
  while (i < tex.length) {
    const found = tex[i] === "@" && /^@([a-zA-Z]+\d?)/.exec(tex.slice(i));
    if (!found) { out += tex[i++]; continue; }
    const name = found[1], symbol = content.symbols[name];
    if (!symbol) throw new Error(`unknown symbol @${name} in ${tex}`);
    i += found[0].length;
    let body = symbol.tex;
    if (tex[i] === "{") {
      let depth = 0, end = i;
      do { if (tex[end] === "{") depth++; if (tex[end] === "}") depth--; end++; } while (depth);
      body = tex.slice(i + 1, end - 1);
      i = end;
    }
    // The bracket halves of the skew operator must keep their spacing.
    if (name === "skew" && body !== symbol.tex) out += body;
    else out += `\\htmlData{s=${name}${symbol.role ? `, role=${symbol.role}` : ""}}{${body}}`;
  }
  return out;
}
export const render = (tex, displayMode = false) =>
  katex.renderToString(expand(tex), { displayMode, throwOnError: true, strict: (code) => (code === "htmlExtension" ? "ignore" : "error"), trust: true, output: "htmlAndMathml" });

const shown = new Set();
function lookup(id) {
  const e = content.equations[id];
  if (!e) throw new Error(`unknown equation ${id}`);
  return e;
}
function equation(id, className = "") {
  const e = lookup(id);
  shown.add(id);
  return `<div class="eq ${className}" id="eq-${id}"><div class="eqbox" tabindex="0" role="group" aria-label="${escape(e.name)}">${render(e.tex, true)}</div></div>`;
}
// What the equations of a screen come from and take for granted: read only when it is opened.
function sources(ids) {
  const items = ids.trim().split(/\s+/).map((id) => {
    const e = lookup(id);
    const paper = !e.paper ? "not in the paper" : e.paper.startsWith("inside") ? `paper, ${e.paper}` : `paper ${/,/.test(e.paper) ? "eqs." : "eq."} ${e.paper}`;
    const math = shown.has(id) ? "" : `<div class="eqbox" tabindex="0" role="group" aria-label="${escape(e.name)}">${render(e.tex, true)}</div>`;
    return `<li><b>${escape(e.name)}</b> (${paper}). ${escape([e.assume, e.note].filter(Boolean).join(" "))}${math}</li>`;
  });
  return `<ul>${items.join("")}</ul>`;
}

// Numbers come from the results, never typed in the text. Lengths are written like the simulator does.
const { length } = createRequire(import.meta.url)("../lab.js");
const talk = JSON.parse(read("../../results/talk.json"));
const two = (v) => (v < 0.001 ? "less than 0.001" : Number(v.toPrecision(2)).toString());
const rms = (parts) => (Math.hypot(...parts) < 0.001 ? "less than 0.001" : two(Math.hypot(...parts)));
const observer = JSON.parse(read("../../results/observer.json")).rk4;
// The experiment of the page, without noise. The page shows the first seed.
const lab = JSON.parse(read("../../results/lab.json"));
const trained = (model, noise = 0) => lab.runs.filter((r) => r.preset === talk.setup && r.model === model && r.noise === noise).sort((a, b) => a.seed - b.seed).map((r) => r.metrics);
const [network] = trained("paper"), [linear] = trained("linear");
// The gains with sensor noise and their test flights, which are not those of the lab.
const study = JSON.parse(read("../../results/noise_gain.json"));
const noisy = (observer) => study.test[talk.setup].find((r) => r.observer === observer && !r.before).force;
const [reference] = lab.references[talk.setup], each = lab.each_flight[talk.setup].position.paper;
const ahead = network.horizons.indexOf(2), after = (m) => m.free.model.position[ahead];
const push = (m, split) => two(m.observer[split].model.force);
// Paper (arXiv 2504.08156), Table II, MG-1: RMS errors of MO and of NeMO with alpha = 50 in the four
// scenarios, and column "All", their sum.
const PAPER_MO = [8.5706, 26.0997, 96.9379, 303.3894], PAPER_NEMO = [0.4901, 1.4707, 19.3289, 47.8743];
const PAPER_MO_ERROR = 434.9977, PAPER_NEMO_ERROR = 69.1641;
const lower = PAPER_MO.map((mo, i) => 100 * (1 - PAPER_NEMO[i] / mo));
// Screen 8: the axis of the plot ends where Charts.timeChart puts it, the axis of the strip is fixed.
const residualPeak = Math.max(...[...talk.residual.true, ...talk.residual.learned].map(Math.abs), 0.1);
const tenth = 10 ** Math.floor(Math.log10(residualPeak));
const plotLimit = Number((Math.ceil((residualPeak * 1.1) / tenth) * tenth).toPrecision(2)), stripLimit = 0.001;
const values = {
  paper_lower: Math.round(100 * (1 - PAPER_NEMO_ERROR / PAPER_MO_ERROR)).toString(),
  paper_least: Math.round(Math.min(...lower)).toString(),
  paper_most: Math.round(Math.max(...lower)).toString(),
  paper_mo: PAPER_MO_ERROR.toFixed(1),
  paper_nemo: PAPER_NEMO_ERROR.toFixed(1),
  plot_limit: String(plotLimit),
  strip_limit: String(stripLimit),
  scale_ratio: String(Math.round(plotLimit / stripLimit)),
  residual_factor: two(talk.residual.missing[0] / talk.residual.left[0]),
  mo_free: observer.mo["tests 1-3"][0].toFixed(2),
  nemo_free: observer.thesis["tests 1-3"][0].toFixed(3),
  removed: Math.floor(100 * (1 - observer.thesis["tests 1-3"][0] / observer.mo["tests 1-3"][0])).toString(),
  horizon: String(talk.paths.horizon),
  path_flight: String(talk.paths.flight),
  path_start: String(talk.paths.start),
  windows: String(talk.paths.windows),
  gap_physics: length(talk.paths.gap.physics),
  gap_knode: length(talk.paths.gap.knode),
  median_physics: length(talk.paths.median_gap.physics),
  median_knode: length(talk.paths.median_gap.knode),
  largest_knode: length(talk.paths.largest_gap.knode),
  windows_inside: String(talk.paths.inside.windows),
  largest_inside: length(talk.paths.inside.largest_gap),
  residual_flight: String(talk.residual.flight),
  missing_linear: rms(talk.residual.missing.slice(0, 3)),
  left_linear: rms(talk.residual.left.slice(0, 3)),
  missing_angular: rms(talk.residual.missing.slice(3)),
  left_angular: rms(talk.residual.left.slice(3)),
  flights: "eight",
  run: String(network.horizons[ahead]),
  run_physics: length(network.free.physics.position[ahead]),
  run_network: length(after(network)),
  run_linear: length(after(linear)),
  run_best: length(Math.min(...trained("paper").map(after))),
  run_worst: length(Math.max(...trained("paper").map(after))),
  mo_push: two(network.observer.wrench.physics.force),
  nemo_push: push(network, "wrench"),
  linear_push: push(linear, "wrench"),
  mo_quiet: two(network.observer.free.physics.force),
  nemo_quiet: push(network, "free"),
  linear_quiet: push(linear, "free"),
  strongest: two(lab.strongest_push[talk.setup]),
  run_others: length([...each].sort((a, b) => a - b).at(-2)),
  mo_zeroed: two(reference.wrench.zeroed.force),
  zeroed_ratio: Math.round(reference.wrench.zeroed.force / network.observer.wrench.model.force).toString(),
  gain_mo: String(study.gains.MO),
  gain_nemo: String(study.gains.NeMO),
  mo_noisy: two(noisy("MO")),
  nemo_noisy: two(noisy("NeMO, paper network")),
  zero_noisy: two(noisy("Always zero")),
  tie_nemo: two(Math.min(...study.validation["MG-1"].NeMO)),
  tie_zeroed: two(Math.min(...study.validation["MG-1"]["MO, minus its mean before the push"])),
  time_constant: two(1 / study.gains.NeMO),
  settling: two(3 / study.gains.NeMO),
};

const html = read("sections.html")
  .replace(/\{\{(\w+)\}\}/g, (_, k) => { if (!(k in values)) throw new Error("unknown value " + k); return values[k]; })
  .replace(/<eq id="(\w+)"(?: class="([\w ]+)")?><\/eq>/g, (_, id, name) => equation(id, name))
  .replace(/<sources of="([^"]+)"><\/sources>/g, (_, ids) => sources(ids))
  .replace(/\\?\$([^$\n]+)\$/g, (_, tex) => render(tex));
const math = { symbols: {}, labels: {} };
for (const tex of content.labels) math.labels[tex] = render(tex);
for (const [id, { tex, name, text, space, frame, unit, role }] of Object.entries(content.symbols)) {
  math.symbols[id] = { html: render(tex), name, text, space: space && render(space), frame, unit, role };
}
if (existsSync(join(here, "diagram.json"))) {
  const collect = (value, key) => {
    if (typeof value === "string" && key === "tex") math.labels[value] = render(value);
    else if (value && typeof value === "object") for (const [k, v] of Object.entries(value)) collect(v, k);
  };
  collect(JSON.parse(read("diagram.json")));
}

// Only the fonts the page uses, woff2, inside the style sheet.
const used = new Set(["Main-Regular", "Main-Bold", "Math-Italic", "Math-BoldItalic", "AMS-Regular", "Caligraphic-Regular",
  "Size1-Regular", "Size2-Regular", "Size3-Regular", "Size4-Regular"]);
const css = read("node_modules/katex/dist/katex.min.css").replace(/@font-face\{[^}]*\}/g, (rule) => {
  const name = /fonts\/KaTeX_([\w-]+)\.woff2/.exec(rule)[1];
  if (!used.has(name)) return "";
  const font = readFileSync(join(here, "node_modules/katex/dist/fonts", `KaTeX_${name}.woff2`)).toString("base64");
  return rule.replace(/src:[^;}]*/, `src:url(data:font/woff2;base64,${font}) format("woff2")`).replace(/font-display:\w+/, "font-display:block");
});

mkdirSync(join(here, "dist"), { recursive: true });
const inputs = ["content.json", "sections.html", "diagram.json", "../../results/observer.json", "../../results/talk.json", "../../results/lab.json", "../../results/noise_gain.json"].filter((f) => existsSync(join(here, f)));
const stamp = createHash("sha256").update(inputs.map(read).join("\0")).digest("hex").slice(0, 16);
writeFileSync(join(here, "dist/explainer.html"), html);
writeFileSync(join(here, "dist/math.json"), JSON.stringify({ stamp, ...math }));
writeFileSync(join(here, "dist/katex.css"), css);
console.log(`dist: ${[html, JSON.stringify(math), css].map((s) => (s.length / 1024).toFixed(0) + " kB").join(", ")}, ${shown.size} equations`);
