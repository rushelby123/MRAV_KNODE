// Render every equation of the page at build time: content.json, sections.html and diagram.json
// become dist/explainer.html, dist/math.json and dist/katex.css (fonts included).
//
//   npm install && node build.mjs
//
// In LaTeX, @name is a symbol of content.json; @name{...} draws it differently. Both carry
// data-s="name", which the page uses for definitions and colours. In sections.html, $...$ is inline
// math and <eq id="..."></eq> is a numbered equation.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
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

const numbers = new Map();
function equation(id) {
  const e = content.equations[id];
  if (!e) throw new Error(`unknown equation ${id}`);
  if (!numbers.has(id)) numbers.set(id, numbers.size + 1);
  const paper = e.paper?.startsWith("inside") ? `<span class="eqpaper">paper, ${e.paper}</span>` : e.paper ? `<span class="eqpaper">paper ${/,/.test(e.paper) ? "eqs." : "eq."} ${e.paper}</span>` : '<span class="eqpaper">not in the paper</span>';
  return `<div class="eq" id="eq-${id}"><div class="eqbox" tabindex="0" role="group" aria-label="Equation ${numbers.get(id)}">${render(e.tex, true)}</div>`
    + `<div class="eqside"><span class="eqno">(${numbers.get(id)})</span>${paper}</div></div>`;
}
// <assumptions of="a b"> collects what the equations of a step take for granted.
function assumptions(ids) {
  const items = ids.trim().split(/\s+/).map((id) => {
    const e = content.equations[id];
    if (!numbers.has(id)) throw new Error(`assumptions of ${id} before the equation`);
    return `<li><b>(${numbers.get(id)})</b> ${escape([e.assume, e.note].filter(Boolean).join(" "))}</li>`;
  });
  return `<details class="assumptions"><summary>Assumptions</summary><ul>${items.join("")}</ul></details>`;
}

function symbolTable() {
  const cell = (v) => `<td>${v ?? ""}</td>`;
  const rows = Object.entries(content.symbols).map(([id, s]) =>
    `<tr id="sym-${id}"><th scope="row">${render("@" + id)}</th><td><b>${escape(s.name)}.</b> ${escape(s.text)}</td>`
    + cell(s.space && render(s.space)) + cell(s.frame && escape(s.frame)) + cell(s.unit && escape(s.unit)) + "</tr>");
  return `<table class="symbols"><thead><tr><th>Symbol</th><th>Meaning</th><th>Space</th><th>Frame</th><th>Unit</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
}

// Numbers come from results/observer.json, never typed in the text.
const observer = JSON.parse(read("../../results/observer.json")).rk4;
const values = {
  mo_free: observer.mo["tests 1-3"][0].toFixed(2),
  nemo_free: observer.thesis["tests 1-3"][0].toFixed(3),
  removed: Math.floor(100 * (1 - observer.thesis["tests 1-3"][0] / observer.mo["tests 1-3"][0])).toString(),
};

const html = read("sections.html")
  .replace(/\{\{(\w+)\}\}/g, (_, k) => { if (!(k in values)) throw new Error("unknown value " + k); return values[k]; })
  .replace("<symbols></symbols>", symbolTable)
  .replace(/<eq id="(\w+)"><\/eq>/g, (_, id) => equation(id))
  .replace(/<assumptions of="([^"]+)"><\/assumptions>/g, (_, ids) => assumptions(ids))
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
const sources = ["content.json", "sections.html", "diagram.json", "../../results/observer.json"].filter((f) => existsSync(join(here, f)));
const stamp = createHash("sha256").update(sources.map(read).join("\0")).digest("hex").slice(0, 16);
writeFileSync(join(here, "dist/explainer.html"), html);
writeFileSync(join(here, "dist/math.json"), JSON.stringify({ stamp, ...math }));
writeFileSync(join(here, "dist/katex.css"), css);
console.log(`dist: ${[html, JSON.stringify(math), css].map((s) => (s.length / 1024).toFixed(0) + " kB").join(", ")}, ${numbers.size} equations`);
