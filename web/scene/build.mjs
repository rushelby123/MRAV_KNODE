// Builds dist/scene.js (classic script) and dist/demo-data.js (the recorded flight, for file://).
import { build } from "esbuild";
import { existsSync, readFileSync, writeFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));

await build({
  entryPoints: [here("src/index.js")],
  bundle: true,
  minify: true,
  format: "iife",
  target: "es2020",
  legalComments: "none",
  banner: { js: `/* LabScene. Includes three.js 0.170.0, under this licence:\n\n${readFileSync(here("THREE-LICENSE.txt"), "utf8").trim()}\n*/` },
  outfile: here("dist/scene.js"),
});

// The run with an external wrench replaces the plain fixture once it exists.
const fixtures = ["../../tests/data/trajectory_wrench.json", "../../tests/data/trajectory.json"].map(here);
const fixture = JSON.parse(readFileSync(fixtures.find(existsSync), "utf8"));
writeFileSync(here("dist/demo-data.js"), `window.LAB_TRAJECTORY=${JSON.stringify(fixture)};\n`);
console.log(`dist/scene.js ${(statSync(here("dist/scene.js")).size / 1024).toFixed(0)} kB`);
