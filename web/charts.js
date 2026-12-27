// Two SVG charts with direct labels, units, a hover read-out. Colours are CSS variables, so the
// theme switches without redrawing. Text is always set with textContent.
const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  function el(parent, tag, attrs = {}, text) {
    const node = parent.appendChild(document.createElementNS(NS, tag));
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    return node;
  }
  // A chart is laid out for text of 14 px. With a larger font, as in a talk, all of it grows but the
  // lines, which keep their thickness.
  function svgIn(box, label) {
    let svg = box.querySelector("svg");
    if (!svg) svg = box.appendChild(document.createElementNS(NS, "svg"));
    const scale = parseFloat(getComputedStyle(box).fontSize) / 14;
    const w = Math.max(280, box.clientWidth / scale), h = (box.clientHeight || 260) / scale;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", label);
    svg.replaceChildren();
    return [svg, w, h];
  }
  function tooltip(box) {
    let tip = box.querySelector(".tip");
    if (!tip) {
      tip = box.appendChild(document.createElement("div"));
      tip.className = "tip";
      tip.hidden = true;
    }
    return tip;
  }
  function fillTip(tip, title, rows) {
    tip.replaceChildren(document.createTextNode(title));
    for (const [color, value, name] of rows) {
      const row = document.createElement("div"), key = document.createElement("i"), strong = document.createElement("b");
      key.style.borderColor = `var(${color})`;
      strong.textContent = value + " ";
      row.append(key, strong, name);
      tip.append(row);
    }
  }
  // Pointer and keyboard: with the chart focused, the arrow keys move the read-out, Escape hides it.
  function onHover(box, handler) {
    box.hoverHandler = handler;
    if (box.listening) return;
    box.listening = true;
    box.tabIndex = 0;
    const show = (at) => {
      box.hover = at;
      box.hoverHandler(at);
    };
    box.addEventListener("focus", () => { if (box.matches(":focus-visible")) show(box.hover ?? 0.6); });
    box.addEventListener("blur", () => show(null));
    box.addEventListener("keydown", (e) => {
      if (e.key === "Escape") return show(null);
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      show(Math.min(Math.max((box.hover ?? 0.6) + (e.key === "ArrowLeft" ? -0.04 : 0.04), 0), 1));
    });
    box.addEventListener("pointermove", (e) => {
      const r = box.getBoundingClientRect();
      box.hover = (e.clientX - r.left) / r.width;
      box.hoverHandler(box.hover);
    });
    box.addEventListener("pointerleave", () => {
      box.hover = null;
      box.hoverHandler(null);
    });
  }

  const sig = (v) => (v === 0 ? "0" : Math.abs(v) >= 100 ? v.toFixed(0) : Number(v.toPrecision(2)).toString());

  // In tables: nobody needs the digits of an error that is practically zero. Exports keep them.
  const short = (v) => (v > 0 && v < 0.001 ? "< 0.001" : sig(v));

  // Direct labels at the right end, pushed apart so that they never overlap.
  function endLabels(svg, items, x, top, bottom) {
    items.sort((a, b) => a.y - b.y);
    let floor = top;
    for (const item of items) {
      item.at = Math.max(item.y, floor);
      floor = item.at + 18;
    }
    let ceiling = bottom;
    for (const item of [...items].reverse()) {
      item.at = Math.min(item.at, ceiling);
      ceiling = item.at - 18;
      el(svg, "line", { x1: x, x2: x + 10, y1: item.at, y2: item.at, style: `stroke:var(${item.color});stroke-width:1.5;stroke-dasharray:${item.dash ? "4 2" : "none"}` });
      el(svg, "text", { x: x + 14, y: item.at + 5, class: "ink" }, item.name);
    }
  }

  // Error against prediction horizon, logarithmic scale. What is below `least` is drawn there: the
  // reader is told that it is smaller, not how much.
  function errorChart(box, { horizons, series, unit, least = 0 }) {
    const [svg, w, h] = svgIn(box, `Error against prediction horizon, ${unit}`);
    const tip = tooltip(box);
    const L = 60, R = w < 460 ? 132 : 158, T = 28, B = 42;
    const values = series.flatMap((s) => s.values).filter((v) => v > 0).map((v) => Math.max(v, least));
    if (!values.length) return;
    const lo = Math.floor(Math.log10(Math.min(...values))), hi = Math.ceil(Math.log10(Math.max(...values)) + 1e-9);
    const top = Math.max(hi, lo + 1);
    const sx = (i) => L + ((i + 0.15) / (horizons.length - 0.7)) * (w - L - R);
    const sy = (v) => h - B - ((Math.log10(Math.max(v, 10 ** lo)) - lo) / (top - lo)) * (h - T - B);
    const skip = Math.ceil((top - lo) / 6);
    for (let d = lo; d <= top; d += skip) {
      el(svg, "line", { x1: L, x2: w - R, y1: sy(10 ** d), y2: sy(10 ** d), class: "grid" });
      el(svg, "text", { x: L - 7, y: sy(10 ** d) + 4, "text-anchor": "end" }, (10 ** d <= least * 1.001 ? "≤ " : "") + (d >= -3 ? String(Number((10 ** d).toPrecision(1))) : `1e${d}`));
    }
    el(svg, "text", { x: 0, y: 13 }, `${unit} (log scale)`);
    horizons.forEach((hz, i) => el(svg, "text", { x: sx(i), y: h - B + 18, "text-anchor": "middle" }, `${hz} s`));
    el(svg, "text", { x: (L + w - R) / 2, y: h - 4, "text-anchor": "middle" }, "Prediction horizon");
    const cursor = el(svg, "line", { y1: T, y2: h - B, class: "cursor", visibility: "hidden", x1: 0, x2: 0 });
    for (const s of series) {
      el(svg, "polyline", {
        points: s.values.map((v, i) => `${sx(i)},${sy(v)}`).join(" "),
        fill: "none", style: `stroke:var(${s.color});stroke-width:1.5;stroke-dasharray:${s.dash ? "6 4" : "none"}`,
      });
      s.values.forEach((v, i) => el(svg, "circle", { cx: sx(i), cy: sy(v), r: 3.5, style: `fill:var(${s.color});stroke:var(--surface);stroke-width:1.5` }));
    }
    endLabels(svg, series.map((s) => ({ y: sy(s.values[s.values.length - 1]), color: s.color, name: s.name, dash: s.dash })), w - R + 6, T, h - B);
    onHover(box, (at) => {
      tip.hidden = at === null;
      cursor.setAttribute("visibility", at === null ? "hidden" : "visible");
      if (at === null) return;
      const px = at * w;
      let i = 0;
      horizons.forEach((_, k) => { if (Math.abs(sx(k) - px) < Math.abs(sx(i) - px)) i = k; });
      cursor.setAttribute("x1", sx(i));
      cursor.setAttribute("x2", sx(i));
      fillTip(tip, `Horizon ${horizons[i]} s`, series.map((s) => [s.color, `${s.values[i] < least ? `< ${sig(least)}` : sig(s.values[i])} ${unit}`, s.name]));
      tip.style.left = at > 0.5 ? "auto" : `${at * 100}%`;
      tip.style.right = at > 0.5 ? `${(1 - at) * 100}%` : "auto";
    });
    if (box.hover !== undefined && box.hover !== null) box.hoverHandler(box.hover);
  }

  // Words that end at `right`, on as many lines as the width asks for.
  function underCurve(svg, { text, color }, right, y, width) {
    const node = el(svg, "text", { x: right, "text-anchor": "end", class: "note", style: `fill:var(${color})` });
    if (width < 150) node.style.fontSize = "13px";
    const line = () => el(node, "tspan", { x: right, y: y + 16 * node.childElementCount });
    let span = line();
    for (const word of text.split(" ")) {
      const before = span.textContent;
      span.textContent = before ? `${before} ${word}` : word;
      if (before && span.getComputedTextLength() > width) {
        span.textContent = before;
        span = line();
        span.textContent = word;
      }
    }
  }

  // Curves over the last `window` seconds; the right edge is the current instant. `positive`: the
  // axis starts from zero, for quantities without a sign. `title` stands over the axis, before the unit,
  // `heading` in place of both. `limit`: a fixed axis, with lines at its ends and at zero only. `time`
  // and `ends`: without the time axis, without the names at the ends, for plots that share them.
  // `note`: {field, from, color, text}, words under the last value of a curve, right of the time `from`.
  function timeChart(box, { points, series, unit, title, heading, window: span, now, floor = unit === "N" ? 0.5 : 0.1, positive = false, digits = 3, limit: fixed, time = true, ends: named = true, right, note, label = `Missing wrench over time, ${unit}` }) {
    const [svg, w, h] = svgIn(box, label);
    const tip = tooltip(box);
    const L = 50, R = right ?? (w < 460 ? 84 : 118), T = fixed ? 24 : 28, B = !time ? 10 : fixed ? 38 : 42;
    const x0 = Math.max(0, now - span);
    const all = points.flatMap((p) => series.map((s) => p[s.field])).filter(Number.isFinite);
    const peak = Math.max(...all.map(Math.abs), floor);
    const step = 10 ** Math.floor(Math.log10(peak));
    const limit = fixed ?? Math.ceil((peak * 1.1) / step) * step;
    const sx = (t) => L + ((t - x0) / span) * (w - L - R);
    const low = positive ? 0 : -limit;
    const sy = (v) => T + ((limit - v) / (limit - low)) * (h - T - B);
    for (const v of positive ? [0, limit / 2, limit] : fixed ? [-limit, 0, limit] : [-limit, -limit / 2, 0, limit / 2, limit]) {
      el(svg, "line", { x1: L, x2: w - R, y1: sy(v), y2: sy(v), class: v === 0 ? "zero" : "grid" });
      el(svg, "text", { x: L - 7, y: sy(v) + 4, "text-anchor": "end" }, sig(v));
    }
    el(svg, "text", { x: 0, y: 13 }, heading ?? (title ? `${title}, ${unit}` : unit));
    const every = span <= 3 ? 0.5 : 2;
    for (let t = Math.ceil(x0 / every) * every; time && t <= x0 + span + 1e-9; t += every) el(svg, "text", { x: sx(t), y: h - B + 18, "text-anchor": "middle" }, String(t));
    if (time) el(svg, "text", { x: (L + w - R) / 2, y: h - 4, "text-anchor": "middle" }, "Time (s)");
    if (!points.length) return;
    const ends = [];
    for (const s of series) {
      const line = points.filter((p) => Number.isFinite(p[s.field]));
      if (!line.length) continue;
      el(svg, "polyline", {
        points: line.map((p) => `${sx(p.t).toFixed(1)},${sy(p[s.field]).toFixed(1)}`).join(" "),
        fill: "none", style: `stroke:var(${s.color});stroke-width:${s.width || 1.5};stroke-dasharray:${s.dash ? "9 7" : "none"};stroke-linejoin:round`,
      });
      const last = line[line.length - 1];
      el(svg, "circle", { cx: sx(last.t), cy: sy(last[s.field]), r: 3.5, style: `fill:var(${s.color});stroke:var(--surface);stroke-width:1.5` });
      ends.push({ y: sy(last[s.field]), color: s.color, name: s.name, dash: s.dash });
    }
    // The names of curves at zero stand above the axis, not on it.
    if (named) endLabels(svg, ends, sx(points[points.length - 1].t) + 6, T, h - B - (positive ? 10 : 0));
    if (note) underCurve(svg, note, w - R, sy(points[points.length - 1][note.field]) + 18, w - R - sx(note.from));
    const cursor = el(svg, "line", { y1: T, y2: h - B, class: "cursor", visibility: "hidden", x1: 0, x2: 0 });
    onHover(box, (at) => {
      tip.hidden = at === null;
      if (at === null) return cursor.setAttribute("visibility", "hidden");
      const t = x0 + ((at * w - L) / (w - L - R)) * span;
      let best = points[0];
      for (const p of points) if (Math.abs(p.t - t) < Math.abs(best.t - t)) best = p;
      cursor.setAttribute("visibility", "visible");
      cursor.setAttribute("x1", sx(best.t));
      cursor.setAttribute("x2", sx(best.t));
      fillTip(tip, `t = ${best.t.toFixed(2)} s`, series.filter((s) => Number.isFinite(best[s.field])).map((s) => [s.color, `${best[s.field].toFixed(digits)} ${unit}`, s.name]));
      tip.style.left = at > 0.5 ? "auto" : `${at * 100}%`;
      tip.style.right = at > 0.5 ? `${(1 - at) * 100}%` : "auto";
    });
    if (box.hover !== undefined && box.hover !== null) box.hoverHandler(box.hover);
  }

  // Curves over one common axis, linear scales, direct labels.
  function lineChart(box, { xs, series, unit, xLabel }) {
    const [svg, w, h] = svgIn(box, `${xLabel}, error in ${unit}. Arrow keys read the values`);
    const tip = tooltip(box);
    const L = 50, R = w < 460 ? 118 : 158, T = 28, B = 42;
    const peak = Math.max(...series.flatMap((s) => s.values), 0.1);
    const unitStep = 10 ** Math.floor(Math.log10(peak / 4));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * unitStep).find((s) => s * 4 >= peak * 1.05) || 10 * unitStep;
    const top = 4 * step;
    const x0 = xs[0], x1 = xs[xs.length - 1];
    const sx = (x) => L + ((x - x0) / (x1 - x0)) * (w - L - R);
    const sy = (v) => h - B - (v / top) * (h - T - B);
    for (let i = 0; i <= 4; i++) {
      const v = (top * i) / 4;
      el(svg, "line", { x1: L, x2: w - R, y1: sy(v), y2: sy(v), class: i === 0 ? "zero" : "grid" });
      el(svg, "text", { x: L - 7, y: sy(v) + 4, "text-anchor": "end" }, String(Number(v.toPrecision(3))));
    }
    el(svg, "text", { x: 0, y: 13 }, unit);
    for (let x = Math.ceil(x0 / 10) * 10; x <= x1; x += 10) {
      el(svg, "text", { x: sx(x), y: h - B + 18, "text-anchor": "middle" }, `${x > 0 ? "+" : ""}${x}`);
    }
    el(svg, "text", { x: w < 460 ? 0 : (L + w - R) / 2, y: h - 4, "text-anchor": w < 460 ? "start" : "middle" }, xLabel);
    const cursor = el(svg, "line", { y1: T, y2: h - B, class: "cursor", visibility: "hidden", x1: 0, x2: 0 });
    for (const s of series) {
      el(svg, "polyline", {
        points: s.values.map((v, i) => `${sx(xs[i]).toFixed(1)},${sy(v).toFixed(1)}`).join(" "),
        fill: "none", style: `stroke:var(${s.color});stroke-width:1.5;stroke-dasharray:${s.dash ? "6 4" : "none"}`,
      });
    }
    endLabels(svg, series.map((s) => ({ y: sy(s.values[s.values.length - 1]), color: s.color, name: s.name, dash: s.dash })), w - R + 2, T, h - B);
    onHover(box, (at) => {
      tip.hidden = at === null;
      cursor.setAttribute("visibility", at === null ? "hidden" : "visible");
      if (at === null) return;
      const x = x0 + ((at * w - L) / (w - L - R)) * (x1 - x0);
      let i = 0;
      xs.forEach((v, k) => { if (Math.abs(v - x) < Math.abs(xs[i] - x)) i = k; });
      cursor.setAttribute("x1", sx(xs[i]));
      cursor.setAttribute("x2", sx(xs[i]));
      fillTip(tip, `Command ${xs[i] > 0 ? "+" : ""}${xs[i]} points from hover`, series.map((s) => [s.color, `${s.values[i].toFixed(3)} ${unit}`, s.name]));
      tip.style.left = at > 0.5 ? "auto" : `${at * 100}%`;
      tip.style.right = at > 0.5 ? `${(1 - at) * 100}%` : "auto";
    });
    if (box.hover !== undefined && box.hover !== null) box.hoverHandler(box.hover);
  }

  return { errorChart, timeChart, lineChart, sig, short };
})();
