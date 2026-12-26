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
  function svgIn(box, label) {
    let svg = box.querySelector("svg");
    if (!svg) svg = box.appendChild(document.createElementNS(NS, "svg"));
    const w = Math.max(280, box.clientWidth), h = box.clientHeight || 260;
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
  function onHover(box, handler) {
    box.hoverHandler = handler;
    if (box.listening) return;
    box.listening = true;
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

  // Direct labels at the right end, pushed apart so that they never overlap.
  function endLabels(svg, items, x, top, bottom) {
    items.sort((a, b) => a.y - b.y);
    let floor = top;
    for (const item of items) {
      item.at = Math.max(item.y, floor);
      floor = item.at + 15;
    }
    let ceiling = bottom;
    for (const item of [...items].reverse()) {
      item.at = Math.min(item.at, ceiling);
      ceiling = item.at - 15;
      el(svg, "line", { x1: x, x2: x + 10, y1: item.at, y2: item.at, style: `stroke:var(${item.color});stroke-width:3` });
      el(svg, "text", { x: x + 14, y: item.at + 4, class: "ink" }, item.name);
    }
  }

  // Error against prediction horizon, logarithmic scale.
  function errorChart(box, { horizons, series, unit }) {
    const [svg, w, h] = svgIn(box, `Error against prediction horizon, ${unit}`);
    const tip = tooltip(box);
    const L = 56, R = w < 460 ? 96 : 150, T = 24, B = 36;
    const values = series.flatMap((s) => s.values).filter((v) => v > 0);
    if (!values.length) return;
    const lo = Math.floor(Math.log10(Math.min(...values))), hi = Math.ceil(Math.log10(Math.max(...values)) + 1e-9);
    const top = Math.max(hi, lo + 1);
    const sx = (i) => L + ((i + 0.15) / (horizons.length - 0.7)) * (w - L - R);
    const sy = (v) => h - B - ((Math.log10(Math.max(v, 10 ** lo)) - lo) / (top - lo)) * (h - T - B);
    const skip = Math.ceil((top - lo) / 6);
    for (let d = lo; d <= top; d += skip) {
      el(svg, "line", { x1: L, x2: w - R, y1: sy(10 ** d), y2: sy(10 ** d), class: "grid" });
      el(svg, "text", { x: L - 7, y: sy(10 ** d) + 4, "text-anchor": "end" }, d >= -3 ? String(Number((10 ** d).toPrecision(1))) : `1e${d}`);
    }
    el(svg, "text", { x: 0, y: 11 }, `${unit} (log scale)`);
    horizons.forEach((hz, i) => el(svg, "text", { x: sx(i), y: h - B + 16, "text-anchor": "middle" }, `${hz} s`));
    el(svg, "text", { x: (L + w - R) / 2, y: h - 4, "text-anchor": "middle" }, "Prediction horizon");
    const cursor = el(svg, "line", { y1: T, y2: h - B, class: "cursor", visibility: "hidden", x1: 0, x2: 0 });
    for (const s of series) {
      el(svg, "polyline", {
        points: s.values.map((v, i) => `${sx(i)},${sy(v)}`).join(" "),
        fill: "none", style: `stroke:var(${s.color});stroke-width:2;stroke-dasharray:${s.dash ? "6 4" : "none"}`,
      });
      s.values.forEach((v, i) => el(svg, "circle", { cx: sx(i), cy: sy(v), r: 4, style: `fill:var(${s.color});stroke:var(--surface);stroke-width:2` }));
    }
    endLabels(svg, series.map((s) => ({ y: sy(s.values[s.values.length - 1]), color: s.color, name: s.name })), w - R + 6, T, h - B);
    onHover(box, (at) => {
      tip.hidden = at === null;
      cursor.setAttribute("visibility", at === null ? "hidden" : "visible");
      if (at === null) return;
      const px = at * w;
      let i = 0;
      horizons.forEach((_, k) => { if (Math.abs(sx(k) - px) < Math.abs(sx(i) - px)) i = k; });
      cursor.setAttribute("x1", sx(i));
      cursor.setAttribute("x2", sx(i));
      fillTip(tip, `Horizon ${horizons[i]} s`, series.map((s) => [s.color, `${sig(s.values[i])} ${unit}`, s.name]));
      tip.style.left = at > 0.5 ? "auto" : `${at * 100}%`;
      tip.style.right = at > 0.5 ? `${(1 - at) * 100}%` : "auto";
    });
    if (box.hover !== undefined && box.hover !== null) box.hoverHandler(box.hover);
  }

  // True and learned residual over the last `window` seconds; the right edge is the current instant.
  function timeChart(box, { points, series, unit, window: span, now }) {
    const [svg, w, h] = svgIn(box, `Missing wrench over time, ${unit}`);
    const tip = tooltip(box);
    const L = 46, R = w < 460 ? 72 : 118, T = 24, B = 36;
    const x0 = Math.max(0, now - span);
    const all = points.flatMap((p) => series.map((s) => p[s.field])).filter(Number.isFinite);
    const peak = Math.max(...all.map(Math.abs), unit === "N" ? 0.5 : 0.1);
    const step = 10 ** Math.floor(Math.log10(peak));
    const limit = Math.ceil((peak * 1.1) / step) * step;
    const sx = (t) => L + ((t - x0) / span) * (w - L - R);
    const sy = (v) => T + ((limit - v) / (2 * limit)) * (h - T - B);
    for (const v of [-limit, -limit / 2, 0, limit / 2, limit]) {
      el(svg, "line", { x1: L, x2: w - R, y1: sy(v), y2: sy(v), class: v === 0 ? "zero" : "grid" });
      el(svg, "text", { x: L - 7, y: sy(v) + 4, "text-anchor": "end" }, sig(v));
    }
    el(svg, "text", { x: 0, y: 11 }, unit);
    for (let t = Math.ceil(x0 / 2) * 2; t <= x0 + span; t += 2) el(svg, "text", { x: sx(t), y: h - B + 16, "text-anchor": "middle" }, String(t));
    el(svg, "text", { x: (L + w - R) / 2, y: h - 4, "text-anchor": "middle" }, "Time (s)");
    if (!points.length) return;
    const ends = [];
    for (const s of series) {
      const line = points.filter((p) => Number.isFinite(p[s.field]));
      if (!line.length) continue;
      el(svg, "polyline", {
        points: line.map((p) => `${sx(p.t).toFixed(1)},${sy(p[s.field]).toFixed(1)}`).join(" "),
        fill: "none", style: `stroke:var(${s.color});stroke-width:${s.width || 2};stroke-linejoin:round`,
      });
      const last = line[line.length - 1];
      el(svg, "circle", { cx: sx(last.t), cy: sy(last[s.field]), r: 4, style: `fill:var(${s.color});stroke:var(--surface);stroke-width:2` });
      ends.push({ y: sy(last[s.field]), color: s.color, name: s.name });
    }
    endLabels(svg, ends, sx(points[points.length - 1].t) + 6, T, h - B);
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
      fillTip(tip, `t = ${best.t.toFixed(2)} s`, series.filter((s) => Number.isFinite(best[s.field])).map((s) => [s.color, `${best[s.field].toFixed(3)} ${unit}`, s.name]));
      tip.style.left = at > 0.5 ? "auto" : `${at * 100}%`;
      tip.style.right = at > 0.5 ? `${(1 - at) * 100}%` : "auto";
    });
    if (box.hover !== undefined && box.hover !== null) box.hoverHandler(box.hover);
  }

  return { errorChart, timeChart, sig };
})();
