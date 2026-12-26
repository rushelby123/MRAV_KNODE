// Everything that explains the picture, drawn on a 2D canvas above either renderer: name labels,
// the line from each ghost to the real drone, the distance in centimetres and the external wrench.
import { drawWrench, MIN_FORCE, MIN_TORQUE, TORQUE_TURN, wrenchColor, wrenchName } from "./wrench.js";

const FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";

// One panel, or one per drone side by side (stacked on a narrow screen).
export function panelsFor(view, shown, real, { width, height }) {
  if (view !== "side" || shown.length < 2) {
    return [{ x: 0, y: 0, w: width, h: height, drones: shown }];
  }
  const n = shown.length;
  const stacked = width < height * 1.2;
  return shown.map((d, i) => ({
    x: stacked ? 0 : Math.round((i * width) / n),
    y: stacked ? Math.round((i * height) / n) : 0,
    w: stacked ? width : Math.round(width / n),
    h: stacked ? Math.round(height / n) : height,
    drones: [d],
    side: true,
  }));
}

// Full scale of the bars: grows at once, shrinks only after a while, so it does not flicker.
export class GapMeter {
  steps = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10];

  constructor() {
    this.reset();
  }

  reset() {
    this.full = 0.1;
    this.small = 0;
  }

  update(max, dt) {
    const wanted = this.steps.find((s) => s >= max * 1.05) ?? max;
    if (wanted >= this.full) {
      this.full = wanted;
      this.small = 0;
    } else if ((this.small += dt) > 3) {
      this.full = wanted;
      this.small = 0;
    }
    return this.full;
  }
}

const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export function formatGap(metres) {
  const cm = metres * 100;
  if (cm >= 100) return `${metres.toFixed(2)} m`;
  return cm < 10 ? `${cm.toFixed(1)} cm` : `${Math.round(cm)} cm`;
}

function pill(ctx, x, y, w, h, fill, stroke) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 6);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }
}

function text(ctx, value, x, y, { size = 12, weight = 400, color = "#14181d", align = "left" } = {}) {
  ctx.font = `${weight} ${size}px ${FONT}`;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillText(value, x, y);
  ctx.textAlign = "left";
}

function line(ctx, a, b, color, width, dash = []) {
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.lineWidth = width;
  ctx.strokeStyle = color;
  ctx.stroke();
  ctx.setLineDash([]);
}

function dot(ctx, p, color, radius) {
  ctx.beginPath();
  ctx.arc(p.x, p.y, radius, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "#fff";
  ctx.stroke();
}

// Name tags in one row above the drones, pushed apart, each tied to its drone by a leader line.
// The row never overlaps itself, even when the drones coincide.
function nameTags(ctx, panel, entries, fontSize, minY) {
  if (!entries.length) return;
  ctx.font = `600 ${fontSize}px ${FONT}`;
  const h = fontSize + 10;
  const tags = entries
    .map(({ drone, at }) => ({ drone, at, w: ctx.measureText(drone.label).width + 26 }))
    // Drones closer than a few pixels keep the order they were given in, so tags do not swap.
    .sort((a, b) => (Math.abs(a.at.x - b.at.x) < 4 ? 0 : a.at.x - b.at.x));
  const gap = 8;
  const rows = [[]];
  let used = 0;
  for (const t of tags) {
    if (used + t.w > panel.w - 16 && rows.at(-1).length) {
      rows.push([]);
      used = 0;
    }
    rows.at(-1).push(t);
    used += t.w + gap;
  }
  const top = Math.min(...tags.map((t) => t.at.y - (panel.tagHeight || 0.34) * t.at.scale));
  const y0 = Math.max(panel.y + minY, top - rows.length * (h + 6));
  rows.forEach((row, r) => {
    const total = row.reduce((s, t) => s + t.w + gap, -gap);
    const centre = row.reduce((s, t) => s + t.at.x, 0) / row.length;
    let x = Math.min(Math.max(centre - total / 2, panel.x + 8), panel.x + panel.w - 8 - total);
    const y = y0 + r * (h + 6);
    for (const t of row) {
      line(ctx, { x: x + t.w / 2, y: y + h }, t.at, t.drone.color, 1.5, t.drone.ghost ? [4, 3] : []);
      pill(ctx, x, y, t.w, h, t.drone.ghost ? "rgba(255,255,255,0.93)" : t.drone.color, t.drone.color);
      if (t.drone.ghost) {
        ctx.beginPath();
        ctx.arc(x + 11, y + h / 2, 4, 0, 2 * Math.PI);
        ctx.fillStyle = t.drone.color;
        ctx.fill();
      }
      text(ctx, t.drone.label, x + (t.drone.ghost ? 19 : 13), y + h / 2 + 0.5, { size: fontSize, weight: 600, color: t.drone.ghost ? "#14181d" : "#fff" });
      x += t.w + gap;
    }
  });
}

// Height of the real drone, beside the plumb line down to its ground mark.
function heightTag(ctx, panel, pos) {
  if (!(pos[2] > 0.5)) return;
  const at = panel.project([pos[0], pos[1], Math.max(0.3, pos[2] - 0.75)]);
  if (!at || at.y > panel.y + panel.h - 12) return;
  const label = `${pos[2].toFixed(1)} m high`;
  ctx.font = `600 12px ${FONT}`;
  const w = ctx.measureText(label).width + 12;
  pill(ctx, at.x + 6, at.y - 10, w, 20, "rgba(20,24,29,0.72)");
  text(ctx, label, at.x + 12, at.y + 0.5, { size: 12, weight: 600, color: "#fff" });
}

function gapPanel(ctx, size, ghosts, full) {
  const narrow = size.width < 600;
  const w = narrow ? size.width - 16 : 340;
  const row = narrow ? 30 : 34;
  const h = 30 + row * ghosts.length + 4;
  const x = narrow ? 8 : 12;
  const y = size.height - h - (narrow ? 8 : 12);
  pill(ctx, x, y, w, h, "rgba(255,255,255,0.93)");
  text(ctx, "Distance from the real drone", x + 10, y + 15, { size: 13, weight: 700 });
  text(ctx, `full bar ${formatGap(full)}`, x + w - 10, y + 15, { color: "#5b6570", align: "right" });
  ghosts.forEach(({ drone, gap }, i) => {
    const top = y + 30 + i * row;
    text(ctx, drone.label, x + 10, top + 8);
    text(ctx, formatGap(gap), x + w - 10, top + 12, { size: 15, weight: 700, align: "right" });
    const bar = w - 90;
    pill(ctx, x + 10, top + 17, bar, 8, "#dde1e6");
    pill(ctx, x + 10, top + 17, Math.max(3, Math.min(1, gap / full) * bar), 8, drone.color);
  });
}

// Values of the drawn wrenches and the fixed scale. Returns its height.
function wrenchPanel(ctx, size, drones, wrenches, scale) {
  const narrow = size.width < 600;
  const w = narrow ? size.width - 16 : 340;
  const x = narrow ? 8 : 12;
  const y = narrow ? 8 : 12;
  const row = 18;
  const h = 52 + row * wrenches.size;
  pill(ctx, x, y, w, h, "rgba(255,255,255,0.93)");
  text(ctx, "External wrench", x + 10, y + 14, { size: 13, weight: 700 });
  text(ctx, "force", x + w - 82, y + 14, { color: "#5b6570", align: "right" });
  text(ctx, "torque", x + w - 10, y + 14, { color: "#5b6570", align: "right" });
  const norm = (v) => Math.hypot(...v);
  const keys = [...wrenches.keys()].sort((a, b) => (b === "real") - (a === "real"));
  keys.forEach((key, i) => {
    const at = y + 33 + i * row;
    const { force, torque } = wrenches.get(key);
    line(ctx, { x: x + 11, y: at }, { x: x + 29, y: at }, wrenchColor(drones, key), key === "real" ? 6 : 3);
    text(ctx, wrenchName(drones, key), x + 37, at, { weight: key === "real" ? 700 : 400 });
    const f = norm(force);
    const t = norm(torque);
    text(ctx, `${f < MIN_FORCE ? "< 0.1" : f.toFixed(1)} N`, x + w - 82, at, { weight: 600, align: "right" });
    text(ctx, `${t < MIN_TORQUE ? "< 0.05" : t.toFixed(2)} N m`, x + w - 10, at, { weight: 600, align: "right" });
  });
  const foot = y + h - 11;
  text(ctx, `Scale: 1 m of arrow = ${scale} N, full arc = ${TORQUE_TURN} N m`, x + 10, foot, { size: 11, color: "#5b6570" });
  return h + (narrow ? 8 : 12);
}

export function drawOverlay(ctx, { panels, real, drones, wrenches, meter, size, dt, scale, gapBox, wrenchBox }) {
  ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
  ctx.clearRect(0, 0, size.width, size.height);
  if (!real) return;
  ctx.lineCap = "round";

  const ghosts = panels
    .flatMap((p) => p.drones)
    .filter((d) => d !== real)
    .map((drone) => ({ drone, gap: distance(drone.state.pos, real.state.pos) }));
  const full = meter.update(Math.max(0, ...ghosts.map((g) => g.gap)), dt);
  const fontSize = size.width < 600 ? 12 : 14;
  // Drawn after the drones, but its height is needed to keep the name tags below it.
  const reserved = wrenchBox && wrenches.size ? (size.width < 600 ? 66 : 70) + 18 * wrenches.size : 0;

  for (const panel of panels) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(panel.x, panel.y, panel.w, panel.h);
    ctx.clip();
    const entries = [];
    const realAt = panel.project(real.state.pos);
    for (const drone of panel.drones) {
      const at = panel.project(drone.state.pos);
      if (!at) continue;
      entries.push({ drone, at });
      if (drone === real || !realAt) continue;
      if (panel.side) {
        // The real drone is not in this panel: mark where it is.
        ctx.beginPath();
        ctx.arc(realAt.x, realAt.y, 7, 0, 2 * Math.PI);
        ctx.lineWidth = 4;
        ctx.strokeStyle = "#fff";
        ctx.stroke();
        ctx.lineWidth = 2;
        ctx.strokeStyle = real.color;
        ctx.stroke();
      }
      line(ctx, realAt, at, "#fff", 5);
      line(ctx, realAt, at, drone.color, 2.5);
    }
    if (panel.drones.includes(real)) heightTag(ctx, panel, real.state.pos);
    if (wrenches.size && panel.drones.includes(real)) drawWrench(ctx, panel.project, real, drones, wrenches, scale);
    // Centre of mass of each drone: the two ends of the gap.
    for (const { drone, at } of [...entries].reverse()) dot(ctx, at, drone.color, drone === real ? 5 : 4);
    nameTags(ctx, panel, entries, fontSize, panel.y < reserved ? reserved : 10);
    if (panel.side && panel.drones[0] !== real) {
      const label = `${formatGap(distance(panel.drones[0].state.pos, real.state.pos))} from real`;
      ctx.font = `700 ${fontSize + 1}px ${FONT}`;
      const w = ctx.measureText(label).width + 18;
      pill(ctx, panel.x + panel.w - w - 8, panel.y + panel.h - 34, w, 26, "rgba(255,255,255,0.93)", panel.drones[0].color);
      text(ctx, label, panel.x + panel.w - w + 1, panel.y + panel.h - 21, { size: fontSize + 1, weight: 700 });
    }
    ctx.restore();
    if (panel.side) {
      ctx.fillStyle = "#fff";
      if (panel.x > 0) ctx.fillRect(panel.x - 1, panel.y, 3, panel.h);
      if (panel.y > 0) ctx.fillRect(panel.x, panel.y - 1, panel.w, 3);
    }
  }
  if (gapBox && panels.length === 1 && ghosts.length) gapPanel(ctx, size, ghosts, full);
  if (wrenchBox && wrenches.size) wrenchPanel(ctx, size, drones, wrenches, scale);
}
