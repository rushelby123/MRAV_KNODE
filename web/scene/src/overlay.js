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
  if (cm >= 1000) return `${Math.round(metres)} m`;
  if (cm >= 100) return `${metres.toFixed(2)} m`;
  if (cm < 0.1) return "under 1 mm";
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

// Drones close together on screen share a group; each group gets its own tags.
function groups(entries) {
  const found = [];
  for (const entry of entries) {
    const near = found.filter((g) => g.some(({ at }) => Math.hypot(at.x - entry.at.x, at.y - entry.at.y) < Math.max(56, 0.7 * at.scale)));
    const joined = [entry, ...near.flat()];
    for (const g of near) found.splice(found.indexOf(g), 1);
    found.push(entries.filter((e) => joined.includes(e)));
  }
  return found.sort((a, b) => a[0].at.y - b[0].at.y);
}

// Name tags in rows above a group of drones, or below it, pushed apart, each tied to its drone by a
// leader line. The rows never overlap themselves, even when the drones coincide. Returns where the
// rows below a group end.
function nameTags(ctx, panel, entries, fontSize, minY, below = false) {
  entries = entries.filter((e) => e.words); // a drone without a name gets no tag
  if (!entries.length) return 0;
  ctx.font = `600 ${fontSize}px ${FONT}`;
  const h = fontSize + 10;
  const tags = entries
    .map(({ drone, at, words }) => ({ drone, at, words, w: ctx.measureText(words).width + 26 }))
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
  const reach = (t) => (panel.tagHeight || 0.34) * t.at.scale;
  const y0 = below
    ? Math.min(Math.max(...tags.map((t) => t.at.y + 0.8 * reach(t))) + 6, panel.y + panel.h - rows.length * (h + 6) - 4)
    : Math.max(panel.y + minY, Math.min(...tags.map((t) => t.at.y - reach(t))) - rows.length * (h + 6));
  rows.forEach((row, r) => {
    const total = row.reduce((s, t) => s + t.w + gap, -gap);
    const centre = row.reduce((s, t) => s + t.at.x, 0) / row.length;
    let x = Math.min(Math.max(centre - total / 2, panel.x + 8), panel.x + panel.w - 8 - total);
    const y = y0 + r * (h + 6);
    for (const t of row) {
      line(ctx, { x: x + t.w / 2, y: below ? y : y + h }, t.at, t.drone.color, 1.5, t.drone.ghost ? [4, 3] : []);
      tag(ctx, x, y, h, t, fontSize);
      x += t.w + gap;
    }
  });
  return below ? y0 + rows.length * (h + 6) : 0;
}

function tag(ctx, x, y, h, { drone, words, w }, fontSize) {
  pill(ctx, x, y, w, h, drone.ghost ? "rgba(255,255,255,0.93)" : drone.color, drone.color);
  if (drone.ghost) {
    ctx.beginPath();
    ctx.arc(x + 11, y + h / 2, 4, 0, 2 * Math.PI);
    ctx.fillStyle = drone.color;
    ctx.fill();
  }
  text(ctx, words, x + (drone.ghost ? 19 : 13), y + h / 2 + 0.5, { size: fontSize, weight: 600, color: drone.ghost ? "#14181d" : "#fff" });
}

// A drone that left the picture: its tag stays at the edge where it went, with an arrow.
function awayTag(ctx, panel, from, { drone, at, gap }, fontSize, minY) {
  const h = fontSize + 10;
  const words = `${drone.label}: ${formatGap(gap)} away`;
  ctx.font = `600 ${fontSize}px ${FONT}`;
  const w = ctx.measureText(words).width + 26;
  const dx = at.x - from.x, dy = at.y - from.y;
  // Where the line from the real drone meets the edge, a little inside.
  const box = { left: panel.x + 14, right: panel.x + panel.w - 14, top: panel.y + minY + 4, bottom: panel.y + panel.h - 14 };
  const t = Math.min(dx > 0 ? (box.right - from.x) / dx : dx < 0 ? (box.left - from.x) / dx : Infinity,
    dy > 0 ? (box.bottom - from.y) / dy : dy < 0 ? (box.top - from.y) / dy : Infinity);
  const tip = { x: from.x + t * dx, y: from.y + t * dy };
  const a = Math.atan2(dy, dx);
  ctx.beginPath();
  ctx.moveTo(tip.x, tip.y);
  for (const s of [2.65, -2.65]) ctx.lineTo(tip.x + 13 * Math.cos(a + s), tip.y + 13 * Math.sin(a + s));
  ctx.closePath();
  ctx.fillStyle = drone.color;
  ctx.fill();
  const x = Math.min(Math.max(tip.x + 14, panel.x + 8), panel.x + panel.w - 8 - w);
  const y = Math.min(Math.max(tip.y - h / 2 - 12 * Math.sin(a), panel.y + minY), panel.y + panel.h - h - 8);
  tag(ctx, x, y, h, { drone, words, w }, fontSize);
}

// The distance written on the line that joins two drones, when the line is long enough.
function gapLabel(ctx, a, b, drone, gap, fontSize) {
  const label = formatGap(gap);
  ctx.font = `700 ${fontSize + 3}px ${FONT}`;
  const w = ctx.measureText(label).width + 16, h = fontSize + 13;
  const [x, y] = [(a.x + b.x) / 2, (a.y + b.y) / 2];
  pill(ctx, x - w / 2, y - h / 2, w, h, "rgba(255,255,255,0.95)", drone.color);
  text(ctx, label, x, y + 0.5, { size: fontSize + 3, weight: 700, align: "center" });
}

// Height of the real drone, beside the plumb line down to its ground mark, lower than `top`.
function heightTag(ctx, panel, pos, top) {
  if (!(pos[2] > 0.5)) return;
  let z = Math.max(0.3, pos[2] - 0.75), at = panel.project([pos[0], pos[1], z]);
  while (at && at.y - 10 < top && z > 0.1) at = panel.project([pos[0], pos[1], (z -= 0.05)]);
  if (!at || at.y - 10 < top || at.y > panel.y + panel.h - 12) return;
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

export function drawOverlay(ctx, { panels, real, drones, wrenches, meter, size, dt, scale, gapBox, wrenchBox, gapLabels }) {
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
    const entries = [], away = [], labels = [];
    const realAt = panel.project(real.state.pos);
    const minY = panel.y < reserved ? reserved : 10;
    for (const drone of panel.drones) {
      const at = panel.project(drone.state.pos);
      if (!at) continue;
      const gap = distance(drone.state.pos, real.state.pos);
      const inside = at.x > panel.x && at.x < panel.x + panel.w && at.y > panel.y && at.y < panel.y + panel.h;
      const entry = { drone, at, gap, words: drone.label };
      if (drone === real || !realAt) {
        entries.push(entry);
        continue;
      }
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
      if (!inside && !panel.side) away.push(entry);
      else {
        // On the line if there is room for it, otherwise beside the name.
        if (gapLabels && !panel.side) {
          if (Math.hypot(at.x - realAt.x, at.y - realAt.y) > 110) labels.push(entry);
          else entry.words = `${drone.label}: ${formatGap(gap)}`;
        }
        entries.push(entry);
      }
    }
    if (wrenches.size && panel.drones.includes(real)) drawWrench(ctx, panel.project, real, drones, wrenches, scale);
    // Centre of mass of each drone: the two ends of the gap.
    for (const { drone, at } of [...entries].reverse()) dot(ctx, at, drone.color, drone === real ? 5 : 4);
    // The highest group has its names above, the others below: the drones stay visible.
    const ends = groups(entries).map((group, i, all) => nameTags(ctx, panel, group, fontSize, minY, i > 0 && all.length > 1));
    // With arrows, their names need the room of the height.
    if (panel.drones.includes(real) && !wrenches.size) heightTag(ctx, panel, real.state.pos, Math.max(panel.y, ...ends));
    for (const entry of labels) gapLabel(ctx, realAt, entry.at, entry.drone, entry.gap, fontSize);
    for (const entry of away) awayTag(ctx, panel, realAt, entry, fontSize, minY);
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
