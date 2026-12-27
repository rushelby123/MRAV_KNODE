// External force (straight arrow from the centre of mass) and torque (arc around its axis), body
// frame of the solid drone. Drawn on the 2D overlay, so both renderers show exactly the same.
import { rotate } from "./geometry.js";

export const MIN_FORCE = 0.1; // N
export const MIN_TORQUE = 0.05; // N m
export const TORQUE_TURN = 1; // N m for a full turn of the arc
const COLORS = { real: "#1b1f24", physics: "#b4500f", learned: "#1a5fc4", linear: "#1a5fc4" };
// Order of drawing, offset beside the true arrow (px) and radius of the torque arc (m).
const STYLE = { real: { offset: 0, radius: 0.26 }, physics: { offset: -10, radius: 0.33 }, learned: { offset: 10, radius: 0.19 }, linear: { offset: 19, radius: 0.4 } };

const norm = (v) => Math.hypot(v[0], v[1], v[2]);

export const wrenchColor = (drones, key) => drones.get(key)?.color || COLORS[key] || "#555";
export const wrenchName = (drones, key) =>
  key === "real" ? "True" : `Estimate, ${key === "physics" ? "physics model" : key === "learned" ? "learned model" : drones.get(key)?.label || key}`;

function arrow(ctx, points, color, width) {
  if (points.length < 2) return;
  const tip = points.at(-1);
  // Direction of the head: from a point far enough back along the path.
  let back = points[0];
  for (let i = points.length - 2; i >= 0; i--) {
    back = points[i];
    if (Math.hypot(tip.x - back.x, tip.y - back.y) > 6) break;
  }
  const a = Math.atan2(tip.y - back.y, tip.x - back.x);
  const head = 4 + 2.2 * width;
  const barb = (s) => ({ x: tip.x - head * Math.cos(a + s), y: tip.y - head * Math.sin(a + s) });
  for (const [style, extra] of [["#fff", 3], [color, 0]]) {
    ctx.strokeStyle = ctx.fillStyle = style;
    ctx.lineWidth = width + extra;
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (const p of points.slice(1, -1)) ctx.lineTo(p.x, p.y);
    ctx.lineTo(tip.x - 0.5 * head * Math.cos(a), tip.y - 0.5 * head * Math.sin(a));
    ctx.stroke();
    const [l, r] = [barb(0.45), barb(-0.45)];
    ctx.beginPath();
    ctx.moveTo(tip.x, tip.y);
    ctx.lineTo(l.x, l.y);
    ctx.lineTo(r.x, r.y);
    ctx.closePath();
    if (extra) ctx.stroke();
    ctx.fill();
  }
}

// The name of an arrow, beyond its tip, kept on one side of the others.
function nameTip(ctx, from, tip, words, color) {
  const a = Math.atan2(tip.y - from.y, tip.x - from.x);
  ctx.font = "700 15px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";
  const half = ctx.measureText(words).width / 2;
  const x = tip.x + (12 + half) * Math.cos(a), y = tip.y + 17 * Math.sin(a);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineWidth = 4;
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#fff";
  ctx.strokeText(words, x, y);
  ctx.fillStyle = color;
  ctx.fillText(words, x, y);
  ctx.textAlign = "left";
}

// A wrench may carry a `name`, written beside its force.
export function drawWrench(ctx, project, real, drones, wrenches, scale) {
  const { pos, quat } = real.state;
  const com = project(pos);
  if (!com) return;
  const add = (v) => pos.map((p, i) => p + v[i]);
  // Estimates first, the true wrench last and on top.
  const keys = [...wrenches.keys()].sort((a, b) => (a === "real") - (b === "real"));
  // Direction of the true force on screen, so that the estimates are shifted sideways from it.
  const sideways = (tip) => {
    const n = Math.hypot(tip.x - com.x, tip.y - com.y) || 1;
    return { x: -(tip.y - com.y) / n, y: (tip.x - com.x) / n };
  };
  const truth = wrenches.get("real");
  const truthTip = truth && norm(truth.force) >= MIN_FORCE && project(add(rotate(quat, truth.force.map((f) => f / scale))));
  const side = truthTip && sideways(truthTip);

  const names = [];
  for (const key of keys) {
    const { force, torque } = wrenches.get(key);
    const color = wrenchColor(drones, key);
    const { offset, radius } = STYLE[key] || STYLE.linear;
    const width = key === "real" ? 6 : 3;
    const t = norm(torque);
    if (t >= MIN_TORQUE) {
      const n = rotate(quat, torque.map((x) => x / t));
      // u, v span the plane normal to the torque, u x v = n (right-hand rule).
      let u = [n[1], -n[0], 0];
      if (norm(u) < 0.2) u = [0, n[2], -n[1]];
      u = u.map((x) => x / norm(u));
      const v = [n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]];
      const sweep = Math.min(0.94, t / TORQUE_TURN) * 2 * Math.PI;
      const steps = Math.max(8, Math.ceil(sweep * 10));
      const points = Array.from({ length: steps + 1 }, (_, i) => {
        const a = (sweep * i) / steps;
        return project(add(u.map((x, k) => radius * (Math.cos(a) * x + Math.sin(a) * v[k]))));
      }).filter(Boolean);
      arrow(ctx, points, color, width * 0.75);
    }
    if (norm(force) >= MIN_FORCE) {
      const tip = project(add(rotate(quat, force.map((f) => f / scale))));
      if (!tip) continue;
      const s = side || sideways(tip);
      const shift = (p) => ({ x: p.x + s.x * offset, y: p.y + s.y * offset });
      arrow(ctx, [shift(com), shift(tip)], color, width);
      const { name } = wrenches.get(key);
      if (name) names.push([shift(com), shift(tip), name, color]);
    }
  }
  // Names closer than a line of text are pushed apart, in the order they were drawn.
  const placed = [];
  for (const [from, tip, name, color] of names) {
    const at = { ...tip };
    for (const other of placed) if (Math.abs(other.x - at.x) < 60 && Math.abs(other.y - at.y) < 19) at.y = other.y + (at.y < other.y ? -19 : 19);
    placed.push(at);
    nameTip(ctx, from, at, name, color);
  }
}
