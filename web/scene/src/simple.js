// Simple view: the same field and drones as lines on a 2D canvas. No WebGL needed.
import { PROP_RADIUS, rotate, rotorLayout } from "./geometry.js";
import { CONES, CRATES, PAD_RADIUS, POLE } from "./layout.js";

function path(ctx, project, points, close) {
  let pen = false;
  ctx.beginPath();
  for (const point of points) {
    const p = project(point);
    if (!p) {
      pen = false;
      continue;
    }
    if (pen) ctx.lineTo(p.x, p.y);
    else ctx.moveTo(p.x, p.y);
    pen = true;
  }
  if (close) ctx.closePath();
}

const circle = (centre, u, v, r, n = 24) =>
  Array.from({ length: n }, (_, i) => {
    const a = (2 * Math.PI * i) / n;
    return [0, 1, 2].map((k) => centre[k] + r * (Math.cos(a) * u[k] + Math.sin(a) * v[k]));
  });

function stroke(ctx, color, width, alpha = 1) {
  ctx.globalAlpha = alpha;
  ctx.lineWidth = width;
  ctx.strokeStyle = color;
  ctx.stroke();
  ctx.globalAlpha = 1;
}

function drawField(ctx, project, panel) {
  const sky = ctx.createLinearGradient(0, panel.y, 0, panel.y + panel.h);
  sky.addColorStop(0, "#b9d3ea");
  sky.addColorStop(1, "#d7d9d4");
  ctx.fillStyle = sky;
  ctx.fillRect(panel.x, panel.y, panel.w, panel.h);
  for (let i = -8; i <= 8; i++) {
    for (const line of [[[i, -8, 0], [i, 8, 0]], [[-8, i, 0], [8, i, 0]]]) {
      // Short pieces, so that a line reaching behind the camera is only partly dropped.
      const pieces = Array.from({ length: 17 }, (_, k) => line[0].map((a, j) => a + ((line[1][j] - a) * k) / 16));
      path(ctx, project, pieces);
      stroke(ctx, "#7d858c", 1, 0.55);
    }
  }
  path(ctx, project, circle([0, 0, 0], [1, 0, 0], [0, 1, 0], PAD_RADIUS), true);
  stroke(ctx, "#4a5158", 2);
  for (const [x, y] of CRATES) {
    const corner = (i) => [x + (i & 1 ? 0.5 : -0.5), y + (i & 2 ? 0.5 : -0.5), i & 4 ? 1 : 0];
    for (const [a, b] of [[0, 1], [1, 3], [3, 2], [2, 0], [4, 5], [5, 7], [7, 6], [6, 4], [0, 4], [1, 5], [2, 6], [3, 7]]) {
      path(ctx, project, [corner(a), corner(b)]);
      stroke(ctx, "#8a6436", 1.5);
    }
  }
  for (const [x, y] of CONES) {
    path(ctx, project, [[x - 0.15, y, 0], [x, y, 0.5], [x + 0.15, y, 0]]);
    stroke(ctx, "#d9541e", 2);
  }
  for (let m = 0; m < 3; m++) {
    path(ctx, project, [[POLE[0], POLE[1], m], [POLE[0], POLE[1], m + 1]]);
    stroke(ctx, m % 2 ? "#eee" : "#c0392b", 6);
    const label = project([POLE[0], POLE[1], m + 1]);
    if (label) {
      ctx.fillStyle = "#14181d";
      ctx.font = "600 12px system-ui, sans-serif";
      ctx.fillText(`${m + 1} m`, label.x + 7, label.y + 4);
    }
  }
}

function drawDrone(ctx, project, drone, platform) {
  const { pos, quat } = drone.state;
  const world = (v) => rotate(quat, v).map((a, i) => a + pos[i]);
  const color = drone.ghost ? drone.color : "#20262d";
  const alpha = drone.ghost ? 0.85 : 1;
  rotorLayout(platform).forEach((rotor, i) => {
    path(ctx, project, [world([0, 0, 0]), world(rotor.pos)]);
    stroke(ctx, color, drone.ghost ? 2 : 5, alpha);
    // Disc axes: the arm direction and the perpendicular one, tilted about the arm.
    const u = [Math.cos(rotor.angle), Math.sin(rotor.angle), 0];
    const v = [-u[1] * Math.cos(rotor.tilt), u[0] * Math.cos(rotor.tilt), Math.sin(rotor.tilt)];
    const r = PROP_RADIUS[platform];
    path(ctx, project, circle(rotor.pos, u, v, r).map(world), true);
    ctx.fillStyle = drone.color;
    ctx.globalAlpha = drone.ghost ? 0.12 : 0.3;
    ctx.fill();
    stroke(ctx, drone.color, 1.5, alpha);
    const a = drone.angles[i] || 0;
    const tip = (s) => world(rotor.pos.map((p, k) => p + s * r * (Math.cos(a) * u[k] + Math.sin(a) * v[k])));
    path(ctx, project, [tip(-1), tip(1)]);
    stroke(ctx, color, 1.5, alpha);
  });
}

export function drawSimple(ctx, panels, size, platform, look) {
  const studio = look === "studio"; // no field, no ground
  ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
  if (studio) ctx.clearRect(0, 0, size.width, size.height);
  for (const panel of panels) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(panel.x, panel.y, panel.w, panel.h);
    ctx.clip();
    if (!studio) drawField(ctx, panel.project, panel);
    for (const drone of panel.drones) {
      // Ground mark below the drone, so that its height can be read.
      const [x, y] = drone.state.pos;
      if (!drone.ghost && !studio) {
        path(ctx, panel.project, circle([x, y, 0], [1, 0, 0], [0, 1, 0], 0.4), true);
        ctx.fillStyle = "rgba(0,0,0,0.25)";
        ctx.fill();
        stroke(ctx, drone.color, 2);
        ctx.setLineDash([5, 4]);
        path(ctx, panel.project, [[x, y, 0], drone.state.pos]);
        stroke(ctx, "#4a5158", 1.2);
        ctx.setLineDash([]);
      }
      if (drone.trail.length > 1) {
        path(ctx, panel.project, drone.trail);
        stroke(ctx, drone.color, 2, 0.8);
      }
      drawDrone(ctx, panel.project, drone, platform);
    }
    ctx.restore();
  }
}
