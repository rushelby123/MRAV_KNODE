// Drawings of the hexarotor from one projection: technical line drawing, vectors and labels.
// Plain script (const Drawing) that also works as a CommonJS module. World axes: x forward,
// y left, z up. The same numbers place the camera of the soft render (web/scene/still.mjs), so
// that a render and the annotations on top of it are registered.
const Drawing = (() => {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";

  // ---------- vectors ----------
  const add = (a, b, s = 1) => [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];
  const sub = (a, b) => add(a, b, -1);
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (a) => scale(a, 1 / (Math.hypot(a[0], a[1], a[2]) || 1));
  const turn = (R, v) => [dot(R[0], v), dot(R[1], v), dot(R[2], v)];
  const LEVEL = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  // Rz(yaw) Ry(pitch) Rx(roll), body to world.
  function attitude(roll, pitch, yaw = 0) {
    const cr = Math.cos(roll), sr = Math.sin(roll), cp = Math.cos(pitch), sp = Math.sin(pitch), cy = Math.cos(yaw), sy = Math.sin(yaw);
    return [
      [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
      [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
      [-sp, cp * sr, cp * cr],
    ];
  }

  // ---------- projection ----------
  const DEG = Math.PI / 180;
  // The viewpoint shared by all drawings.
  const VIEW = { azimuth: -36 * DEG, elevation: 30 * DEG, distance: 3.6 };

  // Perspective view. `pixels`: size of one metre at the target, in viewBox units; `centre`: where
  // the target falls. Returns project(point) -> [x, y], with .depth, .eye, .forward, .right, .up
  // and .camera (what a renderer needs to reproduce it).
  function view({ azimuth = VIEW.azimuth, elevation = VIEW.elevation, distance = VIEW.distance, target = [0, 0, 0], pixels, centre }) {
    const back = [Math.cos(elevation) * Math.cos(azimuth), Math.cos(elevation) * Math.sin(azimuth), Math.sin(elevation)];
    const eye = add(target, back, distance);
    const forward = scale(back, -1);
    const right = [-Math.sin(azimuth), Math.cos(azimuth), 0];
    const up = cross(right, forward);
    const f = pixels * distance;
    const project = (p) => {
      const rel = sub(p, eye), d = dot(rel, forward);
      return [centre[0] + (f * dot(rel, right)) / d, centre[1] - (f * dot(rel, up)) / d];
    };
    return Object.assign(project, {
      depth: (p) => dot(sub(p, eye), forward),
      // World point at `depth` metres beyond the target that falls on the viewBox point (x, y).
      at(x, y, depth = 0) {
        const d = distance + depth;
        return add(add(add(eye, forward, d), right, ((x - centre[0]) * d) / f), up, ((centre[1] - y) * d) / f);
      },
      eye, forward, right, up,
      camera: { eye, target, f, centre },
    });
  }

  // ---------- the hexarotor ----------
  // Same numbers as HexaParams and allocation() in src/knode_drone/hexarotor.py.
  const PARAMS = { arm: 0.38998, tilt: 0.3490658 };
  // Drawing dimensions, those of web/scene/src/drone.js.
  const SIZE = { hub: 0.035, blade: 0.032, prop: 0.14, drop: 0.17, skid: 0.16 };
  // Where the blades of each rotor are drawn, degrees: chosen so that none is seen edge-on.
  const SPIN = [80, 100, 160, 20, 75, 140];

  // Position and thrust axis of each rotor in the body frame. `hub` is the centre of the propeller.
  function rotors(params = PARAMS) {
    return Array.from({ length: 6 }, (_, i) => {
      const angle = (i * Math.PI) / 3, c = Math.cos(angle), s = Math.sin(angle);
      const tilt = (i % 2 ? 1 : -1) * params.tilt;
      const axis = [s * Math.sin(tilt), -c * Math.sin(tilt), Math.cos(tilt)];
      const position = [params.arm * c, params.arm * s, SIZE.hub];
      return { angle, tilt, position, axis, radial: [c, s, 0], hub: add(position, axis, SIZE.blade) };
    });
  }

  // Ring of n points around `axis`; `phase` turns it.
  function ring(centre, axis, radius, n, phase = 0) {
    const e = unit(cross(axis, Math.abs(axis[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0])), f = cross(axis, e);
    return Array.from({ length: n }, (_, k) => {
      const t = phase + (2 * Math.PI * k) / n;
      return add(add(centre, e, radius * Math.cos(t)), f, radius * Math.sin(t));
    });
  }

  // Convex solids as {points, faces}; every face is a list of indices.
  function frustum(a, b, ra, rb, n = 20, phase = 0) {
    const axis = unit(sub(b, a));
    const points = [...ring(a, axis, ra, n, phase), ...ring(b, axis, rb, n, phase)];
    const faces = [[...Array(n).keys()], [...Array(n).keys()].map((i) => i + n)];
    for (let i = 0; i < n; i++) faces.push([i, (i + 1) % n, ((i + 1) % n) + n, i + n]);
    return { points, faces };
  }
  function box([cx, cy, cz], [w, d, h]) {
    const points = [];
    for (const z of [-h, h]) for (const [x, y] of [[-w, -d], [w, -d], [w, d], [-w, d]]) points.push([cx + x / 2, cy + y / 2, cz + z / 2]);
    return { points, faces: [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]] };
  }

  function hull(points) {
    const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const half = (list) => {
      const out = [];
      for (const q of list) {
        while (out.length > 1) {
          const [a, b] = out.slice(-2);
          if ((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) > 0) break;
          out.pop();
        }
        out.push(q);
      }
      return out.slice(0, -1);
    };
    return [...half(p), ...half(p.reverse())];
  }

  const node = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    parent.append(n);
    return n;
  };
  const d = (points, closed = true) => "M" + points.map((p) => p[0].toFixed(2) + " " + p[1].toFixed(2)).join("L") + (closed ? "Z" : "");
  const INK = "var(--ink)", PAPER = "var(--page, #fff)";
  const stroke = (color, width, extra) => ({ stroke: color, "stroke-width": width, "vector-effect": "non-scaling-stroke", "stroke-linejoin": "round", "stroke-linecap": "round", ...extra });

  // One convex solid with its hidden lines removed: the outline filled with paper, then the edges
  // that are on the silhouette or are sharp creases between two visible faces.
  function solid(parent, project, { points, faces }, color = INK, width = 1.1) {
    const centre = scale(points.reduce((a, b) => add(a, b)), 1 / points.length);
    const flat = points.map((p) => project(p));
    node("path", { d: d(hull(flat)), fill: PAPER, stroke: "none" }, parent);
    const edges = new Map();
    for (const face of faces) {
      const [a, b, c] = face.map((i) => points[i]);
      let normal = unit(cross(sub(b, a), sub(c, a)));
      if (dot(normal, sub(a, centre)) < 0) normal = scale(normal, -1);
      const front = dot(normal, sub(project.eye, a)) > 0;
      face.forEach((i, k) => {
        const j = face[(k + 1) % face.length];
        const key = i < j ? `${i} ${j}` : `${j} ${i}`;
        if (!edges.has(key)) edges.set(key, []);
        edges.get(key).push({ front, normal });
      });
    }
    let path = "";
    for (const [key, [p, q]] of edges) {
      const visible = p.front !== q.front || (p.front && q.front && dot(p.normal, q.normal) < 0.8);
      if (visible) path += d(key.split(" ").map((i) => flat[i]), false);
    }
    node("path", { d: path, fill: "none", ...stroke(color, width) }, parent);
  }

  // Two blades, turned by `phase` in the plane of the rotor.
  function propeller(parent, project, hub, axis, radius, phase, color) {
    node("path", { d: d(ring(hub, axis, radius, 72).map((p) => project(p))), fill: "none", ...stroke("var(--ink-2)", 1, color ? { stroke: color } : { "stroke-opacity": 0.75 }) }, parent);
    const [e, f] = [ring(hub, axis, 1, 4, phase)[0], ring(hub, axis, 1, 4, phase)[1]].map((p) => sub(p, hub));
    const outline = [[0.06, 0.06], [0.3, 0.2], [0.55, 0.19], [0.82, 0.12], [0.97, 0.03], [0.95, -0.03], [0.7, -0.05], [0.4, -0.06], [0.06, -0.06]];
    for (const side of [1, -1]) {
      const blade = outline.map(([x, y]) => project(add(add(hub, e, side * x * radius), f, side * y * radius)));
      node("path", { d: d(blade), fill: PAPER, ...stroke(color || INK, 1) }, parent);
    }
    solid(parent, project, frustum(add(hub, axis, -0.012), add(hub, axis, 0.014), 0.016, 0.01, 20), color || INK, 1);
  }

  // The hexarotor at pose (R, at), drawn far parts first so that near parts cover them.
  // highlight: {rotor, color} draws one rotor in a colour. Returns {group, rotors, place, direction}.
  function drone(parent, project, { R = LEVEL, at = [0, 0, 0], params = PARAMS, legs = true, highlight } = {}) {
    const group = node("g", { class: "drone" }, parent);
    const place = (p) => add(turn(R, p), at);
    const placed = (s) => ({ points: s.points.map(place), faces: s.faces });
    const list = rotors(params);
    const items = [];
    const item = (p, layer, draw) => items.push({ depth: project.depth(place(p)), layer, draw });
    const put = (s, color, width) => (g) => solid(g, project, placed(s), color, width);

    // Landing gear and battery are below the plates: always under the rest, seen from above.
    if (legs) {
      for (const side of [-1, 1]) {
        const y = side * SIZE.skid, z = -SIZE.drop;
        item([0, y, z], 0, put(frustum([-0.19, y, z], [0.19, y, z], 0.01, 0.01, 24), INK, 1));
        for (const end of [-1, 1]) {
          const top = [end * 0.07, side * 0.055, -0.02], foot = [end * 0.12, y, z];
          item(scale(add(top, foot), 0.5), 0, put(frustum(top, foot, 0.009, 0.009, 24), INK, 1));
        }
      }
      item([0, 0, -0.05], 1, put(box([0, 0, -0.053], [0.15, 0.075, 0.05])));
    }
    // Central body: two hexagonal plates, a core between them, the electronics on top.
    item([0, 0, 0], 2, (g) => {
      // ring() about +z starts from +y: the arms leave from the middle of the sides.
      const hex = (z0, z1, r) => solid(g, project, placed(frustum([0, 0, z0], [0, 0, z1], r, r, 6)));
      hex(-0.028, -0.016, 0.12);
      hex(-0.016, 0.016, 0.075);
      // The arms are clamped between the plates: the upper plate and the dome cover their roots.
      for (const r of list) {
        const end = [r.position[0] - 0.026 * r.radial[0], r.position[1] - 0.026 * r.radial[1], 0.004];
        solid(g, project, placed(frustum(scale(r.radial, 0.075), end, 0.013, 0.013, 20)));
      }
      hex(0.016, 0.028, 0.12);
      solid(g, project, placed(frustum([0, 0, 0.028], [0, 0, 0.074], 0.072, 0.044, 40)));
    });
    list.forEach((r, i) => {
      const color = highlight?.rotor === i ? highlight.color : undefined;
      const motorAt = (s) => add(r.position, r.axis, s);
      // Motors come after the arms, so that every arm ends cleanly on the side of its motor.
      item(r.position, 3, (g) => {
        solid(g, project, placed(frustum(motorAt(-0.052), motorAt(0.006), 0.032, 0.032, 24)), color || INK);
        solid(g, project, placed(frustum(motorAt(0.006), motorAt(SIZE.blade), 0.007, 0.007, 20)), color || INK, 1);
        propeller(g, project, place(r.hub), turn(R, r.axis), SIZE.prop, SPIN[i] * DEG, color);
      });
    });
    items.sort((a, b) => a.layer - b.layer || b.depth - a.depth);
    for (const it of items) it.draw(group);
    return { group, rotors: list, place, direction: (v) => turn(R, v) };
  }

  // ---------- figure: an SVG with labels placed over it in percent ----------
  // math.labels holds pre-rendered KaTeX (dist/math.json). image: url of a render under the SVG.
  function figure(host, { width, height, label, math, image }) {
    const box = document.createElement("div");
    box.className = "drawingbox";
    Object.assign(box.style, { position: "relative", width: "100%", aspectRatio: `${width} / ${height}` });
    if (image) {
      const img = document.createElement("img");
      Object.assign(img, { src: image, alt: "" });
      Object.assign(img.style, { position: "absolute", left: 0, top: 0, width: "100%", height: "100%" });
      box.append(img);
    }
    const svg = node("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label }, box);
    Object.assign(svg.style, { position: "absolute", left: 0, top: 0, width: "100%", height: "100%", overflow: "visible" });
    host.append(box);

    const line = (a, b, { color = INK, width: w = 1.5, dash } = {}) =>
      node("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], ...stroke(color, w, dash ? { "stroke-dasharray": dash } : {}) }, svg);
    const arrow = (a, b, options = {}) => {
      const { color = INK, head = 11 } = options;
      const length = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const u = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
      const base = [b[0] - u[0] * head, b[1] - u[1] * head];
      line(a, base, options);
      const wing = head * 0.34;
      node("path", { d: d([b, [base[0] - u[1] * wing, base[1] + u[0] * wing], [base[0] + u[1] * wing, base[1] - u[0] * wing]]), fill: color, stroke: "none" }, svg);
    };
    const dotAt = (p, r = 2.6, color = INK) => node("circle", { cx: p[0], cy: p[1], r, fill: color }, svg);
    // Label beside point p. side: where the label sits (n, s, e, w, ne, nw, se, sw, c).
    const text = (p, tex, side = "e", gap = 5, color) => {
      const x = side.includes("e") ? 1 : side.includes("w") ? -1 : 0;
      const y = side.includes("s") ? 1 : side.startsWith("n") ? -1 : 0;
      const span = document.createElement("span");
      span.className = "mathlabel";
      span.innerHTML = math.labels[tex];
      Object.assign(span.style, {
        position: "absolute",
        left: `${(100 * (p[0] + x * gap)) / width}%`,
        top: `${(100 * (p[1] + y * gap)) / height}%`,
        transform: `translate(${-50 + 50 * x}%, ${-50 + 50 * y}%)`,
        whiteSpace: "nowrap",
        lineHeight: 1,
      });
      if (color) span.style.color = color;
      box.append(span);
      return span;
    };
    // Frame of three axes. axes: [{to: 3D point, tex, side, color}], from the 3D point `origin`.
    const frame = (project, origin, axes, options = {}) => {
      const o = project(origin);
      for (const a of axes) {
        const tip = project(a.to);
        arrow(o, tip, { ...options, color: a.color || options.color || INK });
        if (a.tex) text(tip, a.tex, a.side, a.gap);
      }
      dotAt(o, 2.6, options.color || INK);
    };
    return { box, svg, line, arrow, dot: dotAt, text, frame, node: (tag, attrs) => node(tag, attrs, svg) };
  }

  // ---------- the drone with its frames ----------
  const FRAMES = {
    width: 600,
    height: 500,
    pose: { R: attitude(0.07, -0.09), at: [0, 0, 0] },
    // Drone centre and world origin, in viewBox units.
    view: { pixels: 420, centre: [322, 246] },
    origin: [92, 427],
    rotor: 3,
    ground: -0.19, // m below the centre: where the render puts its contact shadow
  };
  const LABEL = "The world frame, the position p of the drone, the body frame in its centre, and one rotor with its own frame and its thrust, tilted away from the vertical of the body.";

  // style "line": the drone is drawn here. style "render": `image` is the still of the 3D model
  // taken with the same view, and only the annotations are drawn.
  function frames(host, math, { style = "line", image, params = PARAMS } = {}) {
    const { width, height, pose } = FRAMES;
    const project = view(FRAMES.view);
    const fig = figure(host, { width, height, label: LABEL, math, image: style === "render" ? image : undefined });
    const body = (p) => add(turn(pose.R, p), pose.at);
    const hex = style === "line" ? drone(fig.svg, project, { ...pose, params }) : null;
    const rotor = rotors(params)[FRAMES.rotor];

    // World frame and position.
    const origin = project.at(...FRAMES.origin, 0);
    fig.frame(project, origin, [
      { to: add(origin, [0.25, 0, 0]), tex: "x_W", side: "e" },
      { to: add(origin, [0, 0.25, 0]), tex: "y_W", side: "e" },
      { to: add(origin, [0, 0, 0.25]), tex: "z_W", side: "n" },
    ]);
    fig.text(project(origin), "@FW", "sw", 9);
    const centre = project(body([0, 0, 0])), start = project(origin);
    fig.arrow(start, centre);
    const mid = [start[0] + 0.3 * (centre[0] - start[0]), start[1] + 0.3 * (centre[1] - start[1])];
    fig.text(mid, "@p", "nw", 4);

    // Body frame.
    fig.frame(project, body([0, 0, 0]), [
      { to: body([0.7, 0, 0]), tex: "x_B", side: "e" },
      { to: body([0, 0.68, 0]), tex: "y_B", side: "e" },
      { to: body([0, 0, 0.42]), tex: "z_B", side: "n" },
    ]);
    fig.text([centre[0] + 27, centre[1] + 69], "@FB", "c", 0).classList.add("onpart");

    // One rotor: its frame, the thrust along its own axis, and the body vertical for comparison.
    const hub = body(rotor.hub);
    const tangent = cross(rotor.axis, rotor.radial);
    const short = (v, l) => body(add(rotor.hub, unit(v), l));
    const out = sub(rotor.radial, scale(rotor.axis, dot(rotor.radial, rotor.axis)));
    fig.frame(project, hub, [{ to: short(out, 0.22) }, { to: short(tangent, 0.2) }], { width: 1.2, head: 8 });
    const vertical = project(body(add(rotor.hub, [0, 0, 1], 0.33)));
    fig.line(project(hub), vertical, { color: "var(--ink-2)", width: 1, dash: "4 4" });
    const tip = project(short(rotor.axis, 0.36));
    fig.arrow(project(hub), tip, { color: "var(--physics)", head: 13 });
    fig.dot(project(hub));
    fig.text(tip, "@gammai", "e", 7, "var(--physics)");
    fig.text(project(short(out, 0.22)), "@FA", "w", 11);
    return { ...fig, project, drone: hex };
  }

  return { VIEW, PARAMS, SIZE, SPIN, FRAMES, view, rotors, attitude, solid, frustum, box, drone, figure, frames };
})();
if (typeof module !== "undefined") module.exports = Drawing;
