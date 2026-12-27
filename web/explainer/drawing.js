// Drawings of the hexarotor: a soft render (stills made by web/scene/still.mjs) with vectors and
// labels in SVG on top, both from one projection, so that they are registered. Plain script (const
// Drawing) that also works as a CommonJS module. World axes: x forward, y left, z up.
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
  // HexaParams of src/knode_drone/hexarotor.py. cd is the torque per newton of thrust of the paper
  // (0.0203 m), i.e. HexaParams(c_t=0.0203, c_f=1): the lab keeps the 17.3 m of the thesis code.
  const PARAMS = { arm: 0.38998, tilt: 0.3490658, cd: 0.0203, mass: 2.81, gravity: 9.81, J: [0.115, 0.114, 0.194] };
  // Drawing dimensions, those of web/scene/src/drone.js.
  const SIZE = { hub: 0.035, blade: 0.032, prop: 0.14 };
  // Where the blades of each rotor are drawn, degrees: chosen so that none is seen edge-on.
  const SPIN = [80, 100, 160, 20, 75, 140];

  // Rotor i (0-based, rotor i + 1 of the paper): thrust axis, position, spin. k = -1 is a
  // counter-clockwise rotor: its reaction torque on the drone turns clockwise about the axis.
  // `position` and `hub` are where the model draws the motor and the propeller; the lever arm of
  // the allocation is `lever`, in the plane of the arms.
  function rotors(params = PARAMS) {
    return Array.from({ length: 6 }, (_, i) => {
      const angle = (i * Math.PI) / 3, c = Math.cos(angle), s = Math.sin(angle);
      const k = i % 2 ? 1 : -1, tilt = k * params.tilt;
      const axis = [s * Math.sin(tilt), -c * Math.sin(tilt), Math.cos(tilt)];
      const lever = [params.arm * c, params.arm * s, 0];
      const position = [lever[0], lever[1], SIZE.hub];
      return { angle, k, tilt, axis, lever, position, radial: [c, s, 0], hub: add(position, axis, SIZE.blade) };
    });
  }

  // 6x6: rotor thrusts [N] -> body force [N] and torque [N m], equation of the paper.
  function matrix(params = PARAMS) {
    const columns = rotors(params).map((r) => [...r.axis, ...add(cross(r.lever, r.axis), r.axis, r.k * params.cd)]);
    return columns[0].map((_, row) => columns.map((c) => c[row]));
  }
  const times = (M, v) => M.map((row) => row.reduce((sum, m, j) => sum + m * v[j], 0));
  // Least-squares solution of M x = b by the normal equations (M has full column rank).
  function solve(M, b) {
    const n = M[0].length;
    const A = Array.from({ length: n }, (_, i) => [
      ...Array.from({ length: n }, (_, j) => M.reduce((s, row) => s + row[i] * row[j], 0)),
      M.reduce((s, row, k) => s + row[i] * b[k], 0),
    ]);
    for (let col = 0; col < n; col++) {
      let pivot = col;
      for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[pivot][col])) pivot = r;
      [A[col], A[pivot]] = [A[pivot], A[col]];
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const factor = A[r][col] / A[col][col];
        for (let j = col; j <= n; j++) A[r][j] -= factor * A[col][j];
      }
    }
    return A.map((row, i) => row[n] / row[i]);
  }

  // Screen 4: a level drone and one set of thrusts. Both cases ask for the same roll torque and
  // carry the weight; only the tilted rotors can also push sideways.
  const WEIGHT = PARAMS.mass * PARAMS.gravity;
  function example(tilted) {
    const params = { ...PARAMS, tilt: tilted ? PARAMS.tilt : 0 };
    const G = matrix(params);
    let gamma;
    if (tilted) gamma = solve(G, [0, 4.5, WEIGHT, 0.7, 0, 0]);
    else {
      // Parallel rotors: G has rank 4. Solve for [f_z, torque] and take the smallest thrusts.
      const rows = G.slice(2);
      const gram = rows.map((a) => rows.map((b) => a.reduce((s, v, i) => s + v * b[i], 0)));
      const lambda = solve(gram, [WEIGHT, 0.7, 0, 0]);
      gamma = rows[0].map((_, i) => rows.reduce((s, row, k) => s + row[i] * lambda[k], 0));
    }
    const w = times(G, gamma);
    return { params, gamma, force: w.slice(0, 3), torque: w.slice(3) };
  }

  // Screens 5 and 6: one state. The drone rolls and pitches a little and turns with omega; the
  // rotors give the body wrench asked for, somebody pushes and twists it.
  function state() {
    const R = attitude(0.07, -0.09);
    const J = PARAMS.J;
    const omega = [2.8, 0, -0.9]; // body, rad/s
    const gamma = solve(matrix(), [0, 0, 1.04 * WEIGHT, -1.3, 0, 0]);
    const w = times(matrix(), gamma);
    return {
      R,
      omega,
      gamma,
      gravity: [0, 0, -WEIGHT], // world, N
      actuation: turn(R, w.slice(0, 3)), // world, N
      push: scale(unit([0.59, 0.81, 0]), 34), // world, N
      torque: w.slice(3), // body, N m
      twist: [0, 0.9, 0], // body, N m
      gyro: scale(cross(omega, [J[0] * omega[0], J[1] * omega[1], J[2] * omega[2]]), -1), // body, N m
    };
  }

  // Arc around `axis`: positive sweep turns counter-clockwise seen from the tip of the axis.
  function arc(centre, axis, radius, start, sweep, n = 48) {
    const a = unit(axis);
    const e = unit(cross(a, Math.abs(a[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0])), f = cross(a, e);
    return Array.from({ length: n + 1 }, (_, i) => {
      const t = start + (sweep * i) / n;
      return add(add(centre, e, radius * Math.cos(t)), f, radius * Math.sin(t));
    });
  }

  // Screen 3: rotor 3 of the paper, counter-clockwise. Spin about +axis, reaction about k * axis.
  function rotorModel() {
    const index = 2;
    const r = rotors()[index];
    return {
      index,
      ...r,
      spin: arc(r.hub, r.axis, 0.172, -35 * DEG, 150 * DEG),
      reaction: arc(add(r.hub, r.axis, -0.14), r.axis, 0.08, 130 * DEG, r.k * 250 * DEG),
    };
  }

  // Body to world, from a quaternion w x y z.
  function fromQuaternion([w, x, y, z]) {
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ];
  }

  // ---------- figures ----------
  const WIDTH = 600, HEIGHT = 400; // viewBox units, the same for all figures
  const POSE = { R: attitude(0.07, -0.09) };
  const ACROSS = { azimuth: -90 * DEG, elevation: 20 * DEG, distance: 5, target: [-0.72, 0.4, 2.37], pixels: 262, centre: [300, 186] };
  // What each still shows: the camera (also of the annotations), the attitude, the tilt of the
  // rotors, and for the close-up the only rotor kept.
  const FIGURES = {
    frames: { view: { pixels: 385, centre: [340, 232] }, ...POSE },
    rotor: { view: { pixels: 1220, centre: [292, 196], target: rotors()[2].hub }, R: LEVEL, only: 2 },
    "allocation-tilted": { view: { pixels: 410, centre: [292, 238] }, R: LEVEL },
    "allocation-parallel": { view: { pixels: 410, centre: [292, 238] }, R: LEVEL, tilt: 0 },
    freebody: { view: { pixels: 340, centre: [312, 188] }, R: state().R },
    // Screen 1, also the drone of screen 10.
    problem: { view: { pixels: 250, centre: [238, 138] }, R: LEVEL, width: 400, height: 330 },
    // Screens 7 and 9: seen from the side (azimuth -90 deg), where the gaps of TALK.paths show
    // best; `paths` names the drones at the ends.
    paths: { view: ACROSS, paths: ["real", "physics"] },
    "paths-knode": { view: ACROSS, paths: ["real", "physics", "knode"] },
  };

  const THIN = 1, MAIN = 1.5; // screen px: no line is ever thicker
  const node = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    parent.append(n);
    return n;
  };
  const d = (points, closed = false) => "M" + points.map((p) => p[0].toFixed(2) + " " + p[1].toFixed(2)).join("L") + (closed ? "Z" : "");
  const INK = "var(--ink)", SOFT = "var(--ink-2)", PHYSICS = "var(--physics)";
  const stroke = (color, width, extra) => ({ stroke: color, "stroke-width": width, "vector-effect": "non-scaling-stroke", "stroke-linejoin": "round", "stroke-linecap": "round", ...extra });
  const along = (a, b, t) => [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];

  // A still with an SVG and the labels over it, in percent. math.labels holds pre-rendered KaTeX.
  function figure(host, math, stills, label, { width = WIDTH, height = HEIGHT, font = "clamp(14px, 2.3cqw, 26px)", image = [0, 0, width, height] } = {}) {
    const box = document.createElement("div");
    box.className = "drawingbox";
    Object.assign(box.style, { position: "relative", width: "100%", aspectRatio: `${width} / ${height}`, containerType: "inline-size" });
    const img = document.createElement("img");
    img.alt = "";
    const percent = (v, of) => `${(100 * v) / of}%`;
    Object.assign(img.style, { position: "absolute", left: percent(image[0], width), top: percent(image[1], height), width: percent(image[2], width), height: percent(image[3], height) });
    if (stills) box.append(img);
    const svg = node("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label }, box);
    Object.assign(svg.style, { position: "absolute", left: "0", top: "0", width: "100%", height: "100%", overflow: "visible" });
    host.append(box);
    let spans = [];

    function clear(name) {
      if (name) img.src = stills[name];
      while (svg.firstChild) svg.firstChild.remove();
      spans.forEach((s) => s.remove());
      spans = [];
    }
    // Everything of one vector or frame: its lines and its labels carry the same data-term.
    function term(name) {
      const g = node("g", name ? { "data-term": name } : {}, svg);
      const line = (points, { color = INK, width = THIN, dash, opacity } = {}) =>
        node("path", { d: d(points), fill: "none", ...stroke(color, width, { ...(dash && { "stroke-dasharray": dash }), ...(opacity && { "stroke-opacity": opacity }) }) }, g);
      const head = (from, tip, color, size) => {
        const length = Math.hypot(tip[0] - from[0], tip[1] - from[1]) || 1;
        const u = [(tip[0] - from[0]) / length, (tip[1] - from[1]) / length];
        const base = [tip[0] - u[0] * size, tip[1] - u[1] * size], wing = size * 0.34;
        node("path", { d: d([tip, [base[0] - u[1] * wing, base[1] + u[0] * wing], [base[0] + u[1] * wing, base[1] - u[0] * wing]], true), fill: color, stroke: "none" }, g);
        return base;
      };
      // fade: share of the arrow, from its tail, that crosses the drone and is drawn faint.
      const arrow = (a, b, { color = INK, width = THIN, size = width > THIN ? 10 : 8, fade = 0, dash } = {}) => {
        const base = head(a, b, color, size);
        const start = fade ? along(a, b, fade) : a;
        if (fade) line([a, start], { color, width, dash, opacity: 0.25 });
        line([start, base], { color, width, dash });
      };
      // A polyline with an arrowhead at its end: the sense of a rotation.
      const turning = (points, { color = INK, width = MAIN, size = 10 } = {}) => {
        const tip = points[points.length - 1];
        let back = points.length - 2;
        while (back > 0 && Math.hypot(tip[0] - points[back][0], tip[1] - points[back][1]) < size) back--;
        head(points[back], tip, color, size);
        line(points.slice(0, back + 1).concat([along(points[back], tip, 0.3)]), { color, width });
      };
      const dot = (p, color = INK, r = 2.2) => node("circle", { cx: p[0], cy: p[1], r, fill: color }, g);
      // Label beside point p. side: where the label sits (n, s, e, w, ne, nw, se, sw, c).
      // `tex` is a key of math.labels; with `plain` it is the text itself.
      const text = (p, tex, side = "e", { gap = 4, color, plain } = {}) => {
        const x = side.includes("e") ? 1 : side.includes("w") ? -1 : 0;
        const y = side.includes("s") ? 1 : side.startsWith("n") ? -1 : 0;
        const span = document.createElement("span");
        span.className = plain ? "mathlabel word" : "mathlabel";
        if (name) span.setAttribute("data-term", name);
        if (plain) span.textContent = tex;
        else span.innerHTML = math.labels[tex];
        Object.assign(span.style, {
          position: "absolute",
          left: percent(p[0] + x * gap, width),
          top: percent(p[1] + y * gap, height),
          transform: `translate(${-50 + 50 * x}%, ${-50 + 50 * y}%)`,
          whiteSpace: "nowrap",
          lineHeight: "1",
          fontSize: font,
          color: color || INK,
        });
        box.append(span);
        spans.push(span);
        return span;
      };
      const word = (p, words, side, options) => text(p, words, side, { ...options, plain: true });
      return { g, line, arrow, turning, dot, text, word };
    }
    return { box, svg, img, clear, term };
  }

  const setup = (name) => {
    const spec = FIGURES[name];
    const project = view(spec.view);
    return { project, body: (p) => turn(spec.R, p), at: (p) => project(turn(spec.R, p)) };
  };

  // Screen 2: where things are, and in which frame.
  function frames(host, math, stills) {
    const fig = figure(host, math, stills, "The world frame, the position p of the drone, the body frame in its centre, and the frame of one rotor, drawn just above it.");
    fig.clear("frames");
    const { project, body, at } = setup("frames");
    const centre = at([0, 0, 0]);

    const world = fig.term("world");
    const origin = project.at(76, 326, 0), o = project(origin);
    // The heading of the world frame is free: chosen so that no axis runs along p.
    const heading = attitude(0, 0, -20 * DEG);
    for (const [axis, tex, side] of [[0, "x_W", "e"], [1, "y_W", "e"], [2, "z_W", "n"]]) {
      const end = add(origin, turn(heading, LEVEL[axis]), 0.21);
      world.arrow(o, project(end));
      world.text(project(end), tex, side);
    }
    world.dot(o);
    world.text(o, "@FW", "sw", { gap: 5 });

    const position = fig.term("position");
    // Drawn from the centre backwards, so that the part crossing the drone is the faint one.
    const reach = along(o, centre, 1);
    position.line([o, along(o, centre, 0.68)]);
    position.line([along(o, centre, 0.68), along(o, centre, 0.95)], { opacity: 0.3 });
    position.arrow(along(o, centre, 0.93), reach, { size: 8 });
    position.text(along(o, centre, 0.3), "@p", "nw", { gap: 3 });

    const frame = fig.term("body");
    for (const [tip, tex, side, fade] of [[[0.68, 0, 0], "x_B", "e", 0.66], [[0, 0.66, 0], "y_B", "e", 0.27], [[0, 0, 0.4], "z_B", "n", 0.22]]) {
      frame.arrow(centre, at(tip), { fade });
      frame.text(at(tip), tex, side);
    }
    frame.dot(centre);
    frame.text([centre[0] + 30, centre[1] + 66], "@FB", "c", { gap: 0 });

    // The frame of rotor 4, moved up along its own axis so that it does not cover the rotor.
    const r = rotors()[3];
    const lifted = add(r.hub, r.axis, 0.15);
    const own = fig.term("rotor");
    const x = unit(sub(r.radial, scale(r.axis, dot(r.radial, r.axis)))), y = cross(r.axis, x);
    const from = at(lifted);
    own.line([at(r.hub), from], { color: SOFT, dash: "2 4" });
    own.dot(at(r.hub), SOFT, 1.8);
    for (const [axis, length, tex, side] of [[x, 0.2, "x_{A_i}", "nw"], [y, 0.2, "y_{A_i}", "w"], [r.axis, 0.19, "z_{A_i}", "n"]]) {
      const tip = at(add(lifted, axis, length));
      own.arrow(from, tip);
      own.text(tip, tex, side);
    }
    own.dot(from);
    own.text(from, "@FA", "e", { gap: 9 });
    return { box: fig.box };
  }

  // Screen 3: one counter-clockwise rotor, its thrust, and the torque it returns.
  function rotor(host, math, stills) {
    const fig = figure(host, math, stills, "One rotor turning counter-clockwise: the thrust along its axis, the air pushed down, and the reaction torque turning the drone clockwise.");
    fig.clear("rotor");
    const { at } = setup("rotor");
    const m = rotorModel();

    const air = fig.term("");
    const side = unit(cross(m.axis, [Math.cos(-36 * DEG), Math.sin(-36 * DEG), 0]));
    for (const s of [-0.105, 0.105]) {
      const top = add(add(m.hub, side, s), m.axis, -0.02);
      air.arrow(at(top), at(add(top, m.axis, -0.085)), { color: SOFT, size: 7, dash: "3 4" });
    }

    const thrust = fig.term("thrust");
    const tip = at(add(m.hub, m.axis, 0.155));
    thrust.arrow(at(m.hub), tip, { color: PHYSICS, width: MAIN, size: 12 });
    thrust.dot(at(m.hub), PHYSICS, 2.5);
    thrust.text(tip, "@gammai", "e", { gap: 8, color: PHYSICS });

    const spin = fig.term("spin");
    const around = m.spin.map(at);
    spin.turning(around);
    spin.text(around[around.length - 1], "@Omega", "nw", { gap: 7 });

    const reaction = fig.term("reaction");
    const back = m.reaction.map(at);
    reaction.turning(back, { color: PHYSICS });
    const low = back.reduce((a, b) => (b[0] > a[0] ? b : a));
    reaction.text(low, "@taui", "e", { gap: 9, color: PHYSICS });
    return { box: fig.box };
  }

  // Lengths in the drawings, metres per unit: thrusts and the total force have their own scales.
  const PER_NEWTON = { thrust: 0.034, total: 0.0175 };

  // Screen 4: six thrusts become one force and one torque.
  function allocationFigure(host, math, stills, { tilted = true } = {}) {
    const fig = figure(host, math, stills, "The six rotor thrusts, each along its own axis, and the force and torque they add up to. With tilted rotors a level drone can push sideways; with parallel rotors it cannot.");
    function set(options) {
      const name = options.tilted ? "allocation-tilted" : "allocation-parallel";
      fig.clear(name);
      const { at } = setup(name);
      const e = example(options.tilted);
      const centre = at([0, 0, 0]);

      const thrust = fig.term("thrust");
      rotors(e.params).forEach((r, i) => {
        const tip = at(add(r.hub, r.axis, e.gamma[i] * PER_NEWTON.thrust));
        thrust.arrow(at(r.hub), tip, { color: PHYSICS });
        thrust.dot(at(r.hub), PHYSICS, 1.8);
        // Tilted, the sixth arrow ends on an arm: its name stands beside the tail.
        const beside = options.tilted && i === 5 ? [tip[0] - 9, tip[1] + 30] : tip;
        thrust.text(beside, `@gamma{\\gamma_${i + 1}}`, (options.tilted ? ["nw", "n", "n", "n", "n", "sw"] : ["ne", "n", "n", "n", "n", "nw"])[i], { gap: 3, color: PHYSICS });
      });

      const force = fig.term("actuation");
      const tip = at(scale(e.force, PER_NEWTON.total));
      // The body vertical, to see how far the force leans.
      force.line([centre, at([0, 0, 0.55])], { color: SOFT, dash: "4 5" });
      force.arrow(centre, tip, { color: PHYSICS, width: MAIN, size: 12 });
      force.dot(centre, PHYSICS, 2.5);
      force.text(tip, "@fa", "e", { gap: 7, color: PHYSICS });

      const torque = fig.term("torque");
      const axis = unit(e.torque), middle = scale(axis, 0.62);
      torque.line([at(scale(axis, 0.52)), at(scale(axis, 0.72))], { color: PHYSICS, dash: "2 4" });
      const ring = arc(middle, axis, 0.095, 150 * DEG, 270 * DEG).map(at);
      torque.turning(ring, { color: PHYSICS });
      torque.text([Math.max(...ring.map((p) => p[0])), at(middle)[1]], "@taua", "e", { gap: 7, color: PHYSICS });
    }
    set({ tilted });
    return { box: fig.box, set };
  }

  // Screens 5 and 6: force moves it, torque turns it. One state (see state()); lengths are free:
  // PER_FORCE metres per newton, torques and omega as arcs of one size around their own axis.
  const PER_FORCE = 0.016;
  function freebody(host, math, stills, { thrusts = false } = {}) {
    const fig = figure(host, math, stills, "Free-body diagram: gravity, actuation force, external push, actuation and external torque, angular velocity and the gyroscopic term.");
    fig.clear("freebody");
    const { project, at } = setup("freebody");
    const s = state();
    const centre = project([0, 0, 0]);

    if (thrusts) {
      const thrust = fig.term("thrust");
      rotors().forEach((r, i) => {
        const tip = at(add(r.hub, r.axis, s.gamma[i] * 0.036));
        thrust.arrow(at(r.hub), tip, { color: PHYSICS, size: 7 });
        thrust.text(tip, `@gamma{\\gamma_${i + 1}}`, ["w", "n", "n", "n", "sw", "n"][i], { gap: 3, color: PHYSICS });
      });
    }

    // Forces: world vectors from the centre of mass.
    for (const [name, vector, tex, side, color, fade] of [
      ["gravity", s.gravity, "-@m\\,@g\\,@zW", "w", PHYSICS, 0.2],
      ["actuation", s.actuation, "@fa", "e", PHYSICS, 0.12],
      ["push", s.push, "@fe", "s", INK, 0.2],
    ]) {
      const t = fig.term(name);
      const tip = project(scale(vector, PER_FORCE));
      t.arrow(centre, tip, { color, width: MAIN, size: 12, fade });
      t.text(tip, tex, side, { gap: 6, color });
    }
    fig.term("").dot(centre, INK, 3);

    // Torques and omega: body vectors, drawn as arcs around their axis.
    for (const [name, vector, distance, tex, side, color] of [
      ["torque", s.torque, 0.86, "@taua", "n", PHYSICS],
      ["twist", s.twist, 0.66, "@taue", "n", INK],
      ["gyro", s.gyro, 0.68, "-@omega\\times @J\\,@omega", "s", PHYSICS],
      ["omega", s.omega, 0.62, "@omega", "e", INK],
    ]) {
      const t = fig.term(name);
      const axis = unit(vector), middle = scale(axis, distance);
      t.line([at(scale(axis, distance - 0.12)), at(scale(axis, distance + 0.12))], { color, dash: "2 5", opacity: 0.7 });
      const ring = arc(middle, axis, 0.1, 150 * DEG, 280 * DEG).map(at);
      t.turning(ring, { color });
      const xs = ring.map((p) => p[0]), ys = ring.map((p) => p[1]);
      const beside = { n: [at(middle)[0], Math.min(...ys)], s: [at(middle)[0], Math.max(...ys)], e: [Math.max(...xs), at(middle)[1]] };
      t.text(beside[side], tex, side, { gap: 6, color });
    }
    return { box: fig.box };
  }

  // Screen 1: the wrench observer reads the error of the model as a force. Two panels, side by
  // side when there is room and one above the other on a phone.
  function problem(host, math, stills) {
    const row = document.createElement("div");
    row.className = "drawingrow";
    Object.assign(row.style, { display: "flex", flexWrap: "wrap", gap: "16px", width: "100%" });
    host.append(row);
    const [width, height] = [FIGURES.problem.width, FIGURES.problem.height];
    const PUSH = 96, PHANTOM = 82, FROM = 140, LOW = 282;
    const boxes = [true, false].map((pushed) => {
      const cell = document.createElement("div");
      Object.assign(cell.style, { flex: "1 1 320px", minWidth: "0" });
      row.append(cell);
      const fig = figure(cell, math, stills, pushed
        ? "Somebody pushes the drone. The wrench observer reports the push plus a phantom push."
        : "Nobody pushes the drone. The wrench observer still reports the phantom push.",
      { width, height, font: "clamp(14px, 4.2cqw, 24px)" });
      fig.clear("problem");
      const centre = view(FIGURES.problem.view)([0, 0, 0]);
      fig.term("").word([width / 2, 8], pushed ? "somebody pushes" : "nobody pushes", "s").style.fontWeight = "600";

      const push = fig.term("push");
      if (pushed) {
        const tip = [centre[0] - 138, centre[1]];
        push.arrow([tip[0] - PUSH, tip[1]], tip, { width: MAIN, size: 13 });
        push.word([tip[0] - PUSH / 2, tip[1]], "push", "n", { gap: 8 });
      }
      fig.term("").word([18, LOW], "reported", "e", { gap: 0, color: SOFT });
      if (pushed) {
        push.arrow([FROM, LOW], [FROM + PUSH, LOW], { width: MAIN, size: 13 });
        push.word([FROM + PUSH / 2, LOW], "push", "s", { gap: 10 });
      }
      const phantom = fig.term("phantom");
      const start = [FROM + PUSH, LOW], end = [FROM + PUSH + PHANTOM, LOW];
      phantom.arrow(start, end, { color: "var(--residual)", width: MAIN, size: 13, dash: "7 5" });
      phantom.word([(start[0] + end[0]) / 2, LOW], "phantom", "s", { gap: 10, color: "var(--residual)" });
      return fig.box;
    });
    return { box: row, panels: boxes };
  }

  // Screens 7 and 9: the same start and the same thrusts, the real drone and the models. The paths
  // and the end attitudes are TALK.paths, at true scale; the drones of the stills stand at the ends.
  const COLORS = { real: INK, physics: PHYSICS, knode: "var(--learned)" };
  const distance = (typeof Lab !== "undefined" ? Lab : require("../lab.js")).length; // one way to write lengths, on the whole page
  function paths(host, math, stills, TALK, { knode = false } = {}) {
    const data = TALK.paths;
    const names = knode ? ["real", "physics", "knode"] : ["real", "physics"];
    const apart = `${distance(data.gap.physics)} apart after ${data.horizon} s`;
    const fig = figure(host, math, stills, knode
      ? `Paths of the real drone, of the physics model and of the KNODE model from the same start with the same thrusts. The KNODE model ends on the real drone, ${distance(data.gap.knode)} from it. The physics model ends far above: the two are ${apart}.`
      : `Paths of the real drone and of the physics model from the same start with the same thrusts. They move apart: ${apart}.`);
    const name = knode ? "paths-knode" : "paths";
    fig.clear(name);
    const project = view(FIGURES[name].view);
    const ends = {};

    for (const key of names) {
      const t = fig.term(key);
      const flat = data[key].map((p) => project(p));
      ends[key] = flat[flat.length - 1];
      // Rotor rings of the models, in their colour: the stills show their bodies as faint ghosts.
      if (key !== "real") {
        const R = fromQuaternion(data.end_attitude[key]), at = data[key][data[key].length - 1];
        for (const rotor of rotors()) {
          const ring = arc(rotor.hub, rotor.axis, SIZE.prop, 0, 2 * Math.PI).map((p) => project(add(turn(R, p), at)));
          t.line(ring, { color: COLORS[key], opacity: 0.45 });
        }
      }
      // The path of the KNODE model runs on the real one: dashed, both can be seen.
      t.line(flat, { color: COLORS[key], width: MAIN, dash: key === "knode" ? "9 8" : undefined });
      t.dot(ends[key], COLORS[key], 3.2);
    }

    const RESIDUAL = "var(--residual)";
    const gap = fig.term("gap");
    gap.line([ends.real, ends.physics], { color: RESIDUAL });
    const middle = along(ends.real, ends.physics, 0.5);
    // On two lines where the drawing is too narrow for one.
    Object.assign(gap.word([middle[0] + 8, middle[1]], apart, "e", { gap: 4, color: RESIDUAL }).style, {
      whiteSpace: "normal", width: "max-content", maxWidth: "clamp(6.2em, calc((100cqw - 400px) * 100), 20em)", lineHeight: "1.15",
    });
    // The other names stand outside the drones, each with a thin leader to what it names.
    const leader = (t, from, to, color) => t.line([from, to], { color, dash: "2 4", opacity: 0.8 });
    const real = fig.term("real");
    leader(real, ends.real, [230, 356], INK);
    real.word([226, 360], "real", "s", { gap: 0 });
    const physics = fig.term("physics");
    leader(physics, ends.physics, [540, 34], PHYSICS);
    physics.word([544, 30], "physics", "n", { gap: 0, color: PHYSICS });
    if (knode) {
      const learned = fig.term("knode");
      leader(learned, ends.knode, [350, 356], COLORS.knode);
      learned.word([350, 360], "KNODE", "s", { gap: 0, color: COLORS.knode });
      gap.word([400, 360], distance(data.gap.knode), "se", { gap: 0, color: RESIDUAL });
    }
    const start = project(data.real[0]);
    const origin = fig.term("");
    fig.svg.append(origin.g);
    node("circle", { cx: start[0], cy: start[1], r: 5, fill: "var(--page, #fff)", ...stroke(INK, MAIN) }, origin.g);
    origin.word([start[0], start[1] + 8], "start", "s", { gap: 2 });
    return { box: fig.box, ends, start };
  }

  // Screen 10: where the data come from. One line from left to right, top to bottom on a phone.
  function data(host, math, stills) {
    const wrap = document.createElement("div");
    wrap.style.width = "100%";
    host.append(wrap);

    function draw(narrow) {
      while (wrap.firstChild) wrap.firstChild.remove();
      // Centres of: drone, sensors, estimator, recorded flight, model. All in viewBox units.
      const layout = narrow
        ? { width: 340, height: 640, image: [50, 0, 240, 198], font: "15px", drone: [170, 110], sensors: [170, 262], estimator: [170, 374], recorded: [120, 496], model: [120, 600] }
        : { width: 1000, height: 340, image: [0, 30, 230, 190], font: "clamp(14px, 1.9cqw, 24px)", drone: [125, 135], sensors: [345, 135], estimator: [570, 135], recorded: [810, 135], model: [810, 285] };
      const fig = figure(wrap, math, stills, "The sensors measure the drone, a state estimator turns the measurements into an estimate of the state, and the estimates are the recorded flight. The model predicts its own states.",
        { width: layout.width, height: layout.height, font: layout.font, image: layout.image });
      fig.clear("problem");
      const { drone, sensors, estimator, recorded, model } = layout;
      const flow = fig.term("");
      const link = (a, b, color = SOFT) => flow.arrow(a, b, { color, size: 9 });
      const outline = (t, points, options) => t.line([...points, points[0]], options);
      const rect = ([x, y], w, h) => [[x - w / 2, y - h / 2], [x + w / 2, y - h / 2], [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]];
      // Words stacked under each other, centred on x from y down.
      const lines = (t, x, y, list, step) => list.forEach(([words, color, math_], i) => {
        const at = [x, y + i * step];
        if (math_) t.text(at, words, "c", { gap: 0, color });
        else t.word(at, words, "c", { gap: 0, color });
      });
      const step = narrow ? 21 : 27;

      const truth = fig.term("true");
      const under = layout.image[1] + layout.image[3] * 0.93;
      if (narrow) {
        truth.word([14, 30], "true state", "e", { gap: 0 });
        truth.text([14, 56], "@x", "e", { gap: 0 });
      } else lines(truth, drone[0], under + 14, [["true state", INK], ["@x", INK, true]], step);

      // Sensors: a small box with waves.
      const sense = fig.term("sensors");
      const [sx, sy] = sensors;
      outline(sense, rect([sx, sy], 34, 34), {});
      sense.dot([sx, sy], INK, 3);
      for (const radius of [8, 13]) sense.line(arc([0, 0, 0], [0, 0, 1], radius, -135 * DEG, 90 * DEG, 12).map((p) => [sx + p[0], sy + p[1]]), {});
      if (narrow) lines(sense, sx + 82, sy - 11, [["sensors", SOFT], ["@y", INK, true]], step);
      else lines(sense, sx, sy + 44, [["sensors", SOFT], ["@y", INK, true]], step);

      const filter = fig.term("estimator");
      const size = narrow ? [220, 82] : [222, 108];
      outline(filter, rect(estimator, ...size), { dash: "6 5" });
      lines(filter, estimator[0], estimator[1] - step, [["state estimator", INK], ["e.g. EKF", SOFT], ["assumed perfect here", SOFT]], step);

      // Recorded flight: a cylinder.
      const store = fig.term("recorded");
      const [cx, cy] = recorded, rx = 34, ry = 9, half = 30;
      const oval = (y, from, sweep) => Array.from({ length: 33 }, (_, i) => {
        const a = from + (sweep * i) / 32;
        return [cx + rx * Math.cos(a), y + ry * Math.sin(a)];
      });
      store.line(oval(cy - half, 0, 2 * Math.PI), {});
      store.line([[cx - rx, cy - half], [cx - rx, cy + half]], {});
      store.line([[cx + rx, cy - half], [cx + rx, cy + half]], {});
      store.line(oval(cy + half, 0, Math.PI), {});
      const words = [["recorded flight", SOFT], ["estimated", INK], ["@xbar", INK, true]];
      if (narrow) lines(store, cx + 132, cy - step, words, step);
      else lines(store, cx, cy + 52, [["recorded flight", SOFT]], step);
      if (!narrow) lines(store, cx + 108, cy - step / 2, words.slice(1), step);

      // What the model says, to be told apart at a glance: all in the colour of learned things.
      const predicted = fig.term("predicted");
      const BLUE = "var(--learned)";
      const [mx, my] = model;
      outline(predicted, rect([mx, my], 70, 46), { color: BLUE });
      predicted.text([mx, my], "@fhat", "c", { gap: 0, color: BLUE });
      if (narrow) lines(predicted, mx + 132, my - step / 2, [["predicted", BLUE], ["@xhat", BLUE, true]], step);
      else lines(predicted, mx + 108, my - step / 2, [["predicted", BLUE], ["@xhat", BLUE, true]], step);

      if (narrow) {
        link([sx, 196], [sx, sy - 24]);
        link([sx, sy + 24], [sx, estimator[1] - size[1] / 2 - 6]);
        link([cx, estimator[1] + size[1] / 2 + 6], [cx, cy - half - 14]);
        link([mx, cy + half + 14], [mx, my - 29], BLUE);
      } else {
        link([drone[0] + 112, sy], [sx - 26, sy]);
        link([sx + 26, sy], [estimator[0] - size[0] / 2 - 8, sy]);
        link([estimator[0] + size[0] / 2 + 8, sy], [cx - rx - 10, sy]);
        link([cx, cy + 68], [mx, my - 29], BLUE);
      }
    }

    let narrow = host.clientWidth > 0 && host.clientWidth < 700;
    draw(narrow);
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(() => {
        const now = wrap.clientWidth > 0 && wrap.clientWidth < 700;
        if (wrap.clientWidth > 0 && now !== narrow) draw((narrow = now));
      }).observe(wrap);
    }
    return { box: wrap, draw };
  }

  return {
    VIEW, PARAMS, SIZE, SPIN, FIGURES, WIDTH, HEIGHT, view, rotors, attitude, fromQuaternion, matrix, example, state, arc, rotorModel, figure,
    frames, rotor, allocation: allocationFigure, freebody, problem, paths, data,
  };
})();
if (typeof module !== "undefined") module.exports = Drawing;
