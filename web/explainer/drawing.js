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
      push: scale(unit([-0.59, -0.81, 0]), 34), // world, N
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

  // ---------- figures ----------
  const WIDTH = 600, HEIGHT = 400; // viewBox units, the same for all figures
  const POSE = { R: attitude(0.07, -0.09) };
  // What each still shows: the camera (also of the annotations), the attitude, the tilt of the
  // rotors, and for the close-up the only rotor kept.
  const FIGURES = {
    frames: { view: { pixels: 385, centre: [340, 232] }, ...POSE },
    rotor: { view: { pixels: 1220, centre: [292, 196], target: rotors()[2].hub }, R: LEVEL, only: 2 },
    "allocation-tilted": { view: { pixels: 410, centre: [292, 238] }, R: LEVEL },
    "allocation-parallel": { view: { pixels: 410, centre: [292, 238] }, R: LEVEL, tilt: 0 },
    freebody: { view: { pixels: 340, centre: [312, 188] }, R: state().R },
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
  function figure(host, math, stills, label) {
    const box = document.createElement("div");
    box.className = "drawingbox";
    Object.assign(box.style, { position: "relative", width: "100%", aspectRatio: `${WIDTH} / ${HEIGHT}`, containerType: "inline-size" });
    const img = document.createElement("img");
    img.alt = "";
    Object.assign(img.style, { position: "absolute", left: "0", top: "0", width: "100%", height: "100%" });
    box.append(img);
    const svg = node("svg", { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, role: "img", "aria-label": label }, box);
    Object.assign(svg.style, { position: "absolute", left: "0", top: "0", width: "100%", height: "100%", overflow: "visible" });
    host.append(box);
    let spans = [];

    function clear(name) {
      img.src = stills[name];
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
      const text = (p, tex, side = "e", { gap = 4, color } = {}) => {
        const x = side.includes("e") ? 1 : side.includes("w") ? -1 : 0;
        const y = side.includes("s") ? 1 : side.startsWith("n") ? -1 : 0;
        const span = document.createElement("span");
        span.className = "mathlabel";
        if (name) span.setAttribute("data-term", name);
        span.innerHTML = math.labels[tex];
        Object.assign(span.style, {
          position: "absolute",
          left: `${(100 * (p[0] + x * gap)) / WIDTH}%`,
          top: `${(100 * (p[1] + y * gap)) / HEIGHT}%`,
          transform: `translate(${-50 + 50 * x}%, ${-50 + 50 * y}%)`,
          whiteSpace: "nowrap",
          lineHeight: "1",
          fontSize: "clamp(14px, 2.3cqw, 26px)",
          color: color || INK,
        });
        box.append(span);
        spans.push(span);
        return span;
      };
      return { g, line, arrow, turning, dot, text };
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
        thrust.text(tip, `@gamma{\\gamma_${i + 1}}`, (options.tilted ? ["nw", "n", "n", "n", "n", "w"] : ["ne", "n", "n", "n", "n", "nw"])[i], { gap: 3, color: PHYSICS });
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

  return {
    VIEW, PARAMS, SIZE, SPIN, FIGURES, WIDTH, HEIGHT, view, rotors, attitude, matrix, example, state, arc, rotorModel,
    frames, rotor, allocation: allocationFigure, freebody,
  };
})();
if (typeof module !== "undefined") module.exports = Drawing;
