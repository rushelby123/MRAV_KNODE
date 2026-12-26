// The thesis hexarotor in JavaScript: the same equations as src/knode_drone (hexarotor.py,
// rigid.py, residuals.py, observer.py). tests/test_web_hexarotor.py compares the two.
// State: [p(3), v(3), q(4) wxyz, w(3)]. p, v in the world frame, w and wrenches in the body frame.
const Hexa = (() => {
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  };
  const matVec = (m, v) => m.map((row) => dot(row, v));

  function toWorld(q, v) {
    const [w, x, y, z] = q;
    const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
    return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
  }
  function toBody(q, v) {
    const [w, x, y, z] = q;
    const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
    return [v[0] - w * tx + (y * tz - z * ty), v[1] - w * ty + (z * tx - x * tz), v[2] - w * tz + (x * ty - y * tx)];
  }
  function quatToMatrix([w, x, y, z]) {
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ];
  }
  function matrixToQuat(r) {
    const xx = r[0][0], yy = r[1][1], zz = r[2][2];
    const s = [1 + xx + yy + zz, 1 + xx - yy - zz, 1 - xx + yy - zz, 1 - xx - yy + zz];
    const a = r[2][1] - r[1][2], b = r[0][2] - r[2][0], c = r[1][0] - r[0][1];
    const d = r[0][1] + r[1][0], e = r[0][2] + r[2][0], f = r[1][2] + r[2][1];
    const table = [[s[0], a, b, c], [a, s[1], d, e], [b, d, s[2], f], [c, e, f, s[3]]];
    let best = 0;
    for (let i = 1; i < 4; i++) if (s[i] > s[best]) best = i;
    let q = table[best];
    const n = Math.hypot(...q) * (q[0] >= 0 ? 1 : -1);
    return q.map((v) => v / n);
  }

  function invert(matrix) {
    const n = matrix.length;
    const a = matrix.map((row, i) => [...row, ...row.map((_, j) => (i === j ? 1 : 0))]);
    for (let c = 0; c < n; c++) {
      let pivot = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[pivot][c])) pivot = r;
      [a[c], a[pivot]] = [a[pivot], a[c]];
      const d = a[c][c];
      a[c] = a[c].map((v) => v / d);
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = a[r][c];
        a[r] = a[r].map((v, k) => v - f * a[c][k]);
      }
    }
    return a.map((row) => row.slice(n));
  }

  // What the model believes: every parameter times (1 + error).
  function believed(p, errors) {
    const out = { ...p };
    for (const k of ["mass", "tilt", "arm", "c_t", "c_f"]) out[k] = p[k] * (1 + (errors[k] || 0));
    for (const k of ["jx", "jy", "jz"]) out[k] = p[k] * (1 + (errors.inertia || 0));
    return out;
  }

  // 6x6: rotor thrusts -> body wrench. Rotor i sits at i * 60 degrees.
  function allocation(p) {
    const columns = [];
    for (let i = 0; i < 6; i++) {
      const sign = i % 2 === 0 ? -1 : 1;
      const c = Math.cos((i * Math.PI) / 3), s = Math.sin((i * Math.PI) / 3);
      const tilt = sign * p.tilt;
      const axis = [s * Math.sin(tilt), -c * Math.sin(tilt), Math.cos(tilt)];
      const torque = cross([p.arm * c, p.arm * s, 0], axis).map((v, k) => v + ((sign * p.c_t) / p.c_f) * axis[k]);
      columns.push([...axis, ...torque]);
    }
    return columns[0].map((_, row) => columns.map((col) => col[row]));
  }

  const inertiaOf = (p) => [p.jx, p.jy, p.jz];
  const hoverThrust = (p) => (p.mass * p.gravity) / (6 * Math.cos(p.tilt));
  const maxThrust = (p) => 2 * hoverThrust(p);

  function dynamics(p) {
    return { allocation: allocation(p), mass: p.mass, inertia: inertiaOf(p), gravity: p.gravity };
  }

  // x_dot of a rigid body. `wrench` in the body frame, `world` (optional force) in the world frame.
  function rigidBody(x, wrench, mass, inertia, gravity, world) {
    const q = [x[6], x[7], x[8], x[9]], w = [x[10], x[11], x[12]];
    const f = toWorld(q, wrench);
    if (world) for (let i = 0; i < 3; i++) f[i] += world[i];
    const gyro = cross(w, [w[0] * inertia[0], w[1] * inertia[1], w[2] * inertia[2]]);
    const qv = [q[1], q[2], q[3]], turn = cross(qv, w);
    return [
      x[3], x[4], x[5],
      f[0] / mass, f[1] / mass, f[2] / mass - gravity,
      -0.5 * dot(qv, w),
      0.5 * (q[0] * w[0] + turn[0]), 0.5 * (q[0] * w[1] + turn[1]), 0.5 * (q[0] * w[2] + turn[2]),
      (wrench[3] - gyro[0]) / inertia[0], (wrench[4] - gyro[1]) / inertia[1], (wrench[5] - gyro[2]) / inertia[2],
    ];
  }

  function rk4(f, x, dt) {
    const at = (k, h) => x.map((v, i) => v + h * k[i]);
    const k1 = f(x);
    const k2 = f(at(k1, 0.5 * dt));
    const k3 = f(at(k2, 0.5 * dt));
    const k4 = f(at(k3, dt));
    const out = x.map((v, i) => v + (dt / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
    const n = Math.sqrt(out[6] ** 2 + out[7] ** 2 + out[8] ** 2 + out[9] ** 2);
    for (let i = 6; i < 10; i++) out[i] /= n;
    return out;
  }

  // One step of the physics model; `residual` is r(x, u, wExt) or null. Inputs are held.
  function step(dyn, x, u, wExt, residual, dt) {
    const base = matVec(dyn.allocation, u);
    if (dyn.offset) for (let i = 0; i < 6; i++) base[i] += dyn.offset[i];
    if (wExt) for (let i = 0; i < 6; i++) base[i] += wExt[i];
    return rk4((s) => {
      let total = base;
      if (residual) {
        const r = residual(s, u, wExt);
        total = base.map((v, i) => v + r[i]);
      }
      return rigidBody(s, total, dyn.mass, dyn.inertia, dyn.gravity);
    }, x, dt);
  }

  // The simulated truth: true parameters plus the effects of the setup.
  function realDrone(p, effects = {}) {
    const A = allocation(p), inertia = inertiaOf(p);
    const effect = (name) => effects[name] || 0;
    const drone = {
      state: null,
      thrust: null,
      acceleration: null, // x_dot at the start of the last sample
      reset(state) {
        drone.state = [...state];
        drone.thrust = Array(6).fill(hoverThrust(p));
      },
      step(u, wExt = [0, 0, 0, 0, 0, 0]) {
        let target = u;
        if (effect("saturation")) target = u.map((v) => Math.min(Math.max(v, 0), maxThrust(p)));
        const tau = effect("motor_lag");
        const blend = tau ? 1 - Math.exp(-p.dt / tau) : 1;
        drone.thrust = drone.thrust.map((t, i) => t + blend * (target[i] - t));
        const drag = effect("air_drag"), keep = 1 - effect("rotor_friction");
        const rotor = matVec(A, drone.thrust);
        const mass = p.mass + effect("payload");
        const derivative = (x) => {
          const wrench = rotor.map((v, i) => keep * v + wExt[i] - (i < 3 ? 0 : drag * x[10 + i - 3]));
          const world = [effect("wind") - drag * x[3], -drag * x[4], -drag * x[5]];
          return rigidBody(x, wrench, mass, inertia, p.gravity, world);
        };
        drone.acceleration = derivative(drone.state);
        drone.state = rk4(derivative, drone.state, p.dt);
        return drone.state;
      },
    };
    drone.reset([0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
    return drone;
  }

  // Body wrench missing from the physics model `dyn` for one sample of the real drone.
  function missingWrench(dyn, x, derivative, u, wExt) {
    const q = [x[6], x[7], x[8], x[9]], w = [x[10], x[11], x[12]];
    const force = toBody(q, [dyn.mass * derivative[3], dyn.mass * derivative[4], dyn.mass * (derivative[5] + dyn.gravity)]);
    const J = dyn.inertia;
    const gyro = cross(w, [w[0] * J[0], w[1] * J[1], w[2] * J[2]]);
    const total = [...force, J[0] * derivative[10] + gyro[0], J[1] * derivative[11] + gyro[1], J[2] * derivative[12] + gyro[2]];
    const given = matVec(dyn.allocation, u);
    if (dyn.offset) for (let i = 0; i < 6; i++) given[i] += dyn.offset[i];
    return total.map((v, i) => v - given[i] - (wExt ? wExt[i] : 0));
  }

  // --- Autopilot and maneuvers. Axes: x, y, z, roll, pitch, yaw, each [amplitude, Hz, phase].

  function reference(axes, altitude, t) {
    const y = [], dy = [], ddy = [];
    for (const [amp, freq, phase] of axes) {
      const w = 2 * Math.PI * freq, s = Math.sin(w * t + phase), c = Math.cos(w * t + phase);
      y.push(amp * s);
      dy.push(amp * w * c);
      ddy.push(-amp * w * w * s);
    }
    const cr = Math.cos(y[3]), cp = Math.cos(y[4]), cy = Math.cos(y[5]);
    const sr = Math.sin(y[3]), sp = Math.sin(y[4]), sy = Math.sin(y[5]);
    const dr = dy[3], dp = dy[4];
    const rot = [
      [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
      [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
      [-sp, cp * sr, cp * cr],
    ];
    const rates = [[1, 0, -sp], [0, cr, cp * sr], [0, -sr, cp * cr]];
    const dRates = [
      [0, 0, -cp * dp],
      [0, -sr * dr, -sp * sr * dp + cp * cr * dr],
      [0, -cr * dr, -sp * cr * dp - cp * sr * dr],
    ];
    const rate = dy.slice(3), accel = ddy.slice(3);
    const second = matVec(rates, accel);
    return {
      pos: [y[0], y[1], y[2] + altitude],
      vel: dy.slice(0, 3),
      acc: ddy.slice(0, 3),
      rot,
      omega: matVec(rates, rate),
      domega: matVec(dRates, rate).map((v, i) => v + second[i]),
    };
  }

  function initialState(axes, altitude) {
    const ref = reference(axes, altitude, 0);
    return [...ref.pos, ...ref.vel, ...matrixToQuat(ref.rot), ...ref.omega];
  }

  // Feedback linearisation with the thesis gains. It knows the true parameters, not the effects.
  function autopilot(p, [kp, kv, kr, kw] = [20, 20, 20, 20]) {
    const inverse = invert(allocation(p));
    const J = inertiaOf(p);
    return (ref, state) => {
      const q = state.slice(6, 10), w = state.slice(10, 13);
      const rot = quatToMatrix(q);
      const relative = rot[0].map((_, i) => rot[0].map((__, j) => rot[0][i] * ref.rot[0][j] + rot[1][i] * ref.rot[1][j] + rot[2][i] * ref.rot[2][j]));
      const skew = (i, j) => 0.5 * (relative[i][j] - relative[j][i]);
      const attitude = [skew(2, 1), skew(0, 2), skew(1, 0)];
      const acc = [0, 1, 2].map((i) => ref.acc[i] + kp * (ref.pos[i] - state[i]) + kv * (ref.vel[i] - state[3 + i]));
      const forward = matVec(relative, ref.omega), turn = matVec(relative, ref.domega);
      const alpha = [0, 1, 2].map((i) => turn[i] + kr * attitude[i] + kw * (forward[i] - w[i]));
      const force = toBody(q, [p.mass * acc[0], p.mass * acc[1], p.mass * (acc[2] + p.gravity)]);
      const gyro = cross(w, [J[0] * w[0], J[1] * w[1], J[2] * w[2]]);
      const torque = [0, 1, 2].map((i) => J[i] * alpha[i] + gyro[i]);
      return matVec(inverse, [...force, ...torque]);
    };
  }

  // --- Exported models (docs/interfaces.md, section 3).

  // r(x, u, wExt[, voltage]): linear part plus the networks. Without a wrench its inputs are zero.
  function residualFunction(model) {
    const getters = model.inputs.map((name) => {
      if (name === "voltage") return (x, u, f, body, voltage) => voltage;
      const i = Number(name.slice(-1)), group = name.slice(0, -1);
      const table = {
        u: (x, u) => u[i],
        vw: (x) => x[3 + i],
        vb: (x, u, f, body) => body[i],
        w: (x) => x[10 + i],
        f: (x, u, f) => f[i],
        t: (x, u, f) => f[3 + i],
      };
      if (!table[group]) throw new Error("unknown model input " + name);
      return table[group];
    });
    const flat = (W) => ({ rows: W.length, cols: W[0].length, data: Float64Array.from(W.flat()) });
    const nets = model.nets.map((net) => ({
      ...net,
      layers: net.layers.map((l) => ({ W: flat(l.W), b: Float64Array.from(l.b) })),
    }));
    const needsBody = model.inputs.some((n) => n.startsWith("vb"));
    const zeros = [0, 0, 0, 0, 0, 0];
    return (x, u, wExt, voltage = 0) => {
      const body = needsBody ? toBody([x[6], x[7], x[8], x[9]], [x[3], x[4], x[5]]) : null;
      const z = getters.map((get) => get(x, u, wExt || zeros, body, voltage));
      const r = [0, 0, 0, 0, 0, 0];
      if (model.linear) for (let k = 0; k < 6; k++) r[k] = dot(model.linear.A[k], z) + model.linear.b[k];
      for (const net of nets) {
        let h = Float64Array.from(net.inputs, (index, k) => (z[index] - net.mean[k]) / net.std[k]);
        net.layers.forEach(({ W, b }, layer) => {
          const next = new Float64Array(W.rows);
          for (let row = 0, at = 0; row < W.rows; row++) {
            let sum = b[row];
            for (let col = 0; col < W.cols; col++, at++) sum += h[col] * W.data[at];
            next[row] = layer < net.layers.length - 1 && sum < 0 ? 0 : sum;
          }
          h = next;
        });
        net.outputs.forEach((out, j) => (r[out] += net.scale[j] * h[j]));
      }
      return r;
    };
  }

  // The input filter of a model with motor lag: u_model = filter(u), once per sample. It starts
  // from `start`, by default the hover thrust of the hexarotor.
  function lagFilter(p, lag, start) {
    let state = null;
    const blend = lag && lag.tau ? 1 - Math.exp(-p.dt / lag.tau) : 1;
    return (u) => {
      if (blend === 1) return u;
      if (!state) state = start ? [...start] : Array(6).fill(hoverThrust(p));
      state = state.map((v, i) => v + blend * (u[i] - v));
      return state;
    };
  }

  // Momentum observer: MO without a residual, NeMO with it. See observer.py.
  function observer(dyn, residual, dt, gain = 100) {
    const inertia = [dyn.mass, dyn.mass, dyn.mass, ...dyn.inertia];
    let predicted = null;
    return {
      update(x, u) {
        const twist = [x[3], x[4], x[5], x[10], x[11], x[12]];
        if (!predicted) predicted = twist.map((v, i) => inertia[i] * v);
        const error = twist.map((v, i) => gain * (inertia[i] * v - predicted[i]));
        const estimate = [...toBody([x[6], x[7], x[8], x[9]], error), error[3], error[4], error[5]];
        const after = step(dyn, x, u, estimate, residual, dt);
        const next = [after[3], after[4], after[5], after[10], after[11], after[12]];
        predicted = predicted.map((v, i) => v + inertia[i] * (next[i] - twist[i]));
        return estimate;
      },
    };
  }

  // Smooth pushes, as platforms.pulses: items are {start, duration, wrench}.
  function pushAt(items, t) {
    const total = [0, 0, 0, 0, 0, 0];
    for (const { start, duration, wrench } of items) {
      const edge = Math.min(t - start, start + duration - t) / (duration / 4);
      const shape = Math.sin((Math.PI / 2) * Math.min(Math.max(edge, 0), 1)) ** 2;
      for (let i = 0; i < 6; i++) total[i] += shape * wrench[i];
    }
    return total;
  }

  return {
    toWorld, toBody, quatToMatrix, matrixToQuat, invert, believed, allocation, dynamics, rigidBody,
    step, realDrone, missingWrench, reference, initialState, autopilot, residualFunction, lagFilter,
    observer, pushAt, hoverThrust, maxThrust,
  };
})();
if (typeof module !== "undefined") module.exports = Hexa;
