// Same physics as src/knode_drone, same parameters (exported to JSON by web/build.py).
// tests/test_web_physics.py compares the two implementations step by step.
const Physics = (() => {
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const norm = (a) => Math.sqrt(dot(a, a));
  const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
  const matVec = (m, v) => m.map((row) => dot(row, v));

  function quatToMatrix([w, x, y, z]) {
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ];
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

  function openCircuitVoltage(p, soc) {
    return p.cells * (3.4 + 0.55 * soc + 0.25 * soc ** 3 - 0.3 * Math.exp(-20 * soc));
  }

  function loadedVoltage(p, soc, power) {
    const voc = openCircuitVoltage(p, soc);
    return (voc + Math.sqrt(Math.max(voc ** 2 - 4 * p.resistance * power, 0))) / 2;
  }

  class NominalModel {
    constructor(params) {
      this.p = params;
      this.reset();
    }
    reset(soc = 1) {
      this.soc = soc;
      this.voltage = this.p.v_ref;
      this.thrusts = Array(4).fill(this.p.hover_thrust);
    }
    staticThrust(command) {
      const p = this.p;
      return command.map((u) => p.hover_thrust + p.thrust_slope * (u - p.hover_command));
    }
    step(command, rot, vel, omega, dt) {
      this.thrusts = this.staticThrust(command);
      const w = matVec(this.p.mixer, this.thrusts);
      return [rot.map((row) => row[2] * w[0]), w.slice(1)];
    }
  }

  class RealModel {
    // drainRate speeds up the discharge only: it is a time-lapse for the page, 1 = real time.
    constructor(params, drainRate = 1) {
      this.p = params;
      this.drainRate = drainRate;
      this.reset();
    }
    reset(soc = 1) {
      const p = this.p;
      this.soc = soc;
      this.speeds = Array(4).fill(p.hover_command);
      this.voltage = loadedVoltage(p, soc, p.hover_power);
      this.thrusts = this.speeds.map((w) => p.max_thrust * w * w);
    }
    power() {
      const p = this.p;
      const cubes = this.speeds.map((w) => Math.abs(w / p.hover_command) ** 3);
      return (p.hover_power / 4) * cubes.reduce((s, v) => s + v, 0);
    }
    targetSpeed(command) {
      return command.map((u) => (clip(u, 0, 1) * this.voltage) / this.p.v_ref);
    }
    staticThrust(command) {
      return this.targetSpeed(command).map((w) => this.p.max_thrust * w * Math.abs(w));
    }
    step(command, rot, vel, omega, dt) {
      const p = this.p;
      const blend = 1 - Math.exp(-dt / p.motor_tau);
      const target = this.targetSpeed(command);
      this.speeds = this.speeds.map((w, i) => w + blend * (target[i] - w));
      this.thrusts = this.speeds.map((w) => p.max_thrust * w * Math.abs(w));
      const power = this.power();
      this.voltage = loadedVoltage(p, this.soc, power);
      const used = ((power / this.voltage) * dt) / (3600 * p.capacity_ah);
      this.soc = Math.max(this.soc - used * this.drainRate, 0);
      const w = matVec(p.mixer, this.thrusts);
      return [
        rot.map((row, i) => row[2] * w[0] - p.drag_lin * vel[i]),
        w.slice(1).map((t, i) => t - p.drag_ang * omega[i]),
      ];
    }
  }

  // Physics model plus the trained network. It reads the voltage measured on the real drone.
  // The network corrects body-frame accelerations, returned here as an equivalent wrench.
  class HybridModel extends NominalModel {
    constructor(params, network) {
      super(params);
      this.net = network;
    }
    residual(state, command) {
      const { weights: w, branches } = this.net;
      const scaled = (v, key) => v.map((a, i) => (a - w[key + "_mean"][i]) / w[key + "_std"][i]);
      const x = scaled(state, "x");
      const shared = [...scaled(command, "u"), ...scaled([this.voltage], "z")];
      const out = Array(state.length).fill(0);
      branches.forEach((b, k) => {
        let h = [...b.states.map((i) => x[i]), ...shared];
        for (let layer = 0; w[`nets.${k}.${layer}.weight`]; layer += 2) {
          if (layer) h = h.map((v) => Math.max(v, 0));
          const bias = w[`nets.${k}.${layer}.bias`];
          h = matVec(w[`nets.${k}.${layer}.weight`], h).map((v, i) => v + bias[i]);
        }
        b.corrects.forEach((i, j) => (out[i] = h[j] * w.residual_std[i]));
      });
      return out;
    }
    // Total thrust the model expects for a command, given the motion of the drone.
    predictedThrust(command, sim) {
      const extra = this.residual(learningState(sim), command);
      return this.staticThrust(command).reduce((s, v) => s + v, 0) + this.p.mass * extra[5];
    }
    step(command, rot, vel, omega, dt) {
      const [force, torque] = super.step(command, rot, vel, omega, dt);
      const p = this.p;
      const body = [0, 1, 2].map((j) => rot.reduce((s, row, i) => s + row[j] * vel[i], 0));
      const extra = this.residual([0, 0, 0, ...body, 0, 0, 0, 0, ...omega], command);
      const lift = matVec(rot, extra.slice(3, 6));
      const inertia = [p.jx, p.jy, p.jz];
      return [
        force.map((f, i) => f + p.mass * lift[i]),
        torque.map((t, i) => t + inertia[i] * extra[10 + i]),
      ];
    }
  }

  function learningState(sim) {
    const rot = sim.rot;
    const body = [0, 1, 2].map((j) => rot.reduce((s, row, i) => s + row[j] * sim.vel[i], 0));
    return [...sim.pos, ...body, ...sim.quat, ...sim.omega];
  }

  // Semi-implicit Euler on a free rigid body, as MuJoCo does.
  class Simulator {
    constructor(model) {
      this.model = model;
      this.p = model.p;
      this.inertia = [this.p.jx, this.p.jy, this.p.jz];
    }
    reset(state, soc = 1) {
      this.pos = [...state.pos];
      this.vel = [...state.vel];
      this.quat = [1, 0, 0, 0];
      this.omega = [0, 0, 0];
      this.model.reset(soc);
    }
    get rot() {
      return quatToMatrix(this.quat);
    }
    step(command) {
      const { p, inertia } = this;
      const h = p.dt / p.substeps;
      for (let k = 0; k < p.substeps; k++) {
        const [force, torque] = this.model.step(command, this.rot, this.vel, this.omega, h);
        const gyro = cross(this.omega, this.omega.map((w, i) => w * inertia[i]));
        this.vel = this.vel.map((v, i) => v + h * (force[i] / p.mass - (i === 2 ? p.gravity : 0)));
        this.omega = this.omega.map((w, i) => w + (h * (torque[i] - gyro[i])) / inertia[i]);
        this.pos = this.pos.map((x, i) => x + h * this.vel[i]);
        const rate = norm(this.omega);
        const s = rate > 1e-12 ? Math.sin((rate * h) / 2) / rate : h / 2;
        const [bw, bx, by, bz] = [Math.cos((rate * h) / 2), ...this.omega.map((w) => w * s)];
        const [aw, ax, ay, az] = this.quat;
        const q = [
          aw * bw - ax * bx - ay * by - az * bz,
          aw * bx + ax * bw + ay * bz - az * by,
          aw * by - ax * bz + ay * bw + az * bx,
          aw * bz + ax * by - ay * bx + az * bw,
        ];
        const n = norm(q);
        this.quat = q.map((v) => v / n);
      }
    }
  }

  function reference(axes, altitude, t) {
    const pos = [0, 0, altitude], vel = [0, 0, 0], acc = [0, 0, 0];
    axes.forEach(([amp, freq, phase], i) => {
      const w = 2 * Math.PI * freq;
      pos[i] += amp * Math.sin(w * t + phase);
      vel[i] = amp * w * Math.cos(w * t + phase);
      acc[i] = -amp * w * w * Math.sin(w * t + phase);
    });
    return { pos, vel, acc };
  }

  class Controller {
    constructor(params, gains) {
      this.p = params;
      this.g = gains;
      this.unmix = invert(params.mixer);
      this.integral = [0, 0, 0];
    }
    command(ref, sim) {
      const { p, g } = this;
      const rot = sim.rot;
      const err = ref.pos.map((r, i) => r - sim.pos[i]);
      const lim = g.integral_limit;
      this.integral = this.integral.map((v, i) => clip(v + err[i] * p.dt, -lim, lim));
      const force = err.map(
        (e, i) =>
          p.mass *
          (ref.acc[i] + g.kp * e + g.kd * (ref.vel[i] - sim.vel[i]) + g.ki * this.integral[i] +
            (i === 2 ? p.gravity : 0)),
      );
      const weight = p.mass * p.gravity;
      force[2] = clip(force[2], 0.3 * weight, g.max_load * weight);
      const lateral = Math.max(Math.hypot(force[0], force[1]), 1e-9);
      const shrink = Math.min(1, (force[2] * Math.tan(g.max_tilt)) / lateral);
      force[0] *= shrink;
      force[1] *= shrink;

      const len = norm(force);
      const z = force.map((f) => f / len);
      let y = cross(z, [1, 0, 0]);
      const ny = norm(y);
      y = y.map((v) => v / ny);
      const des = [cross(y, z), y, z]; // columns of the desired rotation
      const col = (j) => rot.map((row) => row[j]);
      const skew = (i, j) => 0.5 * (dot(des[i], col(j)) - dot(des[j], col(i)));
      const attErr = [skew(2, 1), skew(0, 2), skew(1, 0)];
      const bound = [g.max_torque, g.max_torque, g.max_torque_yaw];
      const torque = attErr.map((e, i) =>
        clip(sim.inertia[i] * (-g.k_att * e - g.k_rate * sim.omega[i]), -bound[i], bound[i]),
      );
      const thrusts = matVec(this.unmix, [dot(force, col(2)), ...torque]);
      return thrusts.map((t) => p.hover_command + (t - p.hover_thrust) / p.thrust_slope);
    }
  }

  return { NominalModel, RealModel, HybridModel, Simulator, Controller, reference, quatToMatrix, loadedVoltage };
})();
if (typeof module !== "undefined") module.exports = Physics;
