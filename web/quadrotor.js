// The quadrotor with a battery in JavaScript: the same equations as src/knode_drone/platforms.py
// (believed parameters, effect strengths, push), built on web/physics.js. The real drone is
// integrated as MuJoCo does it in Python (semi-implicit Euler, 4 steps per sample); predictions and
// the observer use the RK4 rigid body of hexarotor.js. tests/test_web_quadrotor.py compares them.
const Quad = (() => {
  const P = typeof Physics !== "undefined" ? Physics : require("./physics.js");
  const H = typeof Hexa !== "undefined" ? Hexa : require("./hexarotor.js");
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const inertiaOf = (p) => [p.jx, p.jy, p.jz];
  const trim = (p) => Array(4).fill(p.hover_command);

  // What the model believes: thrust goes with c_f, reaction torque with c_t (believed_quadrotor).
  function believed(p, errors = {}) {
    const f = (name) => 1 + (errors[name] || 0);
    const out = {
      ...p,
      mass: p.mass * f("mass"),
      arm: p.arm * f("arm"),
      jx: p.jx * f("inertia"),
      jy: p.jy * f("inertia"),
      jz: p.jz * f("inertia"),
      thrust_to_weight: (p.thrust_to_weight * f("c_f")) / f("mass"),
      torque_ratio: (p.torque_ratio * f("c_t")) / f("c_f"),
    };
    out.hover_thrust = (out.mass * out.gravity) / 4;
    out.max_thrust = out.hover_thrust * out.thrust_to_weight;
    out.hover_command = Math.sqrt(1 / out.thrust_to_weight);
    out.thrust_slope = 2 * out.max_thrust * out.hover_command;
    const d = out.arm / Math.SQRT2;
    out.mixer = [
      [1, 1, 1, 1],
      [-d, d, d, -d],
      [-d, d, -d, d],
      [-1, -1, 1, 1].map((s) => s * out.torque_ratio),
    ];
    return out;
  }

  // Thrust linear in the command, tangent at hover: wrench = allocation u + offset.
  function dynamics(p) {
    const toWrench = [[0, 0, 0, 0], [0, 0, 0, 0], ...p.mixer];
    const atZero = p.hover_thrust - p.thrust_slope * p.hover_command;
    return {
      allocation: toWrench.map((row) => row.map((v) => v * p.thrust_slope)),
      offset: toWrench.map((row) => row.reduce((s, v) => s + v * atZero, 0)),
      mass: p.mass,
      inertia: inertiaOf(p),
      gravity: p.gravity,
    };
  }

  // The simulated truth: true parameters plus the effects of the setup.
  function realDrone(p, effects = {}) {
    const strength = (name) => effects[name] || 0;
    const quadratic = strength("quadratic_thrust"), keep = 1 - strength("rotor_friction");
    const drag = strength("air_drag"), wind = [strength("wind"), 0, 0];
    const lag = strength("motor_lag"), battery = strength("battery"), saturation = strength("saturation");
    const params = { ...p, mass: p.mass + strength("payload"), motor_tau: lag || p.motor_tau };

    class Model extends P.RealModel {
      reset(soc = 1) {
        super.reset(soc);
        if (!battery) this.voltage = this.p.v_ref;
        this.wExt = [0, 0, 0, 0, 0, 0];
        this.first = null;
      }
      thrustAt(speed) {
        const q = this.p;
        const linear = q.hover_thrust + q.thrust_slope * (speed - q.hover_command);
        return (1 - quadratic) * linear + quadratic * q.max_thrust * speed * Math.abs(speed);
      }
      targetSpeed(command) {
        return command.map((u) => ((saturation ? Math.min(Math.max(u, 0), 1) : u) * this.voltage) / this.p.v_ref);
      }
      step(command, rot, vel, omega, dt) {
        const q = this.p;
        const blend = lag ? 1 - Math.exp(-dt / q.motor_tau) : 1;
        const target = this.targetSpeed(command);
        this.speeds = this.speeds.map((w, i) => w + blend * (target[i] - w));
        this.thrusts = this.speeds.map((w) => this.thrustAt(w));
        if (battery) {
          const power = this.power();
          this.voltage = P.loadedVoltage(q, this.soc, power);
          this.soc = Math.max(this.soc - (((power / this.voltage) * dt) / (3600 * q.capacity_ah)) * this.drainRate, 0);
        }
        const w = q.mixer.map((row) => row.reduce((s, v, i) => s + v * this.thrusts[i], 0));
        const e = this.wExt;
        const force = rot.map((row, i) => keep * row[2] * w[0] + row[0] * e[0] + row[1] * e[1] + row[2] * e[2] + wind[i] - drag * vel[i]);
        const torque = [0, 1, 2].map((i) => keep * w[i + 1] + e[3 + i] - drag * omega[i]);
        if (!this.first) this.first = { force, torque, omega: [...omega] };
        return [force, torque];
      }
    }

    const model = new Model(params);
    const sim = new P.Simulator(model);
    const read = () => [...sim.pos, ...sim.vel, ...sim.quat, ...sim.omega];
    const drone = {
      state: null,
      acceleration: null, // x_dot at the start of the last sample (quaternion part left at zero)
      get thrust() { return model.thrusts; },
      get speeds() { return model.speeds; },
      get voltage() { return model.voltage; },
      get soc() { return model.soc; },
      get power() { return model.power(); },
      // A time-lapse of the discharge alone: 1 is real time.
      set drainRate(value) { model.drainRate = value; },
      reset(state) {
        sim.reset({ pos: state.slice(0, 3), vel: state.slice(3, 6) }, battery || 1);
        drone.state = read();
      },
      step(u, wExt = [0, 0, 0, 0, 0, 0]) {
        model.wExt = wExt;
        model.first = null;
        const before = drone.state;
        sim.step(u);
        const { force, torque, omega } = model.first;
        const J = inertiaOf(params), gyro = cross(omega, omega.map((w, i) => w * J[i]));
        drone.acceleration = [
          ...before.slice(3, 6),
          ...force.map((f, i) => f / params.mass - (i === 2 ? params.gravity : 0)),
          0, 0, 0, 0,
          ...torque.map((t, i) => (t - gyro[i]) / J[i]),
        ];
        drone.state = read();
        return drone.state;
      },
    };
    drone.reset([0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
    return drone;
  }

  // The PID autopilot of controller.py. It knows the true parameters, not the effects.
  function autopilot(p, gains) {
    const controller = new P.Controller(p, gains);
    return (ref, x) =>
      controller.command(ref, {
        pos: x.slice(0, 3),
        vel: x.slice(3, 6),
        rot: H.quatToMatrix(x.slice(6, 10)),
        omega: x.slice(10, 13),
        inertia: inertiaOf(p),
      });
  }

  const reference = (axes, altitude, t) => P.reference(axes, altitude, t);
  function initialState(axes, altitude) {
    const ref = reference(axes, altitude, 0);
    return [...ref.pos, ...ref.vel, 1, 0, 0, 0, 0, 0, 0];
  }

  // Level and at rest, all motors at the same settled command: the vertical force that the physics
  // model misses, and what is left of it after the learned residual r(x, u, wExt, voltage).
  function hoverSweep(p, setup, soc, residual, offsets) {
    const effects = setup.effects || {};
    const dyn = dynamics(believed(p, setup.errors));
    const mass = p.mass + (effects.payload || 0), keep = 1 - (effects.rotor_friction || 0);
    const q = effects.quadratic_thrust || 0;
    const x = [0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
    return offsets.map((offset) => {
      const command = p.hover_command + offset;
      const applied = effects.saturation ? Math.min(Math.max(command, 0), 1) : command;
      let voltage = p.v_ref, speed = applied;
      for (let i = 0; effects.battery && i < 30; i++) {
        const power = p.hover_power * Math.abs(speed / p.hover_command) ** 3;
        voltage = (voltage + P.loadedVoltage(p, soc, power)) / 2;
        speed = (applied * voltage) / p.v_ref;
      }
      const linear = p.hover_thrust + p.thrust_slope * (speed - p.hover_command);
      const thrust = 4 * ((1 - q) * linear + q * p.max_thrust * speed * Math.abs(speed));
      const derivative = Array(13).fill(0);
      derivative[5] = (keep * thrust) / mass - p.gravity;
      const u = Array(4).fill(command);
      const missing = H.missingWrench(dyn, x, derivative, u, null)[2];
      return {
        offset,
        physics: Math.abs(missing),
        learned: residual ? Math.abs(missing - residual(x, u, null, voltage)[2]) : null,
      };
    });
  }

  return { believed, dynamics, realDrone, autopilot, reference, initialState, hoverSweep, trim };
})();
if (typeof module !== "undefined") module.exports = Quad;
