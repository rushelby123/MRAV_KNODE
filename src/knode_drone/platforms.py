"""One interface for the two drones: the real one, the believed model, a closed-loop flight."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np

from . import hexarotor
from .controller import Controller
from .hexarotor import Autopilot, HexaParams, RealHexarotor
from .params import DroneParams
from .real import Effects, RealModel
from .rigid import ModelDynamics
from .rotations import quat_to_matrix
from .setup import Setup
from .simulate import Flight, Simulator
from .simulate import initial_state as quadrotor_state
from .trajectories import MANEUVERS as QUADROTOR_MANEUVERS
from .trajectories import reference as quadrotor_reference


def _setup(setup) -> Setup:
    return setup if isinstance(setup, Setup) else Setup.from_dict(setup)


# --- Quadrotor


def believed_quadrotor(params: DroneParams, errors: Mapping[str, float]) -> DroneParams:
    """What the model believes. Thrust goes with `c_f`, reaction torque with `c_t`."""
    e = {k: 1 + errors.get(k, 0.0) for k in ("mass", "inertia", "arm", "c_t", "c_f")}
    return replace(
        params,
        mass=params.mass * e["mass"],
        arm=params.arm * e["arm"],
        jx=params.jx * e["inertia"],
        jy=params.jy * e["inertia"],
        jz=params.jz * e["inertia"],
        # The maximum thrust depends on the rotors, not on the believed weight.
        thrust_to_weight=params.thrust_to_weight * e["c_f"] / e["mass"],
        torque_ratio=params.torque_ratio * e["c_t"] / e["c_f"],
    )


def _quadrotor_dynamics(p: DroneParams) -> ModelDynamics:
    """`NominalModel` as a function: thrust linear in the command, tangent at hover."""
    to_wrench = np.zeros((6, 4))
    to_wrench[2:] = p.mixer()
    at_zero = np.full(4, p.hover_thrust - p.thrust_slope * p.hover_command)
    return ModelDynamics(
        to_wrench * p.thrust_slope, p.mass, p.inertia, p.gravity, offset=to_wrench @ at_zero
    )


class _QuadrotorModel(RealModel):
    """`RealModel` with a strength for each effect. With no effects it equals `NominalModel`."""

    def __init__(self, params: DroneParams, strengths: Mapping[str, float]):
        def strength(name):
            return float(strengths.get(name, 0.0))

        self.quadratic = strength("quadratic_thrust")
        self.friction = strength("rotor_friction")
        self.air_drag = strength("air_drag")
        self.payload = strength("payload")
        self.wind = np.array([strength("wind"), 0.0, 0.0])
        self.w_ext = np.zeros(6)
        lag = strength("motor_lag")
        switches = Effects(
            battery=strength("battery") > 0,
            saturation=strength("saturation") > 0,
            motor_lag=lag > 0,
            drag=False,  # added below, after the rotor friction
        )
        super().__init__(replace(params, motor_tau=lag) if lag else params, switches)

    def thrust_at(self, speed):
        p = self.params
        linear = p.hover_thrust + p.thrust_slope * (speed - p.hover_command)
        return (1 - self.quadratic) * linear + self.quadratic * super().thrust_at(speed)

    def step(self, command, rot, vel, omega, dt):
        force, torque = super().step(command, rot, vel, omega, dt)
        keep = 1 - self.friction
        force = keep * force + rot @ self.w_ext[:3] + self.wind - self.air_drag * vel
        return force, keep * torque + self.w_ext[3:] - self.air_drag * omega


class RealQuadrotor:
    """The MuJoCo simulator behind the same interface as `RealHexarotor`."""

    def __init__(
        self, params: DroneParams | None = None, effects: Mapping[str, float] | None = None
    ):
        self.params = params or DroneParams()
        effects = effects or {}
        self._charge = effects.get("battery") or 1.0
        self._model = _QuadrotorModel(self.params, effects)
        self._simulator = Simulator(self._model)
        self.dt = self.params.dt
        self.reset(quadrotor_state())

    def reset(self, state) -> None:
        self._simulator.reset(np.asarray(state, dtype=float), self._charge)

    @property
    def state(self) -> np.ndarray:
        return self._simulator.state

    @property
    def voltage(self) -> float:
        return self._model.voltage

    @property
    def soc(self) -> float:
        return self._model.soc

    @property
    def thrust(self) -> np.ndarray:
        return self._model.thrusts

    def step(self, u, w_ext=None) -> np.ndarray:
        self._model.w_ext = np.zeros(6) if w_ext is None else np.asarray(w_ext, dtype=float)
        self._simulator.step(np.asarray(u, dtype=float))
        return self.state


class _QuadrotorAutopilot:
    def __init__(self):
        self._controller = Controller()

    def reset(self) -> None:
        self._controller.reset()

    def __call__(self, ref, x):
        return self._controller(ref, x[:3], x[3:6], quat_to_matrix(x[6:10]), x[10:13])


def _random_quadrotor_maneuver(rng):
    """Hover, circle or eight of random size and speed, as in experiments/battery.py."""
    a, f, phase = rng.uniform(0.6, 2.0), rng.uniform(0.1, 0.22), rng.uniform(0, 2 * np.pi)
    climb = (rng.uniform(0, 0.3), rng.uniform(0.1, 0.4), rng.uniform(0, 2 * np.pi))
    return [
        ((0, 0, 0), (0, 0, 0), climb),
        ((a, f, phase + np.pi / 2), (a, f, phase), climb),
        ((a, f, phase), (a / 2, 2 * f, 2 * phase), climb),
    ][rng.integers(3)]


# --- Common interface


def make_real(setup: Setup | Mapping):
    """The real drone: true parameters plus the effects of the setup. The errors do not touch it.

    It has `reset(state)`, `step(u, w_ext) -> state` and `state`, `voltage`, `soc`, `thrust`, `dt`.
    """
    setup = _setup(setup)
    real = RealHexarotor if setup.platform == "hexarotor" else RealQuadrotor
    return real(effects=setup.effects)


def make_model_dynamics(setup: Setup | Mapping) -> ModelDynamics:
    """f(x, u, w_ext, residual) with the believed parameters. The effects do not touch it."""
    setup = _setup(setup)
    if setup.platform == "hexarotor":
        return hexarotor.model_dynamics(hexarotor.believed(HexaParams(), setup.errors))
    return _quadrotor_dynamics(believed_quadrotor(DroneParams(), setup.errors))


def make_autopilot(setup: Setup | Mapping):
    """Call it with (reference, state). It knows the true parameters, not the effects."""
    return Autopilot() if _setup(setup).platform == "hexarotor" else _QuadrotorAutopilot()


def pulses(*items) -> Callable[[float], np.ndarray]:
    """Smooth pushes: each item is (start [s], duration [s], body wrench [N, N m]).

    Each rises and falls over a quarter of its duration, with a flat top in between.
    """

    def profile(t: float) -> np.ndarray:
        total = np.zeros(6)
        for start, duration, wrench in items:
            edge = min(t - start, start + duration - t) / (duration / 4)
            total += np.sin(np.pi / 2 * np.clip(edge, 0, 1)) ** 2 * np.asarray(wrench, dtype=float)
        return total

    return profile


def _excitation(rng, steps, dt, collective, single, motors):
    """Sum of sines on the commands, so that they are not only what the autopilot would do."""
    t = np.arange(steps) * dt

    def waves(amplitude, n=4):
        f, p = rng.uniform(0.3, 4, n), rng.uniform(0, 2 * np.pi, n)
        return amplitude / np.sqrt(n / 2) * np.sin(2 * np.pi * np.outer(t, f) + p).sum(1)

    return waves(collective)[:, None] + np.stack([waves(single) for _ in range(motors)], 1)


def fly_setup(
    setup: Setup | Mapping,
    maneuver="hover",
    seconds: float = 10.0,
    seed: int = 0,
    *,
    wrench=None,
    excitation: float = 0.0,
) -> Flight:
    """The real drone flown by the autopilot.

    `maneuver` is a name, "random" (drawn from `seed`) or explicit axes. `wrench` is the external
    wrench on the real drone, body frame: a function of time, see `pulses`, or an (N, 6) array. No
    model is told about it: it is stored in the flight as ground truth. `excitation` scales a random
    disturbance of the commands, also drawn from `seed`: 1 is the strength of battery.py.
    """
    setup = _setup(setup)
    real, autopilot = make_real(setup), make_autopilot(setup)
    rng = np.random.default_rng(seed)
    hexa = setup.platform == "hexarotor"
    if hexa:
        reference, known = hexarotor.reference, hexarotor.MANEUVERS
        start, draw = hexarotor.initial_state, hexarotor.random_maneuver
        shake, motors = (0.6, 0.02), 6  # N; differences between rotors make large torques
    else:
        reference, known = quadrotor_reference, QUADROTOR_MANEUVERS
        start, draw = quadrotor_state, _random_quadrotor_maneuver
        shake, motors = (0.05, 0.01), 4
    if maneuver == "random":
        maneuver = draw(rng)
    elif isinstance(maneuver, str) and maneuver not in known:
        raise ValueError(f"unknown maneuver {maneuver!r}")

    steps = round(seconds / real.dt)
    time = np.arange(steps) * real.dt
    extra = excitation * _excitation(rng, steps, real.dt, *shake, motors)
    if wrench is None:
        push = np.zeros((steps, 6))
    else:
        push = (
            np.array([wrench(t) for t in time]) if callable(wrench) else np.asarray(wrench, float)
        )
    if push.shape != (steps, 6):
        raise ValueError(f"the wrench must have shape ({steps}, 6), not {push.shape}")

    real.reset(start(maneuver))
    rows = []
    for k in range(steps):
        x = np.array(real.state)
        u = autopilot(reference(maneuver, time[k]), x) + extra[k]
        rows.append((x, u, real.voltage, real.soc, np.array(real.thrust)))
        real.step(u, push[k])
    state, command, voltage, soc, thrust = (np.array(c) for c in zip(*rows, strict=True))
    return Flight(time, state, command, voltage, soc, thrust, push)
