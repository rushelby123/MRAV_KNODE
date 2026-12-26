"""The hexarotor of the thesis: six tilted rotors, thrusts as input, fully actuated."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from knode.integrators import rk4_step

from .rigid import ModelDynamics, matrix_to_quat, normalize, rigid_body, to_body
from .rotations import quat_to_matrix
from .trajectories import ALTITUDE
from .trajectories import MANEUVERS as POSITIONS


@dataclass(frozen=True)
class HexaParams:
    """True parameters of the thesis. The torque of a rotor is `c_t / c_f` times its thrust."""

    mass: float = 2.81  # kg
    gravity: float = 9.81  # m/s^2
    jx: float = 0.115  # kg m^2
    jy: float = 0.114
    jz: float = 0.194
    tilt: float = 0.3490658  # rad
    arm: float = 0.38998  # m
    c_t: float = 0.0203
    c_f: float = 0.001175
    dt: float = 0.004  # s

    @property
    def inertia(self) -> np.ndarray:
        return np.array([self.jx, self.jy, self.jz])

    @property
    def hover_thrust(self) -> float:
        """Thrust of each rotor in level hover [N]."""
        return self.mass * self.gravity / (6 * math.cos(self.tilt))

    @property
    def max_thrust(self) -> float:
        """Upper limit when the saturation is on [N]."""
        return 2 * self.hover_thrust


def believed(params: HexaParams, errors: Mapping[str, float]) -> HexaParams:
    """What the model believes: every parameter times (1 + error)."""
    scale = {k: 1 + errors.get(k, 0.0) for k in ("mass", "tilt", "arm", "c_t", "c_f")}
    scale |= {k: 1 + errors.get("inertia", 0.0) for k in ("jx", "jy", "jz")}
    return replace(params, **{k: getattr(params, k) * s for k, s in scale.items()})


def allocation(params: HexaParams) -> np.ndarray:
    """6x6 matrix: rotor thrusts -> body wrench. Rotor i sits at i * 60 degrees."""
    columns = []
    for i in range(6):
        sign = -1 if i % 2 == 0 else 1  # tilt and spin alternate
        c, s = math.cos(i * math.pi / 3), math.sin(i * math.pi / 3)
        tilt = sign * params.tilt
        axis = np.array([s * math.sin(tilt), -c * math.sin(tilt), math.cos(tilt)])
        lever = params.arm * np.array([c, s, 0.0])
        torque = np.cross(lever, axis) + sign * params.c_t / params.c_f * axis
        columns.append(np.concatenate([axis, torque]))
    return np.array(columns).T


def model_dynamics(params: HexaParams) -> ModelDynamics:
    return ModelDynamics(allocation(params), params.mass, params.inertia, params.gravity)


class RealHexarotor:
    """Simulated truth. `effects` maps the names of docs/interfaces.md to their strengths.

    With no effects it is `model_dynamics(params)`. The thrusts reached at the start of a sample are
    held for the whole sample, also with the motor lag; the wrench and the wind are held too.
    """

    voltage, soc = 0.0, 1.0  # no battery on this platform

    def __init__(
        self, params: HexaParams | None = None, effects: Mapping[str, float] | None = None
    ):
        self.params = p = params or HexaParams()
        self.effects = dict(effects or {})
        self.allocation = allocation(p)
        self.dt = p.dt
        self.reset(np.array([0, 0, ALTITUDE, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=float))

    def _effect(self, name):
        return self.effects.get(name, 0.0)

    def reset(self, state) -> None:
        """Place the drone. The rotors start at the hover thrust."""
        self.state = np.array(state, dtype=float)
        self.thrust = np.full(6, self.params.hover_thrust)

    def derivative(self, x, thrust, w_ext):
        """x_dot for the thrusts really produced. Air drag acts on the WORLD velocity."""
        drag = self._effect("air_drag")
        wrench = (1 - self._effect("rotor_friction")) * (self.allocation @ thrust) + w_ext
        wrench = wrench - np.concatenate([np.zeros(3), drag * x[10:13]])
        world = np.array([self._effect("wind"), 0.0, 0.0]) - drag * x[3:6]
        mass = self.params.mass + self._effect("payload")
        return rigid_body(x, wrench, mass, self.params.inertia, self.params.gravity, world)

    def step(self, u, w_ext=None) -> np.ndarray:
        """Advance by one sample holding the inputs, return the new state."""
        target = np.asarray(u, dtype=float)
        if self._effect("saturation"):
            target = np.clip(target, 0.0, self.params.max_thrust)
        tau = self._effect("motor_lag")
        blend = 1 - math.exp(-self.dt / tau) if tau else 1.0
        self.thrust = self.thrust + blend * (target - self.thrust)
        w_ext = np.zeros(6) if w_ext is None else np.asarray(w_ext, dtype=float)
        step = rk4_step(lambda s: self.derivative(s, self.thrust, w_ext), self.state, self.dt)
        self.state = normalize(step)
        return self.state


# --- Maneuvers. Six axes (x, y, z, roll, pitch, yaw), each: amplitude, frequency [Hz], phase.

LEAN = 0.8  # share of the lateral acceleration obtained by tilting the body


def lean(position, yaw=(0.0, 0.0, 0.0), gravity: float = 9.81):
    """Add an attitude that leans into the acceleration of `position`.

    A level hexarotor can only push about 5 N sideways within the thrust limits.
    """

    def tilt(axis, sign):
        amplitude, frequency, phase = axis
        return (
            sign * LEAN * amplitude * (2 * math.pi * frequency) ** 2 / gravity,
            frequency,
            phase,
        )

    x, y, z = position
    return (x, y, z, tilt(y, 1), tilt(x, -1), yaw)


MANEUVERS = {name: lean(axes) for name, axes in POSITIONS.items()}
MANEUVERS["eight"] = lean(POSITIONS["eight"], yaw=(0.3, 0.15, 0.0))
# Same path as the quadrotor with half the climb: it stays inside the thrust limits.
_X, _Y, (_CLIMB, *_REST) = POSITIONS["aggressive"]
MANEUVERS["aggressive"] = lean((_X, _Y, (_CLIMB / 2, *_REST)))


def random_maneuver(rng: np.random.Generator):
    """For training flights: every axis moves, inside the thrust limits."""

    def wave(low, high, f_low=0.08, f_high=0.22):
        return (rng.uniform(low, high), rng.uniform(f_low, f_high), rng.uniform(0, 2 * math.pi))

    position = (wave(0.3, 1.8), wave(0.3, 1.8), wave(0.1, 0.5))
    return lean(position, yaw=wave(0.0, 0.5))


def reference(maneuver, t: float) -> dict:
    """Position, attitude and their exact derivatives. `omega`, `domega` are in the body frame."""
    axes = MANEUVERS[maneuver] if isinstance(maneuver, str) else maneuver
    amp, freq, phase = np.array(axes, dtype=float).T
    w = 2 * np.pi * freq
    s, c = np.sin(w * t + phase), np.cos(w * t + phase)
    y, dy, ddy = amp * s, amp * w * c, -amp * w**2 * s
    (cr, cp, cy), (sr, sp, sy) = np.cos(y[3:]), np.sin(y[3:])
    dr, dp, _ = dy[3:]
    rot = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )
    # Body rates = rates @ [roll', pitch', yaw'].
    rates = np.array([[1, 0, -sp], [0, cr, cp * sr], [0, -sr, cp * cr]])
    d_rates = np.array(
        [
            [0, 0, -cp * dp],
            [0, -sr * dr, -sp * sr * dp + cp * cr * dr],
            [0, -cr * dr, -sp * cr * dp - cp * sr * dr],
        ]
    )
    return {
        "pos": y[:3] + np.array([0, 0, ALTITUDE]),
        "vel": dy[:3],
        "acc": ddy[:3],
        "rot": rot,
        "omega": rates @ dy[3:],
        "domega": d_rates @ dy[3:] + rates @ ddy[3:],
    }


def initial_state(maneuver) -> np.ndarray:
    """On the reference, with its attitude and velocity."""
    ref = reference(maneuver, 0.0)
    return np.concatenate(
        [ref["pos"], ref["vel"], matrix_to_quat(ref["rot"][None])[0], ref["omega"]]
    )


class Autopilot:
    """Feedback linearisation with the gains of the thesis: six thrusts give any wrench.

    It knows the true parameters and none of the effects.
    """

    def __init__(self, params: HexaParams | None = None, kp=20.0, kv=20.0, kr=20.0, kw=20.0):
        self.params = params or HexaParams()
        self.gains = (kp, kv, kr, kw)
        self._inverse = np.linalg.inv(allocation(self.params))

    def reset(self) -> None:
        """Nothing to forget: there is no integral."""

    def __call__(self, ref: dict, state: np.ndarray) -> np.ndarray:
        p, (kp, kv, kr, kw) = self.params, self.gains
        q, w = state[6:10], state[10:13]
        rot = quat_to_matrix(q)
        relative = rot.T @ ref["rot"]
        skew = 0.5 * (relative - relative.T)
        attitude = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
        acc = ref["acc"] + kp * (ref["pos"] - state[:3]) + kv * (ref["vel"] - state[3:6])
        alpha = relative @ ref["domega"] + kr * attitude + kw * (relative @ ref["omega"] - w)
        force = to_body(q, p.mass * (acc + np.array([0, 0, p.gravity])))
        torque = p.inertia * alpha + np.cross(w, p.inertia * w)
        return self._inverse @ np.concatenate([force, torque])
