"""Simulation: MuJoCo integrates the rigid body, forces and torques come from Python."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields

import mujoco
import numpy as np

from .controller import Controller
from .params import DroneParams
from .rotations import quat_to_matrix
from .trajectories import reference

_XML = """
<mujoco>
  <option timestep="{dt}" gravity="0 0 -{g}" integrator="Euler"/>
  <worldbody>
    <body name="drone">
      <freejoint/>
      <inertial pos="0 0 0" mass="{m}" diaginertia="{jx} {jy} {jz}"/>
    </body>
  </worldbody>
</mujoco>
"""


@dataclass
class Flight:
    """Log of one flight at 250 Hz. `state` = [pos, vel, quat (wxyz), body-frame omega]."""

    time: np.ndarray
    state: np.ndarray
    command: np.ndarray
    voltage: np.ndarray
    soc: np.ndarray
    thrust: np.ndarray  # true thrust per motor: for plots only, never for training
    # True external wrench, body frame: ground truth for the observers, never given to a model.
    wrench: np.ndarray | None = None

    def save(self, path) -> None:
        arrays = {f.name: getattr(self, f.name) for f in fields(self)}
        np.savez_compressed(path, **{k: v for k, v in arrays.items() if v is not None})

    @classmethod
    def load(cls, path) -> Flight:
        with np.load(path) as data:
            return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})


class Simulator:
    """Same body for both models: only the source of forces and torques changes."""

    def __init__(self, model):
        self.model = model
        p: DroneParams = model.params
        self.params = p
        mass = p.mass + getattr(model, "payload", 0.0)
        self._mj = mujoco.MjModel.from_xml_string(
            _XML.format(dt=p.dt / p.substeps, g=p.gravity, m=mass, jx=p.jx, jy=p.jy, jz=p.jz)
        )
        self._data = mujoco.MjData(self._mj)

    def reset(self, state: np.ndarray, soc: float = 1.0) -> None:
        mujoco.mj_resetData(self._mj, self._data)
        self._data.qpos[:] = np.concatenate([state[0:3], state[6:10]])
        self._data.qvel[:] = np.concatenate([state[3:6], state[10:13]])
        self.model.reset(soc)

    @property
    def state(self) -> np.ndarray:
        q, v = self._data.qpos, self._data.qvel
        return np.concatenate([q[0:3], v[0:3], q[3:7], v[3:6]])

    def step(self, command: np.ndarray) -> None:
        """Advance by one sample, holding the command."""
        d = self._data
        for _ in range(self.params.substeps):
            rot = quat_to_matrix(d.qpos[3:7])
            force, torque = self.model.step(
                command, rot, d.qvel[0:3], d.qvel[3:6], self._mj.opt.timestep
            )
            # Free joint: force in the world frame, torque in the body frame.
            d.qfrc_applied[0:3] = force
            d.qfrc_applied[3:6] = torque
            mujoco.mj_step(self._mj, d)


def initial_state(maneuver="hover", scale: float = 1.0) -> np.ndarray:
    """Level attitude, already on the trajectory."""
    pos, vel, _ = reference(maneuver, 0.0, scale)
    return np.concatenate([pos, vel, [1, 0, 0, 0], np.zeros(3)])


def _run(model, state, soc, steps, policy: Callable) -> Flight:
    sim = Simulator(model)
    sim.reset(state, soc)
    dt = sim.params.dt
    rows = []
    for k in range(steps):
        x = sim.state
        u = np.asarray(policy(k, x), dtype=float)
        rows.append((k * dt, x, u, model.voltage, model.soc, model.thrusts.copy()))
        sim.step(u)
    return Flight(*(np.array(column) for column in zip(*rows, strict=True)))


def fly(
    model,
    maneuver="hover",
    duration: float = 10.0,
    soc: float = 1.0,
    scale: float = 1.0,
    excitation: np.ndarray | None = None,
) -> Flight:
    """Closed-loop flight. `excitation` (N x 4) is added to the controller command."""
    steps = round(duration / model.params.dt)
    controller = Controller(model.params)

    def policy(k, x):
        ref = reference(maneuver, k * model.params.dt, scale)
        u = controller(ref, x[0:3], x[3:6], quat_to_matrix(x[6:10]), x[10:13])
        return u if excitation is None else u + excitation[k]

    return _run(model, initial_state(maneuver, scale), soc, steps, policy)


def replay(model, commands: np.ndarray, state: np.ndarray, soc: float = 1.0) -> Flight:
    """Open-loop flight: apply a recorded command sequence."""
    return _run(model, state, soc, len(commands), lambda k, _: commands[k])
