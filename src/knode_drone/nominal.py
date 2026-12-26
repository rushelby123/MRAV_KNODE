"""Nominal model: what an engineer would write down around hover."""

from __future__ import annotations

import numpy as np

from .params import DroneParams


class NominalModel:
    """Thrust linear in the command. No battery, drag, motor lag or saturation."""

    def __init__(self, params: DroneParams | None = None):
        self.params = params or DroneParams()
        self._mixer = self.params.mixer()
        self.reset()

    def reset(self, soc: float = 1.0) -> None:
        # Charge is accepted only to share the interface: it has no effect.
        self.soc = soc
        self.voltage = self.params.v_ref
        self.thrusts = np.full(4, self.params.hover_thrust)

    def static_thrust(self, command: np.ndarray) -> np.ndarray:
        """Tangent to the true curve at hover on a full battery."""
        p = self.params
        return p.hover_thrust + p.thrust_slope * (np.asarray(command) - p.hover_command)

    def step(self, command, rot, vel, omega, dt):
        """Return world-frame force and body-frame torque (gravity excluded)."""
        self.thrusts = self.static_thrust(command)
        wrench = self._mixer @ self.thrusts
        return rot[:, 2] * wrench[0], wrench[1:]
