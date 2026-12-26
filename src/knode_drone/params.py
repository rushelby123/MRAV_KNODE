"""Physical parameters of the quadrotor: single source, also exported to JSON for the web page."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class DroneParams:
    # rigid body
    mass: float = 1.0  # kg
    gravity: float = 9.81  # m/s^2
    arm: float = 0.17  # m, center of mass to motor
    jx: float = 0.0082  # kg m^2
    jy: float = 0.0082
    jz: float = 0.0149
    # propulsion
    thrust_to_weight: float = 2.5  # on a full battery
    torque_ratio: float = 0.016  # m, reaction torque / thrust
    motor_tau: float = 0.03  # s
    # air drag (linear)
    drag_lin: float = 0.25  # N s/m
    drag_ang: float = 0.002  # N m s
    # battery
    cells: int = 4
    capacity_ah: float = 1.5
    resistance: float = 0.03  # ohm, whole pack
    hover_power: float = 150.0  # electrical W, hovering on a full battery
    # timing
    dt: float = 0.004  # s, commands and logs at 250 Hz
    substeps: int = 4  # physics steps per sample

    @property
    def inertia(self) -> np.ndarray:
        return np.array([self.jx, self.jy, self.jz])

    @property
    def hover_thrust(self) -> float:
        """Thrust per motor in hover [N]."""
        return self.mass * self.gravity / 4

    @property
    def max_thrust(self) -> float:
        """Thrust per motor at full command, on a full battery [N]."""
        return self.hover_thrust * self.thrust_to_weight

    @property
    def hover_command(self) -> float:
        """Hover command on a full battery: thrust = max_thrust * u^2."""
        return math.sqrt(1 / self.thrust_to_weight)

    @property
    def thrust_slope(self) -> float:
        """Derivative of thrust with respect to command, at hover [N]."""
        return 2 * self.max_thrust * self.hover_command

    @property
    def v_ref(self) -> float:
        """Voltage of a full battery under the hover load [V]."""
        return self.loaded_voltage(1.0, self.hover_power)

    def open_circuit_voltage(self, soc: float) -> float:
        """Simplified LiPo curve: 4.2 V per cell when full, steep drop near empty."""
        return self.cells * (3.4 + 0.55 * soc + 0.25 * soc**3 - 0.3 * math.exp(-20 * soc))

    def loaded_voltage(self, soc: float, power: float) -> float:
        """Terminal voltage: closed-form solution of V = Voc - R * P / V."""
        voc = self.open_circuit_voltage(soc)
        return (voc + math.sqrt(max(voc**2 - 4 * self.resistance * power, 0.0))) / 2

    def mixer(self) -> np.ndarray:
        """4x4 matrix: motor thrusts -> [total thrust, tau_x, tau_y, tau_z].

        X configuration: 0 front right, 1 rear left,
        2 front left, 3 rear right.
        """
        d = self.arm / math.sqrt(2)
        x = np.array([d, -d, d, -d])
        y = np.array([-d, d, d, -d])
        spin = np.array([-1.0, -1.0, 1.0, 1.0])
        return np.stack([np.ones(4), y, -x, spin * self.torque_ratio])

    def to_dict(self) -> dict:
        derived = ("hover_thrust", "max_thrust", "hover_command", "thrust_slope", "v_ref")
        return (
            asdict(self) | {k: getattr(self, k) for k in derived} | {"mixer": self.mixer().tolist()}
        )
