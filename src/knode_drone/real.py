"""The "real" drone: simulated truth, with the effects the nominal model ignores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import DroneParams


@dataclass(frozen=True)
class Effects:
    """One switch per effect. The quadratic thrust curve is always active."""

    battery: bool = True
    saturation: bool = True
    motor_lag: bool = True
    drag: bool = True

    @classmethod
    def none(cls) -> Effects:
        return cls(False, False, False, False)


class RealModel:
    """Internal state: normalized rotor speeds (1 = maximum on a full battery), charge, voltage."""

    def __init__(self, params: DroneParams | None = None, effects: Effects | None = None):
        self.params = params or DroneParams()
        self.effects = effects or Effects()
        self._mixer = self.params.mixer()
        self.reset()

    def reset(self, soc: float = 1.0) -> None:
        p = self.params
        self.soc = soc
        # Flights start with rotors at hover speed, hence at hover power.
        self.speeds = np.full(4, p.hover_command)
        self.voltage = p.loaded_voltage(soc, p.hover_power) if self.effects.battery else p.v_ref
        self.thrusts = self.thrust_at(self.speeds)

    def thrust_at(self, speed: np.ndarray) -> np.ndarray:
        """Thrust per motor at a normalized rotor speed."""
        return self.params.max_thrust * speed * np.abs(speed)

    def power(self) -> float:
        """Total electrical power, proportional to the cube of rotor speed [W]."""
        p = self.params
        return p.hover_power / 4 * float(np.sum(np.abs(self.speeds / p.hover_command) ** 3))

    def target_speed(self, command: np.ndarray) -> np.ndarray:
        u = np.asarray(command, dtype=float)
        if self.effects.saturation:
            u = np.clip(u, 0.0, 1.0)
        return u * self.voltage / self.params.v_ref

    def static_thrust(self, command: np.ndarray) -> np.ndarray:
        """Steady-state thrust for a command, at the present voltage."""
        return self.thrust_at(self.target_speed(command))

    def step(self, command, rot, vel, omega, dt):
        """Return world-frame force and body-frame torque (gravity excluded)."""
        p = self.params
        target = self.target_speed(command)
        blend = 1 - np.exp(-dt / p.motor_tau) if self.effects.motor_lag else 1.0
        self.speeds = self.speeds + blend * (target - self.speeds)
        self.thrusts = self.thrust_at(self.speeds)

        if self.effects.battery:
            power = self.power()
            self.voltage = p.loaded_voltage(self.soc, power)
            self.soc = max(self.soc - power / self.voltage * dt / (3600 * p.capacity_ah), 0.0)

        wrench = self._mixer @ self.thrusts
        force, torque = rot[:, 2] * wrench[0], wrench[1:]
        if self.effects.drag:
            force = force - p.drag_lin * vel
            torque = torque - p.drag_ang * omega
        return force, torque
