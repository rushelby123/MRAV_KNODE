"""Drone "reale": la verita' simulata, con gli effetti che il modello puro ignora."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import DroneParams


@dataclass(frozen=True)
class Effects:
    """Un interruttore per ogni effetto. La curva di spinta quadratica resta sempre attiva."""

    battery: bool = True
    saturation: bool = True
    motor_lag: bool = True
    drag: bool = True

    @classmethod
    def none(cls) -> Effects:
        return cls(False, False, False, False)


class RealModel:
    """Stato interno: giri normalizzati (1 = massimo a batteria piena), carica, tensione."""

    def __init__(self, params: DroneParams | None = None, effects: Effects | None = None):
        self.params = params or DroneParams()
        self.effects = effects or Effects()
        self._mixer = self.params.mixer()
        self.reset()

    def reset(self, soc: float = 1.0) -> None:
        p = self.params
        self.soc = soc
        # Si parte in hovering: la potenza dipende dai giri, quindi e' quella di hovering.
        self.speeds = np.full(4, p.hover_command)
        self.voltage = p.loaded_voltage(soc, p.hover_power) if self.effects.battery else p.v_ref
        self.thrusts = p.max_thrust * self.speeds**2

    def power(self) -> float:
        """Potenza elettrica totale, proporzionale al cubo dei giri [W]."""
        p = self.params
        return p.hover_power / 4 * float(np.sum(np.abs(self.speeds / p.hover_command) ** 3))

    def target_speed(self, command: np.ndarray) -> np.ndarray:
        u = np.asarray(command, dtype=float)
        if self.effects.saturation:
            u = np.clip(u, 0.0, 1.0)
        return u * self.voltage / self.params.v_ref

    def static_thrust(self, command: np.ndarray) -> np.ndarray:
        """Spinta a regime per un comando, alla tensione attuale."""
        w = self.target_speed(command)
        return self.params.max_thrust * w * np.abs(w)

    def step(self, command, rot, vel, omega, dt):
        """Restituisce forza nel mondo e coppia nel corpo (gravita' esclusa)."""
        p = self.params
        target = self.target_speed(command)
        blend = 1 - np.exp(-dt / p.motor_tau) if self.effects.motor_lag else 1.0
        self.speeds = self.speeds + blend * (target - self.speeds)
        self.thrusts = p.max_thrust * self.speeds * np.abs(self.speeds)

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
