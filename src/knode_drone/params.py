"""Parametri fisici del quadrirotore: unica fonte, esportata in JSON anche per la pagina web."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class DroneParams:
    # corpo rigido
    mass: float = 1.0  # kg
    gravity: float = 9.81  # m/s^2
    arm: float = 0.17  # m, distanza baricentro-motore
    jx: float = 0.0082  # kg m^2
    jy: float = 0.0082
    jz: float = 0.0149
    # propulsione
    thrust_to_weight: float = 2.5  # a batteria piena
    torque_ratio: float = 0.016  # m, coppia di reazione / spinta
    motor_tau: float = 0.03  # s
    # attrito dell'aria (lineare)
    drag_lin: float = 0.25  # N s/m
    drag_ang: float = 0.002  # N m s
    # batteria
    cells: int = 4
    capacity_ah: float = 1.5
    resistance: float = 0.03  # ohm, pacco intero
    hover_power: float = 150.0  # W elettrici in hovering a batteria piena
    # tempi
    dt: float = 0.004  # s, comando e log a 250 Hz
    substeps: int = 4  # passi di fisica per ogni campione

    @property
    def inertia(self) -> np.ndarray:
        return np.array([self.jx, self.jy, self.jz])

    @property
    def hover_thrust(self) -> float:
        """Spinta per motore in hovering [N]."""
        return self.mass * self.gravity / 4

    @property
    def max_thrust(self) -> float:
        """Spinta per motore al comando massimo, a batteria piena [N]."""
        return self.hover_thrust * self.thrust_to_weight

    @property
    def hover_command(self) -> float:
        """Comando di hovering a batteria piena: spinta = max_thrust * u^2."""
        return math.sqrt(1 / self.thrust_to_weight)

    @property
    def thrust_slope(self) -> float:
        """Derivata della spinta rispetto al comando, nel punto di hovering [N]."""
        return 2 * self.max_thrust * self.hover_command

    @property
    def v_ref(self) -> float:
        """Tensione a batteria piena, sotto il carico di hovering [V]."""
        return self.loaded_voltage(1.0, self.hover_power)

    def open_circuit_voltage(self, soc: float) -> float:
        """Curva LiPo semplificata: 4.2 V per cella da piena, caduta rapida vicino a zero."""
        return self.cells * (3.4 + 0.55 * soc + 0.25 * soc**3 - 0.3 * math.exp(-20 * soc))

    def loaded_voltage(self, soc: float, power: float) -> float:
        """Tensione ai morsetti: risolve V = Voc - R * P / V in forma chiusa."""
        voc = self.open_circuit_voltage(soc)
        return (voc + math.sqrt(max(voc**2 - 4 * self.resistance * power, 0.0))) / 2

    def mixer(self) -> np.ndarray:
        """Matrice 4x4: spinte dei motori -> [spinta totale, tau_x, tau_y, tau_z].

        Configurazione a X: 0 anteriore destro, 1 posteriore sinistro,
        2 anteriore sinistro, 3 posteriore destro.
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
