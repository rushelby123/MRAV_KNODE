"""Modello puro: quello che un ingegnere scriverebbe intorno all'hovering."""

from __future__ import annotations

import numpy as np

from .params import DroneParams


class NominalModel:
    """Spinta lineare nel comando. Niente batteria, attrito, ritardo o saturazione."""

    def __init__(self, params: DroneParams | None = None):
        self.params = params or DroneParams()
        self._mixer = self.params.mixer()
        self.reset()

    def reset(self, soc: float = 1.0) -> None:
        # La carica si accetta per avere la stessa interfaccia, ma non ha alcun effetto.
        self.soc = soc
        self.voltage = self.params.v_ref
        self.thrusts = np.full(4, self.params.hover_thrust)

    def static_thrust(self, command: np.ndarray) -> np.ndarray:
        """Tangente alla curva vera nel punto di hovering a batteria piena."""
        p = self.params
        return p.hover_thrust + p.thrust_slope * (np.asarray(command) - p.hover_command)

    def step(self, command, rot, vel, omega, dt):
        """Restituisce forza nel mondo e coppia nel corpo (gravita' esclusa)."""
        self.thrusts = self.static_thrust(command)
        wrench = self._mixer @ self.thrusts
        return rot[:, 2] * wrench[0], wrench[1:]
