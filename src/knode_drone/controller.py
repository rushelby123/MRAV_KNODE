"""Controllore geometrico semplice: PID in posizione, PD in assetto."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .params import DroneParams


@dataclass(frozen=True)
class Gains:
    kp: float = 8.0
    kd: float = 5.0
    ki: float = 4.0
    integral_limit: float = 3.0  # m s
    k_att: float = 150.0
    k_rate: float = 22.0
    max_tilt: float = 0.9  # rad
    max_load: float = 2.0  # spinta massima richiesta, in multipli del peso
    max_torque: float = 0.8  # N m, rollio e beccheggio
    max_torque_yaw: float = 0.05

    def to_dict(self) -> dict:
        return asdict(self)


class Controller:
    """Conosce solo il modello puro: converte la spinta in comando con la retta di hovering.

    L'integrale compensa quello che il modello non sa, quindi con la batteria che cala
    il comando sale da solo.
    """

    def __init__(self, params: DroneParams | None = None, gains: Gains | None = None):
        self.params = params or DroneParams()
        self.gains = gains or Gains()
        self._unmix = np.linalg.inv(self.params.mixer())
        self.reset()

    def reset(self) -> None:
        self.integral = np.zeros(3)

    def __call__(self, ref, pos, vel, rot, omega) -> np.ndarray:
        p, g = self.params, self.gains
        ref_pos, ref_vel, ref_acc = ref
        err = ref_pos - pos
        limit = g.integral_limit
        self.integral = np.clip(self.integral + err * p.dt, -limit, limit)
        acc = ref_acc + g.kp * err + g.kd * (ref_vel - vel) + g.ki * self.integral
        force = p.mass * (acc + np.array([0, 0, p.gravity]))
        weight = p.mass * p.gravity
        force[2] = np.clip(force[2], 0.3 * weight, g.max_load * weight)
        lateral = np.hypot(force[0], force[1])
        force[:2] *= min(1.0, force[2] * np.tan(g.max_tilt) / max(lateral, 1e-9))

        z = force / np.linalg.norm(force)
        y = np.cross(z, np.array([1.0, 0, 0]))
        y /= np.linalg.norm(y)
        rot_des = np.stack([np.cross(y, z), y, z], axis=1)
        skew = 0.5 * (rot_des.T @ rot - rot.T @ rot_des)
        att_err = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
        torque = p.inertia * (-g.k_att * att_err - g.k_rate * omega)
        bound = np.array([g.max_torque, g.max_torque, g.max_torque_yaw])
        torque = np.clip(torque, -bound, bound)

        thrusts = self._unmix @ np.array([force @ rot[:, 2], *torque])
        return p.hover_command + (thrusts - p.hover_thrust) / p.thrust_slope
