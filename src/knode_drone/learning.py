"""The nominal drone as a differentiable function, ready for `knode.HybridModel`.

Learning state: [position (3), body velocity (3), quaternion (4), body rates (3)].
Velocity is in the body frame, because that is where a thrust error always points the same way.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from knode import Branch, HybridModel, Trajectory

from .params import DroneParams
from .rotations import quat_to_matrix
from .simulate import Flight

POSITION, VELOCITY, QUATERNION, RATES = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13)
V, Q, W = (3, 4, 5), (6, 7, 8, 9), (10, 11, 12)

# As in the paper: separate networks for translation and rotation.
PAPER_BRANCHES = (Branch(states=V, corrects=V), Branch(states=W, corrects=W))
# Without physics the network must also discover gravity, so it needs the attitude.
NETWORK_ONLY_BRANCHES = (Branch(states=V + Q + W, corrects=V), Branch(states=V + W, corrects=W))


def kinematics(x: Tensor, u: Tensor) -> Tensor:
    """What holds by definition: positions integrate velocities, attitude integrates rates."""
    v, w = x[..., VELOCITY], x[..., RATES]
    qw, qv = x[..., 6:7], x[..., 7:10]
    t = 2 * torch.linalg.cross(qv, v)
    p_dot = v + qw * t + torch.linalg.cross(qv, t)
    qw_dot = -0.5 * (qv * w).sum(-1, keepdim=True)
    qv_dot = 0.5 * (qw * w + torch.linalg.cross(qv, w))
    return torch.cat([p_dot, torch.zeros_like(v), qw_dot, qv_dot, torch.zeros_like(w)], -1)


class NominalPhysics:
    """x_dot of the nominal model: linear thrust, gravity, rigid body. No battery, no drag."""

    def __init__(self, params: DroneParams | None = None):
        p = self.params = params or DroneParams()
        self.mixer = torch.tensor(p.mixer(), dtype=torch.float32)
        self.inertia = torch.tensor(p.inertia, dtype=torch.float32)

    def __call__(self, x: Tensor, u: Tensor) -> Tensor:
        p = self.params
        v, w = x[..., VELOCITY], x[..., RATES]
        qw, qx, qy, qz = x[..., QUATERNION].unbind(-1)
        wrench = (p.hover_thrust + p.thrust_slope * (u - p.hover_command)) @ self.mixer.T
        up_in_body = torch.stack(
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx**2 + qy**2)], -1
        )
        v_dot = -p.gravity * up_in_body - torch.linalg.cross(w, v)
        v_dot = v_dot + torch.nn.functional.pad(wrench[..., :1] / p.mass, (2, 0))
        w_dot = (wrench[..., 1:] - torch.linalg.cross(w, w * self.inertia)) / self.inertia
        x_dot = kinematics(x, u)
        return torch.cat([x_dot[..., POSITION], v_dot, x_dot[..., QUATERNION], w_dot], -1)


def normalize_quaternion(x: Tensor) -> Tensor:
    q = x[..., QUATERNION]
    q = q / q.norm(dim=-1, keepdim=True)
    return torch.cat([x[..., :6], q, x[..., 10:]], -1)


def make_model(kind: str = "voltage", hidden=(64,)) -> HybridModel:
    """kind: "voltage" (hybrid that reads the voltage), "blind" (hybrid without it),
    "translation" (like "voltage", but the rotation is left to the physics), or
    "network" (no physics beyond kinematics, reads the voltage)."""
    branches = {
        "voltage": PAPER_BRANCHES,
        "blind": PAPER_BRANCHES,
        "translation": PAPER_BRANCHES[:1],
        "network": NETWORK_ONLY_BRANCHES,
    }
    if kind not in branches:
        raise ValueError(f"unknown model kind {kind!r}")
    return HybridModel(
        physics=kinematics if kind == "network" else NominalPhysics(),
        state_dim=13,
        input_dim=4,
        extra=[] if kind == "blind" else ["voltage"],
        hidden=hidden,
        branches=branches[kind],
        project=normalize_quaternion,
    )


def load_model(path) -> HybridModel:
    """Load a hybrid model, from `HybridModel.save` (.pt) or from the page export (.json)."""
    path = Path(path)
    if path.suffix != ".json":
        return HybridModel.load(path, physics=NominalPhysics(), project=normalize_quaternion)
    exported = json.loads(path.read_text())
    model = make_model(exported["kind"])
    model.load_state_dict({k: torch.tensor(v) for k, v in exported["weights"].items()})
    return model


def learning_state(state: np.ndarray) -> np.ndarray:
    """Convert logged states: rotate the velocity from the world to the body frame."""
    state = np.array(state, dtype=float)
    rot = np.array([quat_to_matrix(q) for q in state[:, 6:10]])
    state[:, 3:6] = np.einsum("nji,nj->ni", rot, state[:, 3:6])
    return state


def to_trajectory(flight: Flight, voltage: bool = True) -> Trajectory:
    """Only signals a real robot can log: states, commands and, if asked, the voltage."""
    dt = float(flight.time[1] - flight.time[0])
    extra = flight.voltage[:, None] if voltage else None
    return Trajectory(learning_state(flight.state), flight.command, dt, extra)
