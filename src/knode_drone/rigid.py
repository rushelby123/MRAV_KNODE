"""Rigid body driven by a body-frame wrench. Batched; works on NumPy arrays and PyTorch tensors.

State: [p (3), v (3), q (4), w (3)]. `p` and `v` are in the WORLD frame, `q` = wxyz rotates body to
world, `w` is in the BODY frame. Wrenches are [force, torque] in the body frame.
"""

from __future__ import annotations

import numpy as np
import torch

from knode.integrators import rk4_step


def _backend(x):
    return torch if isinstance(x, torch.Tensor) else np


def like(array, x):
    """`array` in the type and precision of `x`."""
    if isinstance(x, torch.Tensor):
        return torch.as_tensor(array, dtype=x.dtype, device=x.device)
    return np.asarray(array, dtype=float)


def cross(a, b):
    if isinstance(a, torch.Tensor):
        return torch.linalg.cross(a, b)  # one node for autograd instead of sixteen
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], -1)


def to_world(q, v):
    t = 2 * cross(q[..., 1:], v)
    return v + q[..., :1] * t + cross(q[..., 1:], t)


def to_body(q, v):
    t = 2 * cross(q[..., 1:], v)
    return v - q[..., :1] * t + cross(q[..., 1:], t)


def normalize(x):
    q = x[..., 6:10]
    q = q / (q**2).sum(-1)[..., None] ** 0.5
    return _backend(x).concatenate([x[..., :6], q, x[..., 10:]], -1)


def matrix_to_quat(rot: np.ndarray) -> np.ndarray:
    """Rotation matrices (N, 3, 3) to quaternions wxyz, continuous in time."""
    r = np.asarray(rot, dtype=float)
    xx, yy, zz = r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]
    squares = np.stack([1 + xx + yy + zz, 1 + xx - yy - zz, 1 - xx + yy - zz, 1 - xx - yy + zz], 1)
    a, b, c = r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]
    d, e, f = r[:, 0, 1] + r[:, 1, 0], r[:, 0, 2] + r[:, 2, 0], r[:, 1, 2] + r[:, 2, 1]
    s0, s1, s2, s3 = squares.T
    # Each row is the quaternion times one of its components: use the best conditioned one.
    table = np.stack([s0, a, b, c, a, s1, d, e, b, d, s2, f, c, e, f, s3], 1).reshape(-1, 4, 4)
    q = table[np.arange(len(r)), squares.argmax(1)]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    flips = np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0)
    return q * np.concatenate([[1.0 if q[0, 0] >= 0 else -1.0], flips]).cumprod()[:, None]


def rigid_body(x, wrench, mass, inertia, gravity, world_force=None):
    """x_dot. `wrench` is in the body frame, `world_force` (optional) in the world frame."""
    xp = _backend(x)
    q, w, inertia = x[..., 6:10], x[..., 10:13], like(inertia, x)
    force = to_world(q, wrench[..., :3])
    if world_force is not None:
        force = force + world_force
    dv = force / mass - like([0, 0, gravity], x)
    dw = (wrench[..., 3:] - cross(w, w * inertia)) / inertia
    qw, qv = q[..., :1], q[..., 1:]
    dq = [-0.5 * (qv * w).sum(-1)[..., None], 0.5 * (qw * w + cross(qv, w))]
    return xp.concatenate([x[..., 3:6], dv, *dq, dw], -1)


def residual_acceleration(dynamics, q, r):
    """phi_theta of the paper from the residual of this project: phi_theta = M^-1 blkdiag(R, I) r.

    `r` is a body-frame wrench [N, N m], the paper adds an acceleration: linear part in the world
    frame [m/s^2], angular part in the body frame [rad/s^2]. `M` holds the nominal parameters of
    `dynamics`. This is the only place where the two conventions meet.
    """
    force, torque = to_world(q, r[..., :3]), r[..., 3:]
    parts = [force / dynamics.mass, torque / like(dynamics.inertia, r)]
    return _backend(r).concatenate(parts, -1)


class ModelDynamics:
    """f(x, u, w_ext, residual) = x_dot of the physics model, as in docs/interfaces.md, section 1.

    `residual` is a body-frame wrench: an array, or a function r(x, u, w_ext) evaluated where the
    integrator needs it. The model wrench is `allocation @ u + offset`.
    """

    def __init__(self, allocation, mass, inertia, gravity=9.81, offset=None):
        self.allocation = np.asarray(allocation, dtype=float)
        self.mass = float(mass)
        self.inertia = np.asarray(inertia, dtype=float)
        self.gravity = float(gravity)
        self.offset = np.zeros(6) if offset is None else np.asarray(offset, dtype=float)

    def wrench(self, u):
        return u @ like(self.allocation.T, u) + like(self.offset, u)

    def __call__(self, x, u, w_ext=None, residual=None):
        total = self.wrench(u)
        if w_ext is not None:
            total = total + w_ext
        if callable(residual):
            total = total + residual(x, u, like(np.zeros(6), x) if w_ext is None else w_ext)
        elif residual is not None:
            total = total + residual
        return rigid_body(x, total, self.mass, self.inertia, self.gravity)

    def step(self, x, u, w_ext=None, residual=None, dt=0.004):
        """One RK4 step with the inputs held."""
        return normalize(rk4_step(lambda s: self(s, u, w_ext, residual), x, dt))
