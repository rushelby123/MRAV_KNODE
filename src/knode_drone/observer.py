"""Momentum-based observer of the external wrench (paper, sections II-C and IV)."""

from __future__ import annotations

import numpy as np

from .rigid import ModelDynamics, to_body


def observe(
    dynamics: ModelDynamics,
    states: np.ndarray,
    inputs: np.ndarray,
    dt: float = 0.004,
    gain: float | np.ndarray = 100.0,
    residual=None,
) -> np.ndarray:
    """Estimate the external wrench from states and inputs only. Returns (N, 6), body frame.

    Several flights of the same length can go together: (N, flights, 13) gives (N, flights, 6).

        w_hat = K_I (rho - rho_hat),   d rho_hat/dt = M_b dv(x, u, w_hat, residual),   rho = M_b v

    Without `residual` this is the MO of the paper, with it the NeMO. `residual` is a function
    r(x, u, w_ext), an (N, 6) array, or a list of N functions, for a residual that also reads the
    voltage of every sample. The old thesis networks take the external wrench as an input:
    they receive the current estimate w_hat, never the recorded wrench, which is not even an
    argument here.

    The linear momentum lives in the WORLD frame, as in the paper, so its error is a force in the
    world frame: it is rotated to the body before use. The angular part is in the body frame.
    `w_hat[k]` uses states up to k and inputs up to k - 1. `gain` is K_I [1/s], scalar or 6 values:
    a constant push is reached with time constant 1 / K_I. It must stay below 1 / dt.
    """
    gain = np.broadcast_to(np.asarray(gain, dtype=float), 6)
    if not np.all((gain > 0) & (gain * dt < 1)):
        raise ValueError("the gain must be between 0 and 1 / dt")
    states, inputs = np.asarray(states, dtype=float), np.asarray(inputs, dtype=float)
    inertia = np.concatenate([np.full(3, dynamics.mass), dynamics.inertia])
    twist = np.concatenate([states[..., 3:6], states[..., 10:13]], -1)
    momentum = inertia * twist
    predicted = momentum[0].copy()  # the estimate starts from zero
    estimates = np.empty_like(momentum)
    for k, x in enumerate(states):
        error = gain * (momentum[k] - predicted)
        estimates[k] = np.concatenate([to_body(x[..., 6:10], error[..., :3]), error[..., 3:]], -1)
        r = residual if residual is None or callable(residual) else residual[k]
        after = dynamics.step(x, inputs[k], estimates[k], r, dt)
        predicted += inertia * (np.concatenate([after[..., 3:6], after[..., 10:13]], -1) - twist[k])
    return estimates
