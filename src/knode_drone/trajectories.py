"""Reference trajectories: analytic position, velocity and acceleration."""

from __future__ import annotations

import numpy as np

# Each axis: amplitude [m], frequency [Hz], phase [rad]. Height oscillates around ALTITUDE.
ALTITUDE = 2.0
MANEUVERS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "hover": ((0, 0, 0), (0, 0, 0), (0, 0, 0)),
    "circle": ((1.5, 0.2, np.pi / 2), (1.5, 0.2, 0), (0, 0, 0)),
    "eight": ((1.8, 0.15, 0), (0.9, 0.3, 0), (0, 0, 0)),
    "aggressive": ((1.2, 0.35, 0), (0.25, 0.7, 0), (0.2, 0.7, np.pi / 2)),
}


def reference(maneuver, t: float, scale: float = 1.0):
    """Reference at time t. `maneuver` is a name or a triple of axes as above."""
    axes = MANEUVERS[maneuver] if isinstance(maneuver, str) else maneuver
    amp, freq, phase = np.array(axes, dtype=float).T
    w = 2 * np.pi * freq
    s, c = np.sin(w * t + phase), np.cos(w * t + phase)
    amp = amp * scale
    pos = amp * s + np.array([0, 0, ALTITUDE])
    return pos, amp * w * c, -amp * w**2 * s
