"""Put asynchronous signals on one uniform time grid. No ROS imports, so it is tested without it."""

import numpy as np


def synchronize(odom, command, battery, dt: float) -> dict[str, np.ndarray]:
    """Each input is (times, values). States are interpolated; commands and voltage are held.

    Raises ValueError if the signals do not overlap or if one of them has a long gap.
    """
    signals = {"odom": odom, "motor_command": command, "battery": battery}
    clean = {}
    for name, (t, value) in signals.items():
        t, value = np.asarray(t, float), np.asarray(value, float)
        if len(t) < 2:
            raise ValueError(f"{name}: fewer than two messages")
        t, order = np.unique(t, return_index=True)  # sorted, duplicated stamps removed
        clean[name] = t, value[order]
    start = max(t[0] for t, _ in clean.values())
    end = min(t[-1] for t, _ in clean.values())
    if end - start < 2 * dt:
        raise ValueError("the signals do not overlap in time")
    for name in ("odom", "motor_command"):
        t = clean[name][0]
        gap = np.diff(t[(t >= start) & (t <= end)]).max(initial=0)
        if gap > 10 * dt:
            raise ValueError(f"{name}: {gap:.3f} s without messages, split the recording")

    grid = start + dt * np.arange(int(np.floor((end - start) / dt + 1e-6)) + 1)
    t, x = clean["odom"]
    x = x.copy()
    flips = np.cumprod(np.where(np.sum(x[1:, 6:10] * x[:-1, 6:10], axis=1) < 0, -1, 1))
    x[1:, 6:10] *= flips[:, None]  # q and -q are the same attitude: keep one sign
    state = np.stack([np.interp(grid, t, column) for column in x.T], axis=1)
    state[:, 6:10] /= np.linalg.norm(state[:, 6:10], axis=1, keepdims=True)

    def held(name):
        t, value = clean[name]
        return value[np.searchsorted(t, grid + 1e-6, side="right") - 1]

    return {"x": state, "u": held("motor_command"), "extra": held("battery")}
