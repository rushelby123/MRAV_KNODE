"""From the state of a simulator to a model exported as in docs/interfaces.md, section 3."""

from __future__ import annotations

import numpy as np

from .rigid import ModelDynamics, _backend, like, to_body

HORIZONS = (0.1, 0.5, 1.0, 2.0)


def features(names, x, u, w_ext=None, voltage=None):
    """Inputs of an exported model. `vb` is the velocity in the body frame, `vw` in the world."""
    zeros = 0 * x[..., :6]
    w_ext = zeros if w_ext is None else w_ext + zeros
    groups = {
        "u": u,
        "vw": x[..., 3:6],
        "vb": to_body(x[..., 6:10], x[..., 3:6]),
        "w": x[..., 10:13],
        "f": w_ext[..., :3],
        "t": w_ext[..., 3:],
    }
    columns = []
    for name in names:
        if name == "voltage":
            if voltage is None:
                raise ValueError("this model needs the voltage")
            columns.append(voltage + 0 * x[..., 0])
        else:
            columns.append(groups[name.rstrip("0123456789")][..., int(name[-1])])
    return _backend(x).stack(columns, -1)


def evaluate(exported: dict, z):
    """Residual wrench: linear part plus the networks."""
    r = 0 * z[..., :1] + like(np.zeros(6), z)
    if exported.get("linear"):
        r = r + z @ like(exported["linear"]["A"], z).T + like(exported["linear"]["b"], z)
    for net in exported["nets"]:
        h = (z[..., net["inputs"]] - like(net["mean"], z)) / like(net["std"], z)
        for i, layer in enumerate(net["layers"]):
            h = h @ like(layer["W"], z).T + like(layer["b"], z)
            if i < len(net["layers"]) - 1:
                h = h * (h > 0)
        out = np.zeros((len(net["outputs"]), 6))
        out[range(len(net["outputs"])), net["outputs"]] = net["scale"]
        r = r + h @ like(out, z)
    return r


def residual_function(exported: dict, voltage=None):
    """r(x, u, w_ext), ready for `ModelDynamics` and `observe`."""
    names = exported["inputs"]
    # Lists are slow to convert at every call.
    exported = dict(exported)
    if exported.get("linear"):
        exported["linear"] = {k: np.array(v) for k, v in exported["linear"].items()}
    exported["nets"] = [
        net | {"layers": [{k: np.array(v) for k, v in layer.items()} for layer in net["layers"]]}
        for net in exported["nets"]
    ]
    return lambda x, u, w_ext=None: evaluate(exported, features(names, x, u, w_ext, voltage))


def twist_errors(dynamics: ModelDynamics, flights, residual=None, horizons=HORIZONS, dt=0.004):
    """RMSE of the twist at the end of each horizon, with the protocol of the lab plan.

    Predictions start every 20 samples from index 5 and receive the recorded inputs and wrench.
    Returns {"linear": [m/s], "angular": [rad/s]}, one value per horizon.
    """
    steps = [round(h / dt) for h in horizons]
    squares = [[] for _ in steps]
    for flight in flights:
        n = len(flight.state)
        start = np.arange(5, n - min(steps), 20)
        x = flight.state[start]
        for k in range(1, max(steps) + 1):
            alive = start < n - k
            start, x = start[alive], x[alive]
            i = start + k - 1
            x = dynamics.step(x, flight.command[i], flight.wrench[i], residual, dt)
            if k in steps:
                e = x - flight.state[start + k]
                sums = np.stack([(e[:, 3:6] ** 2).sum(1), (e[:, 10:13] ** 2).sum(1)], 1)
                squares[steps.index(k)].append(sums)
    rmse = [np.sqrt(np.concatenate(s).mean(0)) for s in squares]
    return {"linear": [float(r[0]) for r in rmse], "angular": [float(r[1]) for r in rmse]}
