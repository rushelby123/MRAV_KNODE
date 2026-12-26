"""The residual wrench of a physics model: evaluate it, score it, learn it.

One definition everywhere (docs/interfaces.md, section 1): a body-frame wrench [force, torque]
added to the wrench of the physics model. A model is stored as in section 3 of the same file, and
`predict` is the only code that evaluates it, in NumPy and in PyTorch, training included.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from knode_drone.rigid import ModelDynamics, _backend, like, normalize, to_body

HORIZONS = (0.1, 0.5, 1.0, 2.0)
# Inputs of the trained models: rotor thrusts, body velocity, body rates.
INPUTS = [f"u{i}" for i in range(6)] + [f"vb{i}" for i in range(3)] + [f"w{i}" for i in range(3)]
# Columns of INPUTS read by each branch, and the wrench components it corrects: as in the paper,
# translation reads the velocity and rotation reads the body rates.
BRANCHES = (((0, 1, 2, 3, 4, 5, 6, 7, 8), (0, 1, 2)), ((0, 1, 2, 3, 4, 5, 9, 10, 11), (3, 4, 5)))
# (horizon in steps, maximum iterations, batch size)
STAGES = ((1, 1200, 256), (25, 150, 64), (50, 80, 64))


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


def predict(exported: dict, z):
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
    return lambda x, u, w_ext=None: predict(exported, features(names, x, u, w_ext, voltage))


def rollout_error(
    dynamics: ModelDynamics,
    flights,
    residual=None,
    horizons=HORIZONS,
    dt=0.004,
    measured=None,
    every=20,
):
    """RMSE of the twist at the end of each horizon, with the protocol of the lab plan.

    Predictions start every `every` samples (20 in the protocol) from index 5 and
    receive the recorded inputs and wrench. `residual` is what `ModelDynamics` accepts, or an
    exported model. With `measured` (the same flights seen
    by noisy sensors) predictions start from the measured state and are compared with the true
    one. Returns {"linear": [m/s], "angular": [rad/s]}, one value per horizon.
    """
    if isinstance(residual, dict):
        residual = residual_function(residual)
    steps = [round(h / dt) for h in horizons]
    squares = [[] for _ in steps]
    for flight, seen in zip(flights, measured or flights, strict=True):
        n = len(flight.state)
        start = np.arange(5, n - min(steps), every)
        x = seen.state[start]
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


def one_step_residual(dynamics: ModelDynamics, flight, dt=0.004):
    """(x, u, w_ext, r) at the middle of every sample, r being the wrench the physics misses.

    The acceleration is the difference of two samples, which is its value at the middle of the
    interval to second order. So state, attitude and features are taken at the middle too: with
    the state of the start, the error would be of first order.
    """
    x0, x1 = flight.state[:-1], flight.state[1:]
    u = flight.command[:-1]
    w_ext = np.zeros((len(u), 6)) if flight.wrench is None else flight.wrench[:-1]
    q1 = x1[:, 6:10] * np.where((x0[:, 6:10] * x1[:, 6:10]).sum(1) < 0, -1.0, 1.0)[:, None]
    mid = 0.5 * (x0 + x1)
    mid[:, 6:10] = 0.5 * (x0[:, 6:10] + q1)
    mid = normalize(mid)
    dv = (x1[:, 3:6] - x0[:, 3:6]) / dt
    dw = (x1[:, 10:13] - x0[:, 10:13]) / dt
    w = mid[:, 10:13]
    force = dynamics.mass * to_body(mid[:, 6:10], dv + np.array([0, 0, dynamics.gravity]))
    torque = dynamics.inertia * dw + np.cross(w, dynamics.inertia * w)
    r = np.concatenate([force, torque], 1) - dynamics.wrench(u) - w_ext
    return mid, u, w_ext, r


def _regression(dynamics, flights, names, dt):
    parts = [one_step_residual(dynamics, f, dt) for f in flights]
    z = np.concatenate([features(names, x, u, w) for x, u, w, _ in parts])
    return z, np.concatenate([p[3] for p in parts])


def fit_linear(dynamics: ModelDynamics, flights, names=INPUTS, dt=0.004) -> dict:
    """Least squares on the one-step residual: {"A": 6 x len(names), "b": 6}."""
    z, r = _regression(dynamics, flights, names, dt)
    mean, std = z.mean(0), z.std(0)
    std = np.where(std > 1e-9, std, 1.0)  # a constant input gets a zero coefficient
    coef = np.linalg.lstsq((z - mean) / std, r - r.mean(0), rcond=None)[0]
    a = coef.T / std
    return {"A": a.tolist(), "b": (r.mean(0) - a @ mean).tolist()}


class _Windows:
    """Pieces of flights as float32 tensors."""

    def __init__(self, flights, horizon):
        offsets = np.cumsum([0] + [len(f.state) for f in flights])
        self.starts = torch.as_tensor(
            np.concatenate(
                [np.arange(a, b - horizon) for a, b in zip(offsets, offsets[1:], strict=False)]
            )
        )
        stack = [
            torch.as_tensor(np.concatenate([getattr(f, k) for f in flights]), dtype=torch.float32)
            for k in ("state", "command")
        ]
        self.x, self.u = stack
        wrench = [np.zeros((len(f.state), 6)) if f.wrench is None else f.wrench for f in flights]
        self.w = torch.as_tensor(np.concatenate(wrench), dtype=torch.float32)
        self.horizon = horizon

    def batch(self, index):
        at = self.starts[index] + torch.arange(self.horizon + 1)[:, None]
        return self.x[at], self.u[at[:-1]], self.w[at[:-1]]

    def spread(self, size):
        """A fixed, evenly spaced sample, the same at every call."""
        return self.batch(torch.linspace(0, len(self.starts) - 1, size).long())


def fit_network(
    dynamics: ModelDynamics,
    train,
    validation,
    linear: dict | None = None,
    *,
    seed: int = 0,
    names=INPUTS,
    branches=BRANCHES,
    hidden: int = 64,
    stages=STAGES,
    lr: float = 1e-3,
    check_every: int = 25,
    patience: int = 8,
    on_progress=None,
    should_stop=None,
    dt: float = 0.004,
):
    """Train the networks on the prediction error over more and more steps.

    With `linear` the model is that linear part (kept fixed) plus the networks, without it the
    networks alone. The last layers start at zero, so training starts from the linear model, or
    from the physics. The weights kept are those with the lowest validation loss at the longest
    horizon, the start included: a network that never helps leaves the model as it was.

    Returns (nets, info). `nets` is in the exported format, `info` holds the validation losses.
    """
    began = time.perf_counter()
    generator = torch.Generator().manual_seed(seed)
    z, r = _regression(dynamics, train, names, dt)
    if linear:
        r = r - predict({"linear": linear, "nets": []}, z)
    mean, std = z.mean(0), z.std(0)
    std = np.where(std > 1e-6, std, 1.0)
    scale = np.maximum(np.sqrt((r**2).mean(0)), 1e-3)  # N and N m

    def uniform(*shape, bound):
        return (2 * torch.rand(*shape, generator=generator) - 1) * bound

    nets, parameters = [], []
    for columns, outputs in branches:
        bound = len(columns) ** -0.5
        layers = [
            {
                "W": uniform(hidden, len(columns), bound=bound),
                "b": uniform(hidden, bound=bound),
            },
            {"W": torch.zeros(len(outputs), hidden), "b": torch.zeros(len(outputs))},
        ]
        parameters += [p.requires_grad_() for layer in layers for p in layer.values()]
        nets.append(
            {
                "inputs": list(columns),
                "outputs": list(outputs),
                "mean": torch.as_tensor(mean[list(columns)], dtype=torch.float32),
                "std": torch.as_tensor(std[list(columns)], dtype=torch.float32),
                "scale": [float(scale[i]) for i in outputs],
                "layers": layers,
            }
        )
    fixed = None
    if linear:
        fixed = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in linear.items()}
    model = {"linear": fixed, "nets": nets}

    def residual(x, u, w_ext):
        return predict(model, features(names, x, u, w_ext))

    # Typical change of the twist in one sample: translation and rotation weigh the same.
    change = np.concatenate(
        [np.diff(np.concatenate([f.state[:, 3:6], f.state[:, 10:13]], 1), axis=0) for f in train]
    )
    change = torch.as_tensor(np.maximum(np.sqrt((change**2).mean(0)), 1e-6), dtype=torch.float32)

    def loss_on(batch, function):
        x, u, w = batch
        state, total = x[0], 0.0
        for k in range(len(u)):
            state = dynamics.step(state, u[k], w[k], function, dt)
            error = state - x[k + 1]
            twist = torch.cat([error[:, 3:6], error[:, 10:13]], 1)
            total = total + (twist / (change * len(u))).pow(2).mean()
        return total / len(u)

    check = _Windows(validation, max(h for h, _, _ in stages)).spread(512)

    def validate(function=residual):
        with torch.no_grad():
            return float(loss_on(check, function))

    def snapshot():
        return [p.detach().clone() for p in parameters]

    def restore(values):
        with torch.no_grad():
            for p, v in zip(parameters, values, strict=True):
                p.copy_(v)

    physics = validate(None)
    start = best = validate()
    best_weights = snapshot()
    steps = sum(n for _, n, _ in stages)
    done = 0  # position on the progress bar, which skips what early stopping saves
    taken = 0  # optimizer steps really made
    stopped = False

    def report(phase, loss):
        if on_progress:
            on_progress(
                {
                    "phase": phase,
                    "step": done,
                    "steps": steps,
                    "loss": loss,
                    "physics_loss": physics,
                    "elapsed": time.perf_counter() - began,
                }
            )

    report("start", start)
    before = 0
    for horizon, iterations, size in stages:
        if stopped:
            break
        restore(best_weights)
        windows = _Windows(train, horizon)
        optimizer = torch.optim.Adam(parameters, lr=lr)
        done, stale, phase = before, 0, f"horizon {horizon}"
        before += iterations
        for i in range(1, iterations + 1):
            stopped = bool(should_stop and should_stop())
            if not stopped:
                index = torch.randint(len(windows.starts), (size,), generator=generator)
                optimizer.zero_grad()
                loss_on(windows.batch(index), residual).backward()
                torch.nn.utils.clip_grad_norm_(parameters, 10.0)
                optimizer.step()
                done += 1
                taken += 1
                if i % check_every and i != iterations:
                    continue
            score = validate()
            if score < best:  # false for NaN
                best, best_weights, stale = score, snapshot(), 0
            else:
                stale += 1
            report(phase, score)
            if stopped or stale >= patience:
                break
    restore(best_weights)

    def plain(value):
        return value.detach().numpy().astype(float).tolist()

    exported = [
        net
        | {
            "mean": plain(net["mean"]),
            "std": plain(net["std"]),
            "layers": [{k: plain(v) for k, v in layer.items()} for layer in net["layers"]],
        }
        for net in nets
    ]
    info = {
        "physics": physics,
        "start": start,
        "best": best,
        "iterations": taken,
        "stopped": stopped,
    }
    return exported, info
