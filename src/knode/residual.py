"""The residual wrench of a physics model: evaluate it, score it, learn it.

One definition everywhere (docs/interfaces.md, section 1): a body-frame wrench [force, torque]
added to the wrench of the physics model. A model is stored as in section 3 of the same file, and
`predict` is the only code that evaluates it, in NumPy and in PyTorch, training included.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import torch

from knode_drone.rigid import ModelDynamics, _backend, like, normalize, to_body

HORIZONS = (0.1, 0.5, 1.0, 2.0)
# Inputs of the trained models: rotor thrusts, body velocity, body rates.
INPUTS = [f"u{i}" for i in range(6)] + [f"vb{i}" for i in range(3)] + [f"w{i}" for i in range(3)]
# Columns of INPUTS read by each branch, and the wrench components it corrects: as in the paper,
# translation reads the velocity and rotation reads the body rates.
BRANCHES = (((0, 1, 2, 3, 4, 5, 6, 7, 8), (0, 1, 2)), ((0, 1, 2, 3, 4, 5, 9, 10, 11), (3, 4, 5)))
# The quadrotor: motor commands, body velocity, body rates and the measured battery voltage.
QUADROTOR_INPUTS = [f"u{i}" for i in range(4)] + INPUTS[6:] + ["voltage"]


def branches_for(names):
    """As BRANCHES for any list of inputs: commands and voltage go to both branches."""

    def read(*groups):
        return tuple(i for i, n in enumerate(names) if n.rstrip("0123456789") in groups)

    return ((read("u", "vb", "voltage"), (0, 1, 2)), (read("u", "w", "voltage"), (3, 4, 5)))


def layout(platform: str):
    """(inputs, branches) of the trained models of a platform."""
    if platform == "hexarotor":
        return INPUTS, BRANCHES
    return QUADROTOR_INPUTS, branches_for(QUADROTOR_INPUTS)


# (horizon in steps, maximum iterations, batch size)
STAGES = ((1, 1200, 256), (25, 150, 64), (50, 80, 64))


def features(names, x, u, w_ext=None, voltage=None):
    """Inputs of an exported model. `vb` is the velocity in the body frame, `vw` in the world.

    `usq`, `Vu` and `Vusq` are u^2, V u and (V u)^2, V being the voltage: they are for least squares
    with a known form (experiments/known_form.py), and the page does not know them.
    """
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
    if voltage is not None:
        volts = (voltage + 0 * x[..., 0])[..., None]
        groups |= {"Vu": volts * u, "Vusq": (volts * u) ** 2}
    groups["usq"] = u**2
    columns = []
    for name in names:
        if voltage is None and name.startswith(("voltage", "Vu")):
            raise ValueError("this model needs the voltage")
        if name == "voltage":
            columns.append(volts[..., 0])
        else:
            group = name.rstrip("0123456789")
            columns.append(groups[group][..., int(name[len(group) :])])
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


def _bind(exported: dict):
    """voltage -> r(x, u, w_ext). Lists are slow to convert, so they are converted once."""
    names = exported["inputs"]
    exported = dict(exported)
    if exported.get("linear"):
        exported["linear"] = {k: np.array(v) for k, v in exported["linear"].items()}
    exported["nets"] = [
        net | {"layers": [{k: np.array(v) for k, v in layer.items()} for layer in net["layers"]]}
        for net in exported["nets"]
    ]

    def bind(voltage):
        return lambda x, u, w_ext=None: predict(exported, features(names, x, u, w_ext, voltage))

    return bind


def residual_function(exported: dict, voltage=None):
    """r(x, u, w_ext), ready for `ModelDynamics` and `observe`."""
    return _bind(exported)(voltage)


def hover_input(dynamics: ModelDynamics) -> np.ndarray:
    """The input that holds the believed drone level: where an input filter starts from."""
    wrench = np.array([0, 0, dynamics.mass * dynamics.gravity, 0, 0, 0])
    return np.linalg.lstsq(dynamics.allocation, wrench - dynamics.offset, rcond=None)[0]


def lag_filtered(flights, tau: float, start, dt=0.004) -> list:
    """The same flights with the inputs behind a first-order lag: the estimated motor states.

    As in docs/interfaces.md, section 3: the state starts at `start` (the believed hover input) and
    is updated once per sample with the command of that sample, then held. It reads past and
    present commands only.
    """
    blend = 1 - np.exp(-dt / tau)
    filtered = []
    for flight in flights:
        state = np.array(start, dtype=float)
        command = np.empty_like(flight.command)
        for k, u in enumerate(flight.command):
            state = state + blend * (u - state)
            command[k] = state
        filtered.append(replace(flight, command=command))
    return filtered


def rollout_error(
    dynamics: ModelDynamics,
    flights,
    residual=None,
    horizons=HORIZONS,
    dt=0.004,
    measured=None,
    every=20,
    measured_voltage=False,
):
    """RMSE of the twist at the end of each horizon, with the protocol of the lab plan.

    Predictions start every `every` samples (20 in the protocol) from index 5 and
    receive the recorded inputs and wrench. `residual` is what `ModelDynamics` accepts, or an
    exported model, whose input lag is applied here. With `measured` (the same flights seen
    by noisy sensors) predictions start from the measured state and are compared with the true
    one. A model that reads the voltage gets the one measured where the prediction starts, held:
    later values are not known at that time. `measured_voltage=True` gives it the recorded
    voltage along the horizon, which is not a forecast.
    Returns {"linear": [m/s], "angular": [rad/s]}, one value per horizon.
    """
    seen_flights = measured or flights
    inputs = flights
    bind = lambda voltage: residual  # noqa: E731
    if isinstance(residual, dict):
        bind = _bind(residual)
        if residual.get("lag"):
            inputs = lag_filtered(flights, residual["lag"]["tau"], hover_input(dynamics), dt)
    steps = [round(h / dt) for h in horizons]
    squares = [[] for _ in steps]
    # All the flights advance together: one large batch is much faster than many small ones.
    sizes = np.array([len(f.state) for f in flights])
    first = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    pairs = list(zip(flights, seen_flights, inputs, strict=True))
    truth = np.concatenate([f.state for f in flights])
    wrench = np.concatenate(
        [np.zeros((len(f.state), 6)) if f.wrench is None else f.wrench for f in flights]
    )
    command = np.concatenate([fed.command for _, _, fed in pairs])
    measured_states = np.concatenate([seen.state for _, seen, _ in pairs])
    volts = None
    if all(seen.voltage is not None for _, seen, _ in pairs):
        volts = np.concatenate([seen.voltage for _, seen, _ in pairs])
    local = [np.arange(5, n - min(steps), every) for n in sizes]
    start = np.concatenate([o + at for o, at in zip(first, local, strict=True)])
    end = np.concatenate([np.full(len(at), o + n) for o, n, at in zip(first, sizes, local,
                                                                       strict=True)])  # fmt: skip
    x = measured_states[start]
    for k in range(1, max(steps) + 1):
        alive = start < end - k
        start, end, x = start[alive], end[alive], x[alive]
        i = start + k - 1
        voltage = None if volts is None else volts[i if measured_voltage else start]
        x = dynamics.step(x, command[i], wrench[i], bind(voltage), dt)
        if k in steps:
            e = x - truth[start + k]
            sums = np.stack([(e[:, 3:6] ** 2).sum(1), (e[:, 10:13] ** 2).sum(1)], 1)
            squares[steps.index(k)].append(sums)
    rmse = [np.sqrt(np.concatenate(s).mean(0)) for s in squares]
    return {"linear": [float(r[0]) for r in rmse], "angular": [float(r[1]) for r in rmse]}


def learn_lag(
    dynamics: ModelDynamics,
    train,
    validation,
    names,
    dt=0.004,
    bounds=(0.002, 0.2),
    iterations: int = 14,
    on_step=None,
) -> float:
    """The time constant of the motors, learned from the data [s].

    Golden-section search on its logarithm. For every candidate the linear residual is solved on
    the training flights, and scored 0.1 s ahead on the validation flights: translation and
    rotation, each as a fraction of the error of the physics model.
    """
    base = rollout_error(dynamics, validation, None, [0.1], dt)

    def cost(log_tau):
        tau = float(np.exp(log_tau))
        fed = lag_filtered(train, tau, hover_input(dynamics), dt)
        model = {"inputs": names, "linear": fit_linear(dynamics, fed, names, dt), "nets": []}
        score = rollout_error(dynamics, validation, model | {"lag": {"tau": tau}}, [0.1], dt)
        return sum(score[k][0] / base[k][0] for k in ("linear", "angular"))

    ratio = (5**0.5 - 1) / 2
    low, high = np.log(bounds)
    a, b = high - ratio * (high - low), low + ratio * (high - low)
    fa, fb = cost(a), cost(b)
    for step in range(iterations):
        if on_step:
            on_step(step + 1, iterations)
        if fa < fb:
            high, b, fb = b, a, fa
            a = high - ratio * (high - low)
            fa = cost(a)
        else:
            low, a, fa = a, b, fb
            b = low + ratio * (high - low)
            fb = cost(b)
    return float(np.exp((low + high) / 2))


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
    """The voltage of a sample is the one measured where its interval starts."""
    parts = [one_step_residual(dynamics, f, dt) for f in flights]
    voltages = [None if f.voltage is None else f.voltage[:-1] for f in flights]
    z = np.concatenate(
        [features(names, x, u, w, v) for (x, u, w, _), v in zip(parts, voltages, strict=True)]
    )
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
        voltage = [np.zeros(len(f.state)) if f.voltage is None else f.voltage for f in flights]
        self.v = torch.as_tensor(np.concatenate(voltage), dtype=torch.float32)
        self.horizon = horizon

    def batch(self, index):
        at = self.starts[index] + torch.arange(self.horizon + 1)[:, None]
        # The voltage is held at its first value, as in a prediction.
        return self.x[at], self.u[at[:-1]], self.w[at[:-1]], self.v[at[0]]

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

    def residual(voltage):
        return lambda x, u, w_ext: predict(model, features(names, x, u, w_ext, voltage))

    # Typical change of the twist in one sample: translation and rotation weigh the same.
    change = np.concatenate(
        [np.diff(np.concatenate([f.state[:, 3:6], f.state[:, 10:13]], 1), axis=0) for f in train]
    )
    change = torch.as_tensor(np.maximum(np.sqrt((change**2).mean(0)), 1e-6), dtype=torch.float32)

    def loss_on(batch, make):
        x, u, w, voltage = batch
        function = None if make is None else make(voltage)
        state, total = x[0], 0.0
        for k in range(len(u)):
            state = dynamics.step(state, u[k], w[k], function, dt)
            error = state - x[k + 1]
            twist = torch.cat([error[:, 3:6], error[:, 10:13]], 1)
            total = total + (twist / (change * len(u))).pow(2).mean()
        return total / len(u)

    check = _Windows(validation, max(h for h, _, _ in stages)).spread(512)

    def validate(make=residual):
        with torch.inference_mode():
            return float(loss_on(check, make))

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
