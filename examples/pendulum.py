"""A pendulum with unknown friction: the same library, nothing to do with drones.

The physics model knows gravity and the applied torque. The real pendulum also has viscous and
dry friction. The network learns the difference from a few recordings.
"""

import numpy as np
import torch

from knode import Branch, Dataset, HybridModel, Trajectory

DT = 0.02
G_OVER_L = 9.81


def physics(x, u):
    """State [angle, rate], input [torque / inertia]."""
    angle, rate = x[..., 0], x[..., 1]
    return torch.stack([rate, -G_OVER_L * torch.sin(angle) + u[..., 0]], -1)


def record(seed: int, seconds: float = 10.0) -> Trajectory:
    """The real pendulum, integrated with a ten times finer step."""
    rng = np.random.default_rng(seed)
    steps = round(seconds / DT)
    t = np.arange(steps) * DT
    waves = zip(rng.uniform(0.5, 2, 3), rng.uniform(0.1, 1, 3), rng.uniform(0, 6.3, 3), strict=True)
    torque = sum(a * np.sin(2 * np.pi * f * t + p) for a, f, p in waves)

    def f(s, u):
        friction = 0.25 * s[1] + 0.6 * np.tanh(s[1] / 0.1)
        return np.array([s[1], -G_OVER_L * np.sin(s[0]) + u - friction])

    s, states, h = np.array([rng.uniform(-2, 2), rng.uniform(-2, 2)]), [], DT / 10
    for u in torque:
        states.append(s)
        for _ in range(10):
            k1 = f(s, u)
            k2 = f(s + h / 2 * k1, u)
            k3 = f(s + h / 2 * k2, u)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + f(s + h * k3, u))
    return Trajectory(np.array(states), torque[:, None], DT)


def prediction_error(model: HybridModel, dataset: Dataset, horizon: int) -> float:
    """Root mean square angle error [rad] at the end of the horizon."""
    windows = dataset.windows(horizon)
    x, u, z = windows.batch(torch.arange(0, len(windows), 10))
    predicted = model.rollout(x[0], u, z, dataset.dt)
    return (predicted[-1, :, 0] - x[-1, :, 0]).pow(2).mean().sqrt().item()


def main() -> dict:
    torch.manual_seed(0)
    train = Dataset([record(seed) for seed in range(10)])
    test = Dataset([record(seed) for seed in range(100, 105)])  # never used for training
    # The angle derivative is the rate by definition: only the acceleration needs correcting.
    branches = [Branch(states=(0, 1), corrects=(1,))]
    model = HybridModel(physics, state_dim=2, input_dim=1, branches=branches)
    results = {}
    horizons = {"1 step": 1, "0.5 s": 25, "2 s": 100}
    results["physics"] = {k: prediction_error(model, test, h) for k, h in horizons.items()}
    model.fit(train, horizon=(1, 25), max_epochs=60)
    results["hybrid"] = {k: prediction_error(model, test, h) for k, h in horizons.items()}
    return results


if __name__ == "__main__":
    for name, errors in main().items():
        print(name, " ".join(f"{k}: {v:.2e} rad" for k, v in errors.items()))
