"""Data of screens 7 to 9 of the page: results/talk.json.

    uv run python experiments/talk.py

Everything is simulated: the test flights of the experiment "Wrong parameters", and the network that
the page ships for it (first seed). The window of the paths is the one whose two final errors are
closest to the medians of all windows, so the gaps on the page are the usual ones, neither the
largest nor the smallest.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from knode.residual import features, residual_function
from knode.runs import generated_flights
from knode_drone.platforms import make_model_dynamics
from knode_drone.rigid import residual_acceleration
from knode_drone.setup import PRESETS

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results/talk.json"
SETUP, MODEL, DT = "wrong-parameters", "paper", 0.004
HORIZON = 250  # samples, 1 s
SKIP = 250  # the first second of a flight


def roll(dynamics, flight, start: int, residual=None) -> np.ndarray:
    """Predicted states from one true state, with the recorded thrusts and no external wrench."""
    states = [flight.state[start]]
    for u in flight.command[start : start + HORIZON]:
        states.append(dynamics.step(states[-1], u, None, residual))
    return np.array(states)


def rounded(values, digits=5):
    return np.round(np.asarray(values, float), digits).tolist()


def range_of_training(model: dict, training: list):
    """Function that tells, for every sample of a flight, if the network has seen such inputs.

    The inputs are decorrelated first: the six thrusts move together, so each of them can be usual
    while their combination is not. Usual means between the extremes of the training flights."""

    def read(flight):
        return features(model["inputs"], flight.state, flight.command, None, flight.voltage)

    seen = np.concatenate([read(flight) for flight in training])
    mean, axes = seen.mean(0), np.linalg.eigh(np.cov(seen.T))[1]
    low, high = (extreme((seen - mean) @ axes, 0) for extreme in (np.min, np.max))

    def usual(flight):
        x = (read(flight) - mean) @ axes
        return ((x >= low) & (x <= high)).all(1)

    return usual


def paths(flights, physics, learned, usual) -> dict:
    windows, inside = [], []
    for n, flight in enumerate(flights):
        known = usual(flight)
        for start in range(SKIP, len(flight.command) - HORIZON, HORIZON):
            real = flight.state[start : start + HORIZON + 1]
            guess = [roll(physics, flight, start, r) for r in (None, learned)]
            gaps = [float(np.linalg.norm(g[-1, :3] - real[-1, :3])) for g in guess]
            windows.append((n + 1, start, (real, *guess), gaps))
            inside.append(bool(known[start : start + HORIZON].all()))
    final = np.array([w[3] for w in windows])
    middle = np.median(final, axis=0)
    chosen = int(np.argmin(np.abs(final / middle - 1).sum(1)))
    flight, start, states, gaps = windows[chosen]
    names, models = ("real", "physics", "knode"), ("physics", "knode")
    return {
        "flight": flight,
        "start": start * DT,
        "horizon": HORIZON * DT,
        "windows": len(windows),
        "gap": dict(zip(models, gaps, strict=True)),
        "median_gap": dict(zip(models, middle.tolist(), strict=True)),
        "largest_gap": dict(zip(models, final.max(0).tolist(), strict=True)),
        # Windows whose inputs never leave the range of the training flights.
        "inside": {"windows": sum(inside), "largest_gap": float(final[inside, 1].max())},
        # Attitude at the end, quaternion w x y z, body to world.
        "end_attitude": {n: rounded(x[-1, 6:10], 6) for n, x in zip(names, states, strict=True)},
        **{n: rounded(x[::10, :3]) for n, x in zip(names, states, strict=True)},
    }


def residuals(flight, physics, learned) -> dict:
    """First component of phi and phi_theta: missing acceleration along x of the world.

    phi comes from the flight, one sample at a time: what the physics model misses in one sample,
    divided by the sampling time."""
    twist = [3, 4, 5, 10, 11, 12]
    pairs = []
    for k in range(SKIP, len(flight.command) - 1):
        x, u = flight.state[k], flight.command[k]
        true = (flight.state[k + 1] - physics.step(x, u))[twist] / DT
        pairs.append((true, residual_acceleration(physics, x[6:10], learned(x, u, None))))
    true, guess = (np.array(v) for v in zip(*pairs, strict=True))
    every = slice(0, 2000, 10)
    return {
        "flight": 1,
        "component": "acceleration along x, world",
        "dt": 10 * DT,
        "true": rounded(true[every, 0]),
        "learned": rounded(guess[every, 0]),
        # Root mean square of each component: how much is missing, how much is left.
        "missing": rounded(np.sqrt((true**2).mean(0)), 6),
        "left": rounded(np.sqrt(((guess - true) ** 2).mean(0)), 6),
    }


def main() -> None:
    setup = PRESETS[SETUP]
    physics = make_model_dynamics(setup)
    shipped = json.loads((ROOT / f"web/models/{SETUP}.{MODEL}.json").read_text())
    learned = residual_function(shipped)
    data = generated_flights(setup)
    flights, usual = data["free"], range_of_training(shipped, data["train"])
    out = {
        "setup": SETUP,
        "model": MODEL,
        "hash": shipped["hash"],
        "paths": paths(flights, physics, learned, usual),
        "residual": residuals(flights[0], physics, learned),
    }
    OUT.write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
