"""Data of screens 7 to 9 and 13 of the page: results/talk.json.

    uv run python experiments/talk.py

Everything is simulated: the recorded flights of the thesis, errors MG-1, thesis network. The
window of the paths is the one whose two final errors are closest to the medians of all windows,
so the gaps on the page are the usual ones, neither the largest nor the smallest.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from knode.residual import residual_function
from knode_drone.observer import observe
from knode_drone.platforms import make_model_dynamics
from knode_drone.recorded import load_recorded
from knode_drone.rigid import residual_acceleration
from knode_drone.rotations import quat_to_matrix
from knode_drone.setup import PRESETS
from knode_drone.thesis import load_thesis_model

OUT = Path(__file__).parents[1] / "results/talk.json"
SOURCE, SETUP, DT = "recorded-5e86b7e", "MG-1", 0.004
HORIZON = 500  # samples, 2 s
VERTICAL = 2
SKIP = 250  # the first second, as in experiments/observer.py


def roll(dynamics, flight, start: int, residual=None) -> np.ndarray:
    """Predicted states from one true state, with the recorded thrusts and no external wrench."""
    states = [flight.state[start]]
    for u in flight.command[start : start + HORIZON]:
        states.append(dynamics.step(states[-1], u, None, residual))
    return np.array(states)


def rounded(values, digits=5):
    return np.round(np.asarray(values, float), digits).tolist()


def paths(exact, physics, learned) -> dict:
    windows, unavoidable = [], []
    for n, flight in enumerate(load_recorded(SOURCE, "free")):
        for start in range(SKIP, len(flight.command) - HORIZON, HORIZON):
            real = flight.state[start : start + HORIZON + 1, :3]
            rolled = [roll(physics, flight, start, r) for r in (None, learned)]
            guess = [r[:, :3] for r in rolled]
            gaps = [np.linalg.norm(g - real, axis=1) for g in guess]
            ends = [x[-1, 6:10] for x in (flight.state[: start + HORIZON + 1], *rolled)]
            unavoidable.append(np.linalg.norm(roll(exact, flight, start)[-1, :3] - real[-1]))
            windows.append((n + 1, start, real, guess, gaps, ends))
    final = np.array([[g[-1] for g in w[4]] for w in windows])
    middle = np.median(final, axis=0)
    chosen = int(np.argmin(np.abs(final / middle - 1).sum(1)))
    flight, start, real, guess, gaps, ends = windows[chosen]
    every = slice(None, None, 10)
    return {
        "flight": flight,
        "start": start * DT,
        "horizon": HORIZON * DT,
        "windows": len(windows),
        "median_gap": {
            "physics": float(middle[0]),
            "knode": float(middle[1]),
            # The recordings contain a term that no parameter explains (NOTES.md).
            "true_parameters": float(np.median(unavoidable)),
        },
        "gap": {"physics": float(gaps[0][-1]), "knode": float(gaps[1][-1])},
        # Attitude at the end, quaternion w x y z, body to world.
        "end_attitude": {
            n: rounded(q, 6) for n, q in zip(("real", "physics", "knode"), ends, strict=True)
        },
        "real": rounded(real[every]),
        "physics": rounded(guess[0][every]),
        "knode": rounded(guess[1][every]),
    }


def residuals(physics, learned) -> dict:
    """First component of phi and phi_theta: missing acceleration along x of the world.

    phi comes from the recording, one step at a time: what the model misses in one sample, divided
    by the sampling time. The true parameters alone would not do, because the recorded flights
    contain a small term that depends on the thrusts (NOTES.md)."""
    flight = load_recorded(SOURCE, "free")[0]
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
        "missing": rounded(np.sqrt((true**2).mean(0))),
        "left": rounded(np.sqrt(((guess - true) ** 2).mean(0))),
    }


def push(physics, learned) -> dict:
    """Vertical force, true and seen by MO and NeMO: the phantom of MG-1 is mostly vertical. Of the
    flights pushed vertically by more than 1 N, the one whose MO error is closest to the median of
    all seven."""
    flights = load_recorded(SOURCE, "wrench")
    runs = []
    for flight in flights:
        turn = [quat_to_matrix(q) for q in flight.state[:, 6:10]]
        both = [observe(physics, flight.state, flight.command, residual=r) for r in (None, learned)]
        runs.append(
            [
                np.array([r @ v[:3] for r, v in zip(turn, w, strict=False)])
                for w in (flight.wrench, *both)
            ]
        )
    errors = [
        [float(np.sqrt(((e - w)[SKIP:] ** 2).sum(1).mean())) for e in (mo, nemo)]
        for w, mo, nemo in runs
    ]
    middle = np.median([e[0] for e in errors])
    pushed = [i for i, (w, *_) in enumerate(runs) if np.abs(w[SKIP:, VERTICAL]).max() > 1]
    chosen = min(pushed, key=lambda i: abs(errors[i][0] - middle))
    every = slice(SKIP, None, 10)
    names = ("true", "mo", "nemo")
    return {
        "flight": chosen + 4,  # the numbers of results/observer.md
        "axis": "xyz"[VERTICAL],
        "dt": 10 * DT,
        "error": dict(zip(names[1:], errors[chosen], strict=True)),
        **{n: rounded(w[every, VERTICAL], 3) for n, w in zip(names, runs[chosen], strict=True)},
    }


def main() -> None:
    exact, physics = (make_model_dynamics(PRESETS[n]) for n in ("perfect", SETUP))
    learned = residual_function(load_thesis_model())
    data = {
        "setup": SETUP,
        "model": "thesis",
        "paths": paths(exact, physics, learned),
        "residual": residuals(physics, learned),
        "push": push(physics, learned),
    }
    OUT.write_text(json.dumps(data) + "\n")


if __name__ == "__main__":
    main()
