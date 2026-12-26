"""Error of the wrench observers on the recorded flights of the thesis: results/observer.{md,json}.

    uv run python experiments/observer.py

No observer receives the recorded wrench. The first second of each flight is discarded. A cell is
the root of the mean squared norm of the error, force [N] / torque [N m].

`Test_data_0` is the same file as `Training_data_0`. The table "tests 0-3" contains it, because
that is how the numbers were first computed; the page only uses "tests 1-3".
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from knode.residual import INPUTS, fit_linear, residual_function
from knode_drone.observer import observe
from knode_drone.platforms import make_model_dynamics
from knode_drone.recorded import load_recorded
from knode_drone.rigid import to_body
from knode_drone.setup import PRESETS
from knode_drone.thesis import load_thesis_model

OUT = Path(__file__).parents[1] / "results"
SOURCE = "recorded-5e86b7e"
SKIP = 250  # samples, 1 s
SPLITS = ("tests 0-3", "tests 1-3", "tests 4-10")
NAMES = {
    "true": "MO with the true parameters",
    "mo": "MO with the wrong model",
    "thesis": "NeMO, thesis network",
    "linear": "NeMO, linear residual",
}


def observe_euler(dynamics, states, inputs, dt=0.004, gain=100.0, residual=None):
    """`observe` with one Euler step per sample instead of RK4, as in the first computation."""
    inertia = np.concatenate([np.full(3, dynamics.mass), dynamics.inertia])
    momentum = inertia * np.concatenate([states[:, 3:6], states[:, 10:13]], 1)
    predicted, estimates = momentum[0].copy(), np.empty_like(momentum)
    for k, x in enumerate(states):
        error = gain * (momentum[k] - predicted)
        estimates[k] = np.concatenate([to_body(x[6:10], error[:3]), error[3:]])
        change = dynamics(x, inputs[k], estimates[k], residual)
        predicted += dt * inertia * np.concatenate([change[3:6], change[10:13]])
    return estimates


def score(observer, dynamics, flights, residual=None) -> list[float]:
    errors = [
        (observer(dynamics, f.state, f.command, residual=residual) - f.wrench)[SKIP:]
        for f in flights
    ]
    squares = np.concatenate(errors) ** 2
    return [float(np.sqrt(squares[:, s].sum(1).mean())) for s in (slice(0, 3), slice(3, 6))]


def cases() -> dict:
    """name -> (dynamics, residual). The linear residual is fitted on the training flights."""
    exact = make_model_dynamics(PRESETS["perfect"])
    wrong = make_model_dynamics(PRESETS["MG-1"])
    linear = {
        "inputs": list(INPUTS),
        "linear": fit_linear(wrong, load_recorded(SOURCE, "train")),
        "nets": [],
    }
    return {
        "true": (exact, None),
        "mo": (wrong, None),
        "thesis": (wrong, residual_function(load_thesis_model())),
        "linear": (wrong, residual_function(linear)),
    }


def cell(job) -> list[float]:
    method, name, split = job
    dynamics, residual = cases()[name]
    observer = {"rk4": observe, "euler": observe_euler}[method]
    return score(observer, dynamics, flights_of(split), residual)


def flights_of(split: str) -> list:
    if split == "tests 4-10":
        return load_recorded(SOURCE, "wrench")
    first = load_recorded(SOURCE, "train")[:1] if split == "tests 0-3" else []
    return first + load_recorded(SOURCE, "free")


def tables() -> dict:
    jobs = [(m, n, s) for m in ("rk4", "euler") for n in NAMES for s in SPLITS]
    out = {m: {n: {} for n in NAMES} for m in ("rk4", "euler")}
    with ProcessPoolExecutor(4) as pool:
        for (method, name, split), value in zip(jobs, pool.map(cell, jobs), strict=True):
            out[method][name][split] = value
    return out


def main() -> None:
    results = tables()
    (OUT / "observer.json").write_text(json.dumps(results, indent=1) + "\n")
    lines = [
        "# Wrench observers on the recorded flights",
        "",
        "Written by `experiments/observer.py`. Errors MG-1, gain 100/s, no sensor noise, first",
        "second discarded. RMSE of force [N] / torque [N m]. Tests 1-3 are free flight, tests 4-10",
        "have a push. Test 0 equals training flight 0. The thrusts of these recordings go from",
        "-113 to +116 N, far outside what a real rotor of this drone can do. Not comparable with",
        "table II of the paper, which uses other flights.",
    ]
    for method, title in (("rk4", "RK4, as in the page"), ("euler", "Euler, one step per sample")):
        splits = list(SPLITS)
        lines += [
            "",
            f"## {title}",
            "",
            "| Observer | " + " | ".join(splits) + " |",
            "|---|" + "---|" * len(splits),
        ]
        for name, row in results[method].items():
            lines.append(
                f"| {NAMES[name]} | "
                + " | ".join(f"{f:.4f} / {t:.4f}" for f, t in row.values())
                + " |"
            )
    (OUT / "observer.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
