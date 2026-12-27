"""The models of the page on test flights generated after every choice was made.

    uv run python experiments/new_flights.py

The test flights of `results/lab.md` never entered a training, but the prototype behind the fixed
experiments was scored on them. These did not exist then: same maneuvers and rules, other data
seeds, fixed in this file before the first run. Writes results/new_flights.md. A flight that the
drone cannot do is left out, and counted.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from knode import runs  # noqa: E402
from knode.residual import HORIZONS, observer_error, rollout_error  # noqa: E402
from knode_drone.platforms import make_model_dynamics  # noqa: E402
from knode_drone.setup import EXPERIMENTS, PRESETS, Setup  # noqa: E402

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results" / "new_flights.md"
DATA_SEEDS = (11, 12, 13)
SPLITS = ("free", "wrench")
MODELS = {"linear": "Linear", "linear+network": "Linear + network", "paper": "Paper network"}
AHEAD = HORIZONS.index(2.0)


def fly(job):
    try:
        return runs._fly(*job)
    except RuntimeError:  # the drone cannot do it, in any of the attempts
        return None


def score(job) -> dict:
    """{model: (position error 2 s ahead, force error of the observer with a push)}."""
    name, flights = job
    dynamics = make_model_dynamics(PRESETS[name])
    found = {}
    for kind in (None, *MODELS):
        path = ROOT / "web" / "models" / f"{name}.{kind}.json"
        model = json.loads(path.read_text()) if kind else None
        observer = observer_error(dynamics, flights["wrench"], model, runs.GAINS[0])
        found[kind or "physics"] = (
            rollout_error(dynamics, flights["free"], model)["position"][AHEAD],
            observer["force"],
        )
    tared = observer_error(dynamics, flights["wrench"], tare=runs.BEFORE_PUSH)
    return found | {"zeroed": (None, tared["force"])}


def published(name: str) -> dict:
    """The same errors in lab.json, first training seed."""
    lab = json.loads((ROOT / "results" / "lab.json").read_text())
    of = {
        r["model"]: r["metrics"]
        for r in [*lab["runs"], *lab["quadrotor"]["runs"]]
        if r["preset"] == name and not r["noise"] and r["seed"] == 0
    }

    def pair(metrics, who):
        force = metrics["observer"]["wrench"][who]["force"]
        return metrics["free"][who]["position"][AHEAD], force

    found = {"physics": pair(of["linear"], "physics")}
    found |= {kind: pair(of[kind], "model") for kind in MODELS}
    return found | {"zeroed": (None, lab["references"][name][0]["wrench"]["zeroed"]["force"])}


def number(value: float) -> str:
    """Two significant digits, without exponent."""
    return np.format_float_positional(float(f"{value:.2g}"), trim="-")


def tables(scores: dict, flown: dict) -> list[str]:
    seeds = [f"new set {i + 1}" for i in range(len(DATA_SEEDS))]
    head = " | ".join(["Experiment", "Model", "`lab.md`, seed 0", *seeds])
    rule = "|---" * (3 + len(seeds)) + "|"
    ratios = {
        name: [s["physics"][0] / s["paper"][0] for s in sets] for name, sets in scores.items()
    }
    lines = [
        "# The models of the page on new flights",
        "",
        "Written by `experiments/new_flights.py`. No choice behind `lab.md` has seen these",
        "flights: they were generated after all of them, from data seeds fixed beforehand "
        f"({', '.join(map(str, DATA_SEEDS))}).",
        "Same maneuvers, rules and errors as in `lab.md`: eight free flights and eight with pushes",
        "in every set, without sensor noise. Everything is simulated.",
        "",
        "Flights that the drone could not do, left out: "
        + ", ".join(f"{EXPERIMENTS[n].lower()} {', '.join(map(str, c))}" for n, c in flown.items())
        + " (sets 1 to 3).",
        "",
        "## Position error in free flight after 2 s [cm]",
        "",
        f"| {head} |",
        rule,
    ]
    names = {"physics": "Physics model"} | MODELS
    for name, sets in scores.items():
        before = published(name)
        for i, (kind, label) in enumerate(names.items()):
            cells = [number(100 * s[kind][0]) for s in (before, *sets)]
            first = f"**{EXPERIMENTS[name]}**" if not i else ""
            lines.append(f"| {first} | {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Physics model over paper network, on the new sets: "
        + "; ".join(
            f"{EXPERIMENTS[n].lower()} {', '.join(number(v) for v in r)}" for n, r in ratios.items()
        )
        + ".",
        "",
        "## Force error of the observers with a push [N]",
        "",
        f"| {head.replace('Model', 'Observer')} |",
        rule,
    ]
    names = {"physics": "MO", "zeroed": "MO, minus its mean before the push"}
    names |= {k: f"NeMO, {v.lower()}" for k, v in MODELS.items()}
    for name, sets in scores.items():
        before = published(name)
        for i, (kind, label) in enumerate(names.items()):
            cells = [number(s[kind][1]) for s in (before, *sets)]
            first = f"**{EXPERIMENTS[name]}**" if not i else ""
            lines.append(f"| {first} | {label} | " + " | ".join(cells) + " |")
    return lines


def main():
    jobs, where = [], []
    for name in EXPERIMENTS:
        setup = PRESETS[name]
        drone = runs.identity(Setup(setup.platform, effects=setup.effects))
        for k, seed in enumerate(DATA_SEEDS):
            for split in SPLITS:
                for item in runs.plan(split, runs.Config(), seed, setup.platform):
                    jobs.append((drone, *item, runs.Config().seconds))
                    where.append((name, k, split))
    with mp.get_context("spawn").Pool(8) as pool:
        flights = pool.map(fly, jobs, chunksize=2)
        sets = {
            (n, k): {s: [] for s in SPLITS} for n in EXPERIMENTS for k in range(len(DATA_SEEDS))
        }
        missing = {n: [0] * len(DATA_SEEDS) for n in EXPERIMENTS}
        for (name, k, split), flight in zip(where, flights, strict=True):
            if flight is None:
                missing[name][k] += 1
            else:
                sets[name, k][split].append(flight)
        found = pool.map(score, [(name, of) for (name, _), of in sets.items()], chunksize=1)
    scores = {
        n: [s for (name, _), s in zip(sets, found, strict=True) if name == n] for n in EXPERIMENTS
    }
    OUT.write_text("\n".join(tables(scores, missing)) + "\n")


if __name__ == "__main__":
    main()
