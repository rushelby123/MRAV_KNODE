"""Battery experiment: what does each model get wrong on flights it has never seen?

    uv run python experiments/battery.py           # full run: 3 seeds, all scenarios
    uv run python experiments/battery.py --quick   # smoke test, numbers are meaningless
    uv run python experiments/battery.py --only translation   # redo one model, keep the others

Writes results/battery.json, results/battery.md and web/network.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from knode import Dataset, Trajectory
from knode_drone import RealModel, fly
from knode_drone.learning import make_model, to_trajectory

ROOT = Path(__file__).parents[1]
DT = 0.004
MODELS = {
    "physics": "Physics only",
    "blind": "Physics + network, no voltage",
    "voltage": "Physics + network, with voltage",
    "translation": "Same, network on translation only (*)",
    "network": "Network only, with voltage",
}
EXPORTED = "translation"  # the model shown in the web page
SCENARIOS = {
    "unseen": "Unseen flights, same conditions as training",
    "low_charge": "Charge below the training range (8-22% at takeoff, training starts at 30-100%)",
    "aggressive": "Maneuver outside training (aggressive)",
    "noisy": "Noisy sensors, in training and at prediction time",
}
HORIZONS = {"4 ms": 1, "0.1 s": 25, "0.5 s": 125, "2 s": 500}
# Standard deviations: position, body velocity, quaternion, body rates, voltage.
NOISE = np.repeat([0.005, 0.03, 0.002, 0.02, 0.05], [3, 3, 4, 3, 1])


def excitation(rng, steps: int) -> np.ndarray:
    """Perturb the commands. In a steady closed-loop flight thrust always equals weight, so the
    command alone would reveal the battery level. Shaking it breaks that shortcut."""
    t = np.arange(steps) * DT

    def waves(amplitude, n=4):
        f, p = rng.uniform(0.3, 4, n), rng.uniform(0, 2 * np.pi, n)
        return amplitude / np.sqrt(n / 2) * np.sin(2 * np.pi * np.outer(t, f) + p).sum(1)

    return waves(0.05)[:, None] + np.stack([waves(0.01) for _ in range(4)], 1)


def make_flight(job):
    """One flight with its own maneuver, takeoff charge and perturbation."""
    scenario, seed, seconds = job
    rng = np.random.default_rng(
        [list(SCENARIOS).index(scenario) if scenario != "train" else 9, seed]
    )
    if scenario == "aggressive":
        maneuver, scale = "aggressive", rng.uniform(0.7, 1.0)
    else:
        kind = seed % 3  # hover, circle, eight, each with random size and speed
        a, f, phase = rng.uniform(0.6, 2.0), rng.uniform(0.1, 0.22), rng.uniform(0, 2 * np.pi)
        climb = (rng.uniform(0, 0.3), rng.uniform(0.1, 0.4), rng.uniform(0, 2 * np.pi))
        maneuver = [
            ((0, 0, 0), (0, 0, 0), climb),
            ((a, f, phase + np.pi / 2), (a, f, phase), climb),
            ((a, f, phase), (a / 2, 2 * f, 2 * phase), climb),
        ][kind]
        scale = 1.0
    soc = rng.uniform(0.08, 0.22) if scenario == "low_charge" else rng.uniform(0.3, 1.0)
    steps = round(seconds / DT)
    flight = fly(RealModel(), maneuver, seconds, soc, scale, excitation(rng, steps))
    if flight.state[:, 2].min() < 0.1:
        raise RuntimeError(f"flight {job} hit the ground")
    return to_trajectory(flight)


def add_noise(t: Trajectory, seed: int) -> Trajectory:
    noise = np.random.default_rng(1000 + seed).normal(size=(len(t), 14)) * NOISE
    return Trajectory(t.x + torch.as_tensor(noise[:, :13], dtype=torch.float32), t.u, t.dt,
                      t.extra + torch.as_tensor(noise[:, 13:], dtype=torch.float32))  # fmt: skip


def without_voltage(t: Trajectory) -> Trajectory:
    return Trajectory(t.x, t.u, t.dt)


@torch.no_grad()
def evaluate(model, truth, measured, hold_voltage=True) -> dict:
    """Open-loop predictions from many start points. The error is against the true state.

    The voltage is frozen at its first value: at prediction time nobody knows the future voltage.
    """
    longest = max(HORIZONS.values())
    windows = Dataset(truth).windows(longest)
    index = torch.arange(0, len(windows), 50)
    x, u, _ = windows.batch(index)
    x0, _, z = Dataset(measured).windows(longest).batch(index)
    if hold_voltage:
        z = z[:1].expand_as(z)
    predicted = model._rollout(x0[0], u, z if model.extra else z[..., :0], DT)
    error = predicted - x
    result = {}
    for name, h in HORIZONS.items():
        result[name] = {
            "velocity": error[h, :, 3:6].norm(dim=-1).pow(2).mean().sqrt().item(),
            "position": error[h, :, 0:3].norm(dim=-1).pow(2).mean().sqrt().item(),
        }
    return result


def train_and_evaluate(job):
    kind, noisy, seed, data, options = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    started = time.time()
    # An untrained hybrid model is exactly the physics model.
    model = make_model("blind" if kind == "physics" else kind)
    if kind != "physics":
        flights = data["train"]
        if noisy:
            flights = [add_noise(t, 100 * seed + i) for i, t in enumerate(flights)]
        if kind == "blind":
            flights = [without_voltage(t) for t in flights]
        model.fit(Dataset(flights), seed=seed, **options)
    scores = {}
    for scenario in ["noisy"] if noisy else [s for s in SCENARIOS if s != "noisy"]:
        truth = data["unseen" if scenario == "noisy" else scenario]
        measured = [add_noise(t, i) for i, t in enumerate(truth)] if noisy else truth
        scores[scenario] = evaluate(model, truth, measured)
        if model.extra:
            scores[scenario + "/measured voltage"] = evaluate(model, truth, measured, False)
    weights = {k: v.tolist() for k, v in model.state_dict().items()}
    seconds = time.time() - started
    return {"kind": kind, "noisy": noisy, "seed": seed, "seconds": seconds,
            "epochs": len(model.history), "scores": scores, "weights": weights}  # fmt: skip


def table(runs, quantity: str, horizons, suffix="") -> str:
    lines = []
    for scenario, title in SCENARIOS.items():
        lines += [f"**{title}**", "", "| Model | " + " | ".join(horizons) + " |"]
        lines.append("|---|" + "---:|" * len(horizons))
        rows = {}
        for kind in MODELS:
            found = [r["scores"][scenario + suffix] for r in runs
                     if r["kind"] == kind and scenario + suffix in r["scores"]]  # fmt: skip
            if found:
                rows[kind] = [np.array([s[h][quantity] for s in found]) for h in horizons]
        for kind, values in rows.items():
            cells = []
            for i, v in enumerate(values):
                if not np.isfinite(v).all():
                    cells.append(f"diverged ({np.sum(~np.isfinite(v))} of {len(v)})")
                    continue
                text = f"{v.mean():#.3g}".rstrip(".")
                if len(v) > 1:
                    decimals = len(text.partition(".")[2])
                    text += f" ± {v.std(ddof=1):.{decimals}f}"
                best = min(rows, key=lambda k: np.nan_to_num(rows[k][i], nan=np.inf).mean())
                cells.append(f"**{text}**" if kind == best else text)
            lines.append(f"| {MODELS[kind]} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def report(runs, setup) -> str:
    short, long = ["4 ms", "0.1 s", "0.5 s", "2 s"], ["0.1 s", "0.5 s", "2 s"]
    return f"""# Battery experiment

Generated by `experiments/battery.py`. Do not edit by hand.

Root mean square error of open-loop predictions on flights never used for training.
Mean ± standard deviation over {setup["seeds"]} seeds; the best mean in each column is in bold.
Training: {setup["train"]} flights of {setup["seconds"]} s.
Test: {setup["test"]} flights per scenario.
The voltage is frozen at its value when the prediction starts, because the future voltage is not
known.

(*) Added after seeing the results of the other four, to test the explanation of their errors at
2 s given in `NOTES.md`. The diagnosis used separate flights, not these ones.

"Network only" still knows the kinematics (position integrates velocity, attitude integrates rates).

## Position error [m]

{table(runs, "position", long)}
## Velocity error [m/s]

{table(runs, "velocity", short)}
## Position error [m] when the voltage is measured along the whole horizon

Not a real forecast: the measured voltage also reveals the load of the motors. Shown only to
separate the cost of freezing the voltage from the error of the model.

{table(runs, "position", long, "/measured voltage")}"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="tiny run to check that it works")
    parser.add_argument("--workers", type=int, default=max(mp.cpu_count() - 3, 1))
    parser.add_argument("--only", choices=[k for k in MODELS if k != "physics"])
    args = parser.parse_args()
    if args.quick:
        setup = {"seeds": 1, "train": 4, "test": 2, "seconds": 5}
        options = {"horizon": (1, 5), "max_epochs": 2}
    else:
        setup = {"seeds": 3, "train": 24, "test": 9, "seconds": 20}
        options = {"horizon": (1, 25), "max_epochs": 80, "batch_size": 512, "patience": 15}

    started = time.time()
    names = ["train", "unseen", "low_charge", "aggressive"]
    counts = [setup["train"] if n == "train" else setup["test"] for n in names]
    jobs = [(n, s, setup["seconds"]) for n, c in zip(names, counts, strict=True) for s in range(c)]
    torch.set_num_threads(1)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        flights = pool.map(make_flight, jobs, chunksize=1)
        data = {n: [f for f, j in zip(flights, jobs, strict=True) if j[0] == n] for n in names}
        print(f"{len(flights)} flights in {time.time() - started:.0f} s", flush=True)
        jobs = [] if args.only else [("physics", n, 0, data, options) for n in (False, True)]
        learned = [args.only] if args.only else [kind for kind in MODELS if kind != "physics"]
        for noisy in (False, True):
            for seed in range(setup["seeds"]):
                jobs += [(kind, noisy, seed, data, options) for kind in learned]
        runs = []
        for r in pool.imap(train_and_evaluate, jobs, chunksize=1):
            print("{kind} noisy={noisy} seed={seed}: {epochs} epochs, {seconds:.0f} s".format(**r),
                  flush=True)  # fmt: skip
            runs.append(r)

    out = ROOT / ("build/quick" if args.quick else "results")
    out.mkdir(parents=True, exist_ok=True)
    network = (out if args.quick else ROOT / "web") / "network.json"
    for r in runs:
        weights = r.pop("weights")
        if r["kind"] == EXPORTED and not r["noisy"] and r["seed"] == 0:
            branches = make_model(EXPORTED).branches
            exported = {
                "kind": EXPORTED,
                "branches": [{"states": b.states, "corrects": b.corrects} for b in branches],
                "weights": weights,
            }
            network.write_text(json.dumps(exported, separators=(",", ":")) + "\n")
    if args.only:
        saved = json.loads((out / "battery.json").read_text())
        if saved["setup"] != setup:
            raise SystemExit("the saved results come from a different setup, run without --only")
        runs = [r for r in saved["runs"] if r["kind"] != args.only] + runs
    (out / "battery.json").write_text(json.dumps({"setup": setup, "runs": runs}, indent=1) + "\n")
    (out / "battery.md").write_text(report(runs, setup).rstrip() + "\n")
    print(f"done in {time.time() - started:.0f} s, see {out / 'battery.md'}")


if __name__ == "__main__":
    main()
