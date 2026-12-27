"""Which changes of the training matter? One at a time, judged on the validation flights only.

    uv run python experiments/training_recipe.py            # every part, a few minutes
    uv run python experiments/training_recipe.py --part noise

Until version 1 of the lab models, the paper network did not improve the physics model of MG-1 two
seconds ahead. Part "stage" goes from that training to the present one, adding and removing one
change at a time. Part "noise" asks whether the new first stage, which reads one sample at a time,
is still a good idea when the samples are noisy. Part "battery" asks what the stages after the first
add where the missing part is not linear, and whether a longer first stage helps. No test flight is
read here.

Writes results/training_recipe.{md,json}.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # noqa: E402

from knode import runs  # noqa: E402
from knode.residual import (  # noqa: E402
    STAGES,
    Stage,
    fit_linear,
    fit_network,
    layout,
    rollout_error,
)
from knode_drone.platforms import make_model_dynamics  # noqa: E402
from knode_drone.setup import PRESETS  # noqa: E402

OUT = Path(__file__).parents[1] / "results"
SEEDS = (0, 1, 2)
HORIZONS = (0.5, 1.0, 2.0)
NEW = STAGES[0]
OLD = Stage(1, 1200, 256, lr=1e-3, decay=False, patience=8, check_every=25)
CHECK = Stage(50, 0, 64)  # no training: it only sets the horizon of the validation loss
# label: (first stage, whitening)
VARIANTS = {
    "old first stage": (OLD, False),
    "old + 20,000 steps, no early stopping": (
        replace(OLD, iterations=NEW.iterations, patience=None, check_every=NEW.check_every),
        False,
    ),
    "old + residual wrench as target": (replace(OLD, horizon=0), False),
    "old + rate 2e-3 with cosine": (replace(OLD, lr=NEW.lr, decay=True), False),
    "old + batch 512": (replace(OLD, batch=NEW.batch), False),
    "old + whitening": (OLD, True),
    "new first stage": (NEW, True),
    "new, but 1200 steps": (replace(NEW, iterations=1200, check_every=100), True),
    "new, but early stopping": (replace(NEW, patience=8, check_every=25), True),
    "new, but the state after one step as target": (replace(NEW, horizon=1), True),
    "new, but constant rate 1e-3": (replace(NEW, lr=OLD.lr, decay=False), True),
    "new, but batch 256": (replace(NEW, batch=OLD.batch), True),
    "new, but no whitening": (NEW, False),
}
# With noise: the stages of three recipes. The last one never looks at single samples.
RECIPES = {
    "one sample at a time": (NEW, CHECK),
    "one sample at a time, then 25 and 50 steps": STAGES,
    "25 and 50 steps from the start": (
        Stage(25, 500, 256, lr=2e-3, patience=None),
        Stage(50, 250, 256, lr=1e-3, patience=None),
    ),
}
NOISY = ("MG-1", "wrong-parameters")
BATTERY = {
    "20,000 single samples": (NEW, CHECK),
    "20,000 single samples, then 25 and 50 steps": STAGES,
    "60,000 single samples, then 25 and 50 steps": (replace(NEW, iterations=60_000), *STAGES[1:]),
}
PARTS = {"stage": VARIANTS, "noise": RECIPES, "battery": BATTERY}


def run(job) -> dict:
    part, preset, label, seed = job
    torch.set_num_threads(1)
    setup = PRESETS[preset]
    flights = runs.generated_flights(setup)
    dynamics = make_model_dynamics(setup)
    names, branches = layout(setup.platform)
    seen = {split: flights[split] for split in ("train", "validation")}
    stages, whiten = PARTS[part][label], True
    if part == "noise":
        seen = {k: runs.add_noise(f, len(k)) for k, f in seen.items()}
    elif part == "stage":
        first, whiten = stages
        stages = (first, CHECK)
    began = time.perf_counter()
    nets, info = fit_network(
        dynamics,
        seen["train"],
        seen["validation"],
        seed=seed,
        names=names,
        branches=branches,
        stages=stages,
        whiten=whiten,
    )
    seconds = time.perf_counter() - began
    model = {"inputs": names, "linear": None, "nets": nets}
    # Predictions from the true state: what matters here is the model, not the noise at its start.
    error = rollout_error(dynamics, flights["validation"], model, HORIZONS)
    return {"part": part, "preset": preset, "label": label, "seed": seed,
            "loss": info["best"], "after": info["stages"], "iterations": info["iterations"],
            "seconds": seconds,
            "position": error["position"], "linear": error["linear"]}  # fmt: skip


def reference(preset: str, noise: bool) -> dict:
    """Position error of the physics model and of the linear fit on the validation flights."""
    setup = PRESETS[preset]
    flights = runs.generated_flights(setup)
    dynamics = make_model_dynamics(setup)
    names, _ = layout(setup.platform)
    train = runs.add_noise(flights["train"], len("train")) if noise else flights["train"]
    linear = {"inputs": names, "linear": fit_linear(dynamics, train, names), "nets": []}
    return {
        name: rollout_error(dynamics, flights["validation"], model, HORIZONS)["position"]
        for name, model in (("Physics model", None), ("Linear fit", linear))
    }


def cm(metres: float) -> str:
    """Two digits. Below a hundredth of a millimetre the digits say nothing."""
    value = 100 * metres
    return "< 0.001" if value < 0.001 else f"{float(f'{value:.2g}'):g}"


def spread(values) -> str:
    low, high = cm(min(values)), cm(max(values))
    return low if low == high else f"{low} to {high}"


def report(results: list[dict], references: dict) -> list[str]:
    lines = [
        "# The training, one change at a time",
        "",
        "Written by `experiments/training_recipe.py`. Paper network, one hidden layer of 64 ReLU",
        "per branch. Position error [cm] on the **validation** flights, range over 3 seeds.",
        "No test flight is used.",
    ]
    head = "| " + " | ".join(f"{h:g} s" for h in HORIZONS)
    titles = {
        ("stage", "MG-1"): "MG-1, no noise: the first stage alone",
        ("noise", "MG-1"): "MG-1, with sensor noise",
        ("noise", "wrong-parameters"): "Wrong parameters, with sensor noise",
        ("battery", "quadrotor-battery"): "Battery, no noise: the whole training",
    }
    last_column = {
        "stage": "steps made",
        "noise": "validation loss ×1e4",
        "battery": "validation loss ×1e4 after each stage, one group per seed",
    }
    for (part, preset), title in titles.items():
        found = [r for r in results if r["part"] == part and r["preset"] == preset]
        if not found:
            continue
        lines += ["", f"## {title}", "", f"| Training {head} | {last_column[part]} |"]
        lines.append("|---" * (len(HORIZONS) + 2) + "|")
        for name, errors in references[f"{part} {preset}"].items():
            lines.append(f"| {name} | " + " | ".join(cm(e) for e in errors) + " | |")
        for label in dict.fromkeys(r["label"] for r in found):
            rows = [r for r in found if r["label"] == label]
            cells = [spread([r["position"][i] for r in rows]) for i in range(len(HORIZONS))]
            if part == "noise":
                last = " ".join(f"{1e4 * r['loss']:.3f}" for r in rows)
            elif part == "battery":
                last = ", ".join(" ".join(f"{1e4 * v:.2f}" for v in r["after"]) for r in rows)
            else:
                steps = sorted({r["iterations"] for r in rows})
                last = str(steps[0]) if len(steps) == 1 else f"{steps[0]} to {steps[-1]}"
            lines.append(f"| {label} | " + " | ".join(cells) + f" | {last} |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--part", choices=tuple(PARTS))
    parser.add_argument("--tables", action="store_true", help="only rewrite the .md")
    args = parser.parse_args()
    if args.tables:
        saved = json.loads((OUT / "training_recipe.json").read_text())
        text = "\n".join(report(saved["runs"], saved["references"])) + "\n"
        (OUT / "training_recipe.md").write_text(text)
        return
    began = time.perf_counter()
    todo = [("stage", "MG-1", label, s) for label in VARIANTS for s in SEEDS]
    todo += [("noise", p, label, s) for p in NOISY for label in RECIPES for s in SEEDS]
    todo += [("battery", "quadrotor-battery", label, s) for label in BATTERY for s in SEEDS]
    todo = [j for j in todo if args.part in (None, j[0])]
    for preset in {j[1] for j in todo}:
        runs.generated_flights(PRESETS[preset])
    path = OUT / "training_recipe.json"
    saved = json.loads(path.read_text()) if path.exists() else {"runs": [], "references": {}}
    results = [r for r in saved["runs"] if args.part and r["part"] != args.part]
    with mp.get_context("spawn").Pool(args.processes) as pool:
        for r in pool.imap_unordered(run, todo, chunksize=1):
            print(
                f"{r['part']} {r['preset']} seed {r['seed']} {r['label']}: "
                f"{', '.join(cm(e) for e in r['position'])} cm, loss "
                f"{r['loss']:.4g}, {r['iterations']} steps, {r['seconds']:.0f} s",
                flush=True,
            )
            results.append(r)
    results.sort(
        key=lambda r: (
            list(PARTS).index(r["part"]),
            r["preset"],
            list(PARTS[r["part"]]).index(r["label"]),
            r["seed"],
        )
    )
    references = {
        f"{part} {preset}": reference(preset, part == "noise")
        for part, preset in {(r["part"], r["preset"]) for r in results}
    }
    path.write_text(json.dumps({"runs": results, "references": references}, indent=1) + "\n")
    text = "\n".join(report(results, references)) + "\n"
    (OUT / "training_recipe.md").write_text(text)
    print(text, f"done after {time.perf_counter() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
