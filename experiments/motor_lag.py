"""What to do about motor lag: the quadrotor of the lab, with a lag the physics model does not have.

    uv run python experiments/motor_lag.py               # writes results/motor_lag.md and .json
    uv run python experiments/motor_lag.py --no-export   # leave web/models/ alone

The variants: corrections on translation only; the estimated motor speeds as extra states, behind a
first-order lag whose time constant is learned from the data; a short history of commands as input
of the network; and, for comparison, the physics alone and the two branches of the paper, which
have no information about the lag.

Every variant sees past and present commands only. Before the first command the motor state and the
history hold the believed hover command. The exported variant is the one with the lowest error on
the validation flights among those the format of docs/interfaces.md, section 3, can express.
The motor states are what `knode.runs.train` does with a lag, so the page gets the three models of
the lab trained that way.

    uv run python experiments/motor_lag.py --drag 0.002  # the same with little air drag

The second command repeats the study where the drag on the body rates hardly damps the drone, as
on the quadrotor of the battery experiment; it writes results/motor_lag_drag0.002.* only.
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

import numpy as np  # noqa: E402
import torch  # noqa: E402

from knode import runs  # noqa: E402
from knode.residual import (  # noqa: E402
    HORIZONS,
    QUADROTOR_INPUTS,
    branches_for,
    features,
    fit_linear,
    fit_network,
    hover_input,
    lag_filtered,
    learn_lag,
    predict,
    rollout_error,
)
from knode_drone.platforms import make_model_dynamics  # noqa: E402
from knode_drone.rigid import ModelDynamics  # noqa: E402
from knode_drone.setup import Setup  # noqa: E402

ROOT = Path(__file__).parents[1]
SETUP = Setup(
    "quadrotor",
    effects={
        "air_drag": 0.1,
        "quadratic_thrust": 1,
        "saturation": 1,
        "battery": 1,
        "motor_lag": 0.03,
    },
)
SEEDS = (0, 1, 2)
# Delays of the command history, in samples of 4 ms: the present command and 20, 40 and 80 ms ago.
# Chosen before any training, to cover a few time constants of a small motor.
DELAYS = (0, 5, 10, 20)
# name: (label, input of the network, linear part, branches: 2 or translation only)
VARIANTS = {
    "two": ("Two branches, network only (paper)", "commands", False, 2),
    "two-linear": ("Two branches, linear + network", "commands", True, 2),
    "translation": ("(a) Translation only, network", "commands", False, 1),
    "translation-linear": ("(a) Translation only, linear + network", "commands", True, 1),
    "states": ("(b) Motor states, network", "states", False, 2),
    "states-linear": ("(b) Motor states, linear + network", "states", True, 2),
    "history": ("(c) Command history, network", "history", False, 2),
    "history-linear": ("(c) Command history, linear + network", "history", True, 2),
}
LOW_DRAG_NOTE = """\
Added after the planned study with drag 0.1, where no variant diverged: that drag also damps the
body rates, at 12 1/s. The low drag was chosen to show the divergence known from
`results/battery.md`, so read both files."""
# The history is not one of the inputs that the exported format knows.
EXPRESSIBLE = tuple(n for n, v in VARIANTS.items() if v[1] != "history")


def with_history(flights, start) -> list:
    """The commands of now and of DELAYS samples ago, side by side: 4 columns per delay."""
    result = []
    for flight in flights:
        u = flight.command
        columns = [
            np.concatenate([np.tile(start, (d, 1)), u])[: len(u)] if d else u for d in DELAYS
        ]
        result.append(replace(flight, command=np.concatenate(columns, 1)))
    return result


def history_problem(dynamics: ModelDynamics):
    """Inputs and physics for the history: only the present command moves the physics."""
    extra = 4 * (len(DELAYS) - 1)
    padded = ModelDynamics(
        np.concatenate([dynamics.allocation, np.zeros((6, extra))], 1),
        dynamics.mass,
        dynamics.inertia,
        dynamics.gravity,
        dynamics.offset,
    )
    names = [f"u{i}" for i in range(4 * len(DELAYS))] + QUADROTOR_INPUTS[4:]
    return padded, names


def validation_score(errors: dict, physics: dict) -> float:
    """0.5 s ahead, translation plus rotation, each as a fraction of the physics model's error."""
    i = HORIZONS.index(0.5)
    return sum(errors[k][i] / physics[k][i] for k in ("linear", "angular"))


def damping(model: dict, dynamics, flights) -> float:
    """Mean d(roll and pitch acceleration)/d(their own rate) of the residual [1/s].

    The real drone has -0.1 / J from the air drag. A positive value is negative damping.
    """
    x = np.concatenate([f.state[::50] for f in flights])
    u = np.concatenate([f.command[::50] for f in flights])
    v = np.concatenate([f.voltage[::50] for f in flights])
    values = []
    for axis in (0, 1):
        step = np.zeros(13)
        step[10 + axis] = 1e-4
        high, low = (
            predict(model, features(model["inputs"], x + s * step, u, None, v)) for s in (1, -1)
        )
        values.append(((high - low)[:, 3 + axis] / 2e-4 / dynamics.inertia[axis]).mean())
    return float(np.mean(values))


def with_drag(drag: float) -> Setup:
    return replace(SETUP, effects={**SETUP.effects, "air_drag": drag})


def run(job) -> dict:
    name, seed, tau, drag = job
    setup = with_drag(drag)
    torch.set_num_threads(1)
    began = time.perf_counter()
    _, source, has_linear, count = VARIANTS[name]
    flights = runs.generated_flights(setup)
    dynamics = make_model_dynamics(setup)
    physics = dynamics
    names, lag = QUADROTOR_INPUTS, None
    fed = flights
    if source == "states":
        lag = {"tau": tau}
        fed = {s: lag_filtered(f, tau, hover_input(dynamics)) for s, f in flights.items()}
    elif source == "history":
        physics, names = history_problem(dynamics)
        start = hover_input(dynamics)
        flights = fed = {s: with_history(f, start) for s, f in flights.items()}

    linear = fit_linear(physics, fed["train"], names) if has_linear else None
    if linear and count == 1:
        linear = {
            "A": linear["A"][:3] + [[0.0] * len(names)] * 3,
            "b": linear["b"][:3] + [0.0] * 3,
        }
    nets, info = fit_network(
        physics,
        fed["train"],
        fed["validation"],
        linear,
        seed=seed,
        names=names,
        branches=branches_for(names)[:count],
    )
    model = {"inputs": list(names), "linear": linear, "nets": nets, "lag": lag}
    result = {"variant": name, "seed": seed, "model": model, "validation_loss": info}
    # rollout_error applies the lag of the model itself, so it gets the unfiltered flights.
    for split in ("validation", "free", "wrench"):
        result[split] = rollout_error(physics, flights[split], model)
    result["damping"] = damping(model, dynamics, fed["free"])
    result["seconds"] = round(time.perf_counter() - began, 2)
    return result


def cell(values) -> str:
    mean = np.mean(values)
    if len(values) == 1:
        return f"{mean:.2g}"
    return f"{mean:.2g} ± {np.std(values):.1g}"


def table(rows: dict) -> list[str]:
    head = [f"{q} {h} s" for q in ("v", "w") for h in HORIZONS]
    lines = ["| Variant | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
    for label, found in rows.items():
        cells = [
            cell([m[part][i] for m in found])
            for part in ("linear", "angular")
            for i in range(len(HORIZONS))
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def export() -> None:
    """The models of the lab for this setup, first seed, and the files the page ships."""
    from export_models import write_web_model

    for kind in runs.MODELS:
        model = runs.train(SETUP, kind, 0, force=True)
        write_web_model("quadrotor-lag", model)
        print("exported", kind, "tau", model["lag"]["tau"], model["seconds"], "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--drag", type=float, default=SETUP.effects["air_drag"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    setup = with_drag(args.drag)
    main_study = setup == SETUP
    true_tau = setup.effect("motor_lag")
    dynamics = make_model_dynamics(setup)

    # The time constant is identified on training and validation flights, once per data seed.
    taus = []
    for data_seed in SEEDS:
        flights = runs.generated_flights(setup, seed=data_seed)
        taus.append(learn_lag(dynamics, flights["train"], flights["validation"], QUADROTOR_INPUTS))
        print(f"data seed {data_seed}: tau {taus[-1]:.4f} s (true {true_tau})", flush=True)

    flights = runs.generated_flights(setup)
    todo = [(name, seed, taus[0], args.drag) for name in VARIANTS for seed in SEEDS]
    results = []
    with mp.get_context("spawn").Pool(args.processes) as pool:
        for i, r in enumerate(pool.imap(run, todo, chunksize=1)):
            print(
                f"{i + 1}/{len(todo)} {r['variant']} seed {r['seed']}: {r['seconds']} s", flush=True
            )
            results.append(r)

    physics = {s: rollout_error(dynamics, flights[s]) for s in ("validation", "free", "wrench")}
    lag_only = {
        "inputs": QUADROTOR_INPUTS,
        "linear": None,
        "nets": [],
        "lag": {"tau": taus[0]},
    }
    states_only = {
        s: rollout_error(dynamics, flights[s], lag_only) for s in ("validation", "free", "wrench")
    }
    scores = {
        name: float(
            np.mean(
                [
                    validation_score(r["validation"], physics["validation"])
                    for r in results
                    if r["variant"] == name
                ]
            )
        )
        for name in VARIANTS
    }
    chosen = min(EXPRESSIBLE, key=scores.get)

    lines = [
        "# Motor lag on the quadrotor with battery",
        "",
        "Generated by `experiments/motor_lag.py`. The real drone has a quadratic thrust curve,",
        f"command limits, air drag ({args.drag}), a battery and a motor lag of "
        f"{true_tau} s on the rotor speeds.",
        "RMSE of the twist at the end of the horizon on test flights: `v` in m/s, `w` in rad/s.",
        "Networks: mean ± standard deviation over 3 seeds. Voltage held at its value at the start",
        "of each prediction. Motor states and history are computed from past and present commands,",
        "starting from the believed hover command.",
        "",
        *([] if main_study else [*LOW_DRAG_NOTE.split("\n"), ""]),
        "## Learned time constant",
        "",
        f"True: {true_tau} s. Learned on the training and validation flights of 3 data seeds: "
        + ", ".join(f"{t:.4f}" for t in taus)
        + " s. The models below use the first one.",
        "The filter updates once per sample and holds its value, and the thrust of the model is",
        "linear in it, while the real one is quadratic in a speed that moves within the sample:",
        "the learned constant is the one that fits this simpler model.",
    ]
    for split, title in (("free", "free flight"), ("wrench", "with external wrench")):
        rows = {
            "Physics model": [physics[split]],
            "Physics + motor states, no network": [states_only[split]],
        }
        for name, (label, *_) in VARIANTS.items():
            rows[label] = [r[split] for r in results if r["variant"] == name]
        lines += ["", f"## {title.capitalize()}", "", *table(rows)]
    lines += [
        "",
        "## Choice and diagnosis",
        "",
        "Validation score: error 0.5 s ahead on the validation flights, translation plus",
        "rotation, each as a fraction of the physics model's (2 = no better than physics).",
        "Damping: what the residual adds to d(roll, pitch acceleration)/d(their rate), 1/s. The",
        f"true value from the air drag is {-args.drag / dynamics.inertia[0]:.2g}; a positive value",
        "is negative damping.",
        "",
        "| Variant | validation score | damping [1/s] |",
        "|---|---|---|",
    ]
    for name, (label, *_) in VARIANTS.items():
        found = [r["damping"] for r in results if r["variant"] == name]
        lines.append(f"| {label} | {scores[name]:.3g} | {cell(found)} |")
    lines += [
        "",
        f"Lowest validation score among the variants the format can express: "
        f"**{VARIANTS[chosen][0]}**.",
        "The motor states are exported to the page (`knode.runs.train` with a motor lag)."
        if main_study
        else "Nothing is exported from this run.",
        "The command history cannot be expressed: the format has",
        "no input name for a delayed command (something like `u0` of `d` samples before), and the",
        "page would have to keep the last commands.",
    ]
    if main_study:
        lines += [
            "",
            "The same study where the air hardly damps the body rates: `motor_lag_drag0.002.md`.",
        ]
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    name = "motor_lag" if main_study else f"motor_lag_drag{args.drag:g}"
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    report = {
        "setup": setup.to_dict(),
        "true_tau": true_tau,
        "learned_tau": taus,
        "delays": list(DELAYS),
        "chosen": chosen,
        "physics": physics,
        "states_only": states_only,
        "validation_scores": scores,
        "runs": [{k: v for k, v in r.items() if k != "model"} for r in results],
    }
    (out / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n")
    if main_study and not args.no_export:
        if chosen.startswith("states"):
            export()
        else:
            print(f"not exported: {chosen} is not what knode.runs trains", flush=True)


if __name__ == "__main__":
    main()
