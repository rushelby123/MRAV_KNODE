"""Train the models of the lab, write the tables and the models of the static page.

    uv run python experiments/export_models.py                 # everything, cached runs are reused
    uv run python experiments/export_models.py --fixed-only    # only the experiments of the page
    uv run python experiments/export_models.py --linear-only   # the linear models of the page
    uv run python experiments/export_models.py --fresh         # ignore the cached runs
    uv run python experiments/export_models.py --platform quadrotor   # one platform only
    uv run python experiments/export_models.py --references    # only what the errors compare with
    uv run python experiments/export_models.py --tables        # write lab.md again from lab.json
    uv run python experiments/export_models.py --rescore       # noisy observers again, no training

Writes results/lab.json, results/lab.md and web/models/<preset>.<model>.json, with .noisy.json for
the models trained with sensor noise. The page gets the first seed of every model, and the thesis
network for MG-1, scored on the same test flights as the others. Runs that are not repeated keep
their place in lab.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from knode import runs  # noqa: E402
from knode.residual import HORIZONS, observer_error, rollout_error  # noqa: E402
from knode_drone.platforms import make_model_dynamics  # noqa: E402
from knode_drone.setup import EXPERIMENTS, PRESETS  # noqa: E402
from knode_drone.thesis import load_thesis_model  # noqa: E402

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results"
MODELS = ROOT / "web" / "models"
QUADROTOR = "quadrotor-battery"
NAMES = ("M", "G", "MG-1", "MG-2", "D", "MGD", "wrong-parameters", "unknown-load", QUADROTOR)
SEEDS = (0, 1, 2)
KINDS = ("linear", "linear+network", "paper")
LABELS = {
    "physics": "Physics model",
    "linear": "Linear residual",
    "linear+network": "Linear + network",
    "paper": "Paper network",
    "thesis": "Thesis weights",
}
OBSERVERS = {
    "zero": "None, always zero",
    "physics": "MO",
    "zeroed": "MO, minus its mean before the push",
} | {k: f"NeMO, {v.lower()}" for k, v in LABELS.items() if k != "physics"}
SPLITS = (("free", "free flight"), ("wrench", "with external wrench"))
# Gains of the observer [1/s] tried with noise, to see what another choice would give.
TRIED_GAINS = (1.0, 2.0, 3.0, 5.0, 10.0)
KEPT = ("model", "seed", "hash", "seconds", "commit", "metrics", "validation", "thrust_range")


def platform_of(name: str) -> str:
    return PRESETS[name].platform


def jobs(names, linear_only: bool) -> list[tuple]:
    """(preset, model, seed, noise). With sensor noise, only the experiments of the page."""
    found = []
    for noise in (0,) if linear_only else (0, 1):
        for name in names:
            if noise and name not in EXPERIMENTS:
                continue
            found.append((name, "linear", 0, noise))
            if not linear_only:
                found += [(name, m, s, noise) for m in KINDS[1:] for s in SEEDS]
    return found


def run(job) -> dict:
    name, model, seed, noise, fresh = job
    torch.set_num_threads(1)
    exported = runs.train(PRESETS[name], model, seed, {"noise": noise}, force=fresh)
    return {"preset": name, "noise": noise, "exported": exported}


def rounded(value):
    """Weights with 7 significant digits."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(f"{value:.7g}") if isinstance(value, float) else value


def write_web_model(name: str, exported: dict) -> None:
    model = exported | {k: rounded(exported[k]) for k in ("linear", "nets")}
    noisy = ".noisy" if model["data"]["noise"] else ""
    path = MODELS / f"{name}.{model['model']}{noisy}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(model, separators=(",", ":")) + "\n")


def thesis_model() -> dict:
    """The old weights, with metrics on the generated test flights of MG-1."""
    setup = PRESETS["MG-1"]
    model = load_thesis_model()
    model["metrics"] = runs.evaluate_model(setup, model, runs.generated_flights(setup))
    return model


def train_all(todo: list[tuple], processes: int) -> list[dict]:
    """Train everything, and give the records of lab.json."""
    records = []
    with mp.get_context("spawn").Pool(processes) as pool:
        for i, r in enumerate(pool.imap_unordered(run, todo, chunksize=1)):
            m = r["exported"]
            print(
                f"{i + 1}/{len(todo)} {r['preset']} {m['model']} seed {m['seed']} "
                f"noise {r['noise']}: {m['seconds']} s",
                flush=True,
            )
            records.append(
                {"preset": r["preset"], "noise": r["noise"]} | {k: m.get(k) for k in KEPT}
            )
            if m["seed"] == 0:
                write_web_model(r["preset"], m)
    return records


def facts() -> dict:
    """What the flights of the quadrotor and the pushes look like."""
    flights = runs.generated_flights(PRESETS[QUADROTOR])
    used = [f for split in flights.values() for f in split]

    def span(name, part=slice(None)):
        values = [getattr(f, name)[part] for f in used]
        return [float(min(v.min() for v in values)), float(max(v.max() for v in values))]

    return {
        "setup": PRESETS[QUADROTOR].to_dict(),
        "charge_at_takeoff": span("soc", slice(0, 1)),
        "voltage": span("voltage"),
        "command": span("command"),
    }


def strongest_push(name: str) -> float:
    """Largest force applied in the test flights with a push [N]."""
    flights = runs.generated_flights(PRESETS[name])["wrench"]
    return float(max(np.linalg.norm(f.wrench[:, :3], axis=1).max() for f in flights))


def references(name: str) -> list[dict]:
    """What the errors of the observers compare with, without and with noise: an answer that is
    always zero, and the MO minus the mean that it reports before the first push."""
    setup = PRESETS[name]
    flights, dynamics = runs.generated_flights(setup), make_model_dynamics(setup)
    found = []
    for noise, gain in enumerate((runs.GAIN, runs.NOISY_GAIN["zeroed"])):
        of = {}
        for split, _ in SPLITS:
            pushes = np.concatenate([f.wrench[250:] for f in flights[split]])
            seen = runs.add_noise(flights[split], len(split)) if noise else None  # as in the runs
            of[split] = {
                "zero": {
                    part: float(np.sqrt((pushes[:, where] ** 2).sum(1).mean()))
                    for part, where in (("force", slice(0, 3)), ("torque", slice(3, 6)))
                },
                "zeroed": observer_error(
                    dynamics, flights[split], None, gain, measured=seen, tare=runs.BEFORE_PUSH
                ),
            }
        found.append(of)
    return found


def noisy_start(name: str) -> list[float] | None:
    """Position error [m] of a model without errors that starts from the noisy state.

    On the hexarotor that model is the linear fit without noise, right to a hundredth of a
    millimetre at 2 s. On the battery no model is that good: None."""
    setup = PRESETS[name]
    if setup.platform != "hexarotor":
        return None
    flights, dynamics = runs.generated_flights(setup)["free"], make_model_dynamics(setup)
    exact = json.loads((MODELS / f"{name}.linear.json").read_text())
    seen = runs.add_noise(flights, len("free"))
    return rollout_error(dynamics, flights, exact, measured=seen)["position"]


def other_gains(name: str) -> dict:
    """Force error with a push and noisy sensors, for the models of the page and other gains."""
    setup = PRESETS[name]
    flights, dynamics = runs.generated_flights(setup)["wrench"], make_model_dynamics(setup)
    seen = runs.add_noise(flights, len("wrench"))
    network = json.loads((MODELS / f"{name}.paper.noisy.json").read_text())
    return {
        who: [observer_error(dynamics, flights, m, g, measured=seen)["force"] for g in TRIED_GAINS]
        for who, m in (("physics", None), ("paper", network))
    }


def each_flight(name: str) -> dict:
    """Position error 2 s ahead on every free test flight [m], with the models of the page."""
    setup = PRESETS[name]
    flights, dynamics = runs.generated_flights(setup)["free"], make_model_dynamics(setup)
    ahead = HORIZONS.index(2.0)
    models = {k: json.loads((MODELS / f"{name}.{k}.json").read_text()) for k in KINDS}
    maneuvers = runs.plan("free", runs.Config(), platform=setup.platform)
    first = sum(m == "random" for m, *_ in maneuvers)
    return {
        "flights": [f"random {i + 1}" for i in range(first)] + [m[0] for m in runs.TEST_NAMED],
        "position": {
            k: [rollout_error(dynamics, [f], m)["position"][ahead] for f in flights]
            for k, m in ({"physics": None} | models).items()
        },
    }


def measured_voltage(records: list[dict]) -> dict:
    """The quadrotor hybrids again, reading the voltage along the horizon: not a forecast."""
    setup = PRESETS[QUADROTOR]
    flights, dynamics = runs.generated_flights(setup), make_model_dynamics(setup)
    models = [
        json.loads((ROOT / "runs" / r["hash"] / "model.json").read_text())
        for r in records
        if r["preset"] == QUADROTOR and r["model"] == "linear+network" and not r["noise"]
    ]
    return {
        split: [rollout_error(dynamics, flights[split], m, measured_voltage=True) for m in models]
        for split, _ in SPLITS
    }


# --- Tables, from lab.json only


def number(value: float) -> str:
    """Two significant digits, without exponent."""
    text = np.format_float_positional(float(f"{value:.2g}"), trim="-")
    return text if value >= 1e-4 else f"{value:.1g}"


def cell(values) -> str:
    """Mean over the seeds, with the standard deviation when there are several."""
    mean = np.mean(values)
    if len(values) == 1:
        return f"{mean:.2g}"
    return f"{mean:.2g} ± {np.std(values):.1g}"


def spread(values, factor=1.0) -> str:
    """Lowest and highest of the seeds."""
    low, high = number(factor * min(values)), number(factor * max(values))
    return low if low == high else f"{low} to {high}"


def rows_of(report: dict, preset: str, noise: int, *path) -> dict:
    """label: one value per seed, `path` being the place in the metrics before physics or model."""

    def follow(metrics, who):
        for part in path:
            metrics = metrics[part]
        return metrics[who]

    found = [
        r
        for r in [*report["runs"], *report["quadrotor"]["runs"]]
        if r["preset"] == preset and r["noise"] == noise
    ]
    if not found:
        return {}
    rows = {"physics": [follow(found[0]["metrics"], "physics")]}
    for kind in KINDS:
        of = sorted((r for r in found if r["model"] == kind), key=lambda r: r["seed"])
        if of:
            rows[kind] = [follow(r["metrics"], "model") for r in of]
    if preset == "MG-1" and not noise and report.get("thesis"):
        rows["thesis"] = [follow(report["thesis"], "model")]
    return rows


def fixed_experiments(report: dict) -> list[str]:
    push = report["strongest_push"]
    lines = [
        "# The fixed experiments",
        "",
        "Generated by `experiments/export_models.py`. Everything is simulated. Wrong parameters",
        "uses errors **larger than those of the paper**, chosen to make the effect visible; `MG-1`",
        "are those of the paper.",
        "",
        "The test flights were never used for training. They did play a part in one choice: the",
        "prototype that suggested these experiments and the first stage of the training was scored",
        "on them. The training was then chosen on validation flights (`training_recipe.md`), and",
        "`new_flights.md` has the same errors on flights made after every choice.",
        "",
        "Networks: lowest and highest of 3 seeds. The page shows seed 0.",
    ]
    where = [HORIZONS.index(h) for h in (0.5, 1.0, 2.0)]
    for noise in (0, 1):
        names = [n for n in EXPERIMENTS if rows_of(report, n, noise, "free")]
        if not names:
            continue
        title = ", with sensor noise" if noise else ""
        lines += [
            "",
            f"## Use 1, predict{title}: position error in free flight [cm]",
            "",
            *(
                [
                    "Predictions start from the noisy state, and are compared with the true one. A",
                    "model without errors misses too: that part is the noise of the start.",
                    "",
                ]
                if noise
                else []
            ),
            "| Experiment | Model | 0.5 s | 1 s | 2 s |",
            "|---|---|---|---|---|",
        ]
        for name in names:
            for i, (kind, found) in enumerate(rows_of(report, name, noise, "free").items()):
                cells = [spread([m["position"][k] for m in found], 100) for k in where]
                first = f"**{EXPERIMENTS[name]}**" if not i else ""
                lines.append(f"| {first} | {LABELS[kind]} | " + " | ".join(cells) + " |")
            if noise and (exact := report["noisy_start"][name]):
                cells = [number(100 * exact[k]) for k in where]
                lines.append("|  | No model error | " + " | ".join(cells) + " |")
        lines += [
            "",
            f"## Use 2, estimate the wrench{title}: error of the observer",
            "",
            *(
                [
                    f"Gains: {noisy_gains()},",
                    "chosen on validation flights (`noise_gain.md`). First second of every flight",
                    "left out. MO reads the physics model,",
                ]
                if noise
                else [
                    f"Gain {runs.GAIN:g}/s, first second of every flight left out. "
                    "MO reads the physics model,"
                ]
            ),
            "NeMO the learned one. Strongest push in these flights: "
            + ", ".join(f"{push[n]:.1f} N ({EXPERIMENTS[n].lower()})" for n in names)
            + ".",
            "",
            "| Experiment | Observer | Force, no push [N] | Force, with push [N] "
            "| Torque, no push [N m] | Torque, with push [N m] |",
            "|---|---|---|---|---|---|",
        ]
        for name in names:
            free, pushed = (observer_rows(report, name, noise, split) for split, _ in SPLITS)
            for i, kind in enumerate(free):
                cells = [
                    spread([m[part] for m in rows[kind]])
                    for part in ("force", "torque")
                    for rows in (free, pushed)
                ]
                first = f"**{EXPERIMENTS[name]}**" if not i else ""
                lines.append(f"| {first} | {OBSERVERS[kind]} | " + " | ".join(cells) + " |")
        lines += gain_table(report) if noise else flight_table(report["each_flight"])
    return lines


def noisy_gains() -> str:
    """The gains with noise, as the tables write them."""
    gain = runs.NOISY_GAIN
    return (
        f"MO {gain['physics']:g}/s, MO minus its mean before the push {gain['zeroed']:g}/s, "
        f"NeMO {gain['model']:g}/s"
    )


def observer_rows(report: dict, name: str, noise: int, split: str) -> dict:
    """The observers, next to the two references that need no learning."""
    rows = rows_of(report, name, noise, "observer", split)
    known = report["references"][name][noise][split]
    ours = {"zero": [known["zero"]], "physics": rows["physics"], "zeroed": [known["zeroed"]]}
    return ours | {k: v for k, v in rows.items() if k != "physics"}


def gain_table(report: dict) -> list[str]:
    gains = " | ".join(f"{g:g}/s" for g in TRIED_GAINS)
    lines = [
        "",
        "## Use 2, with sensor noise: what another gain would give",
        "",
        "Force error with a push [N], models of the page. **These are the test flights**: the",
        "table shows how much room there is, and did not choose the gain. MO at "
        f"{runs.NOISY_GAIN['physics']:g}/s and",
        f"NeMO at {runs.NOISY_GAIN['model']:g}/s were chosen on validation flights "
        "(`noise_gain.md`).",
        "",
        f"| Experiment | Observer | {gains} |",
        "|---" * (len(TRIED_GAINS) + 2) + "|",
    ]
    for name, found in report["other_gains"].items():
        zero = number(report["references"][name][1]["wrench"]["zero"]["force"])
        lines.append(
            f"| **{EXPERIMENTS[name]}** | {OBSERVERS['zero']} |" + f" {zero} |" * len(TRIED_GAINS)
        )
        for who, errors in found.items():
            lines.append(f"|  | {OBSERVERS[who]} | " + " | ".join(number(e) for e in errors) + " |")
    return lines


def flight_table(of: dict) -> list[str]:
    names = next(iter(of.values()))["flights"]
    lines = [
        "",
        "## Use 1, predict: every test flight on its own, 2 s ahead [cm]",
        "",
        "Seed 0, the models of the page. The errors above are root mean squares over the eight",
        "flights, so a single one can make nearly all of an error: it does for the network on the",
        "hexarotor. With wrong parameters, and with those of the paper, that flight is the one",
        "that leaves the range of the training flights most. With the unknown load it stays in it.",
        "",
        "| Experiment | Model | " + " | ".join(names) + " |",
        "|---" * (len(names) + 2) + "|",
    ]
    for name, found in of.items():
        for i, (kind, errors) in enumerate(found["position"].items()):
            first = f"**{EXPERIMENTS[name]}**" if not i else ""
            cells = " | ".join(number(100 * e) for e in errors)
            lines.append(f"| {first} | {LABELS[kind]} | {cells} |")
    return lines


def twist_table(rows: dict) -> list[str]:
    head = [f"{q} {h:g} s" for q in ("v", "w") for h in HORIZONS]
    lines = ["| Model | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
    for label, found in rows.items():
        cells = [
            cell([m[part][i] for m in found])
            for part in ("linear", "angular")
            for i in range(len(HORIZONS))
        ]
        lines.append(f"| {LABELS.get(label, label)} | " + " | ".join(cells) + " |")
    return lines


def hexarotor(report: dict) -> list[str]:
    ranges = report["thrust_range"]
    lines = [
        "# Lab models of the hexarotor",
        "",
        "RMSE of the twist at the end of the horizon on test flights never used for training: `v`",
        "in m/s, `w` in rad/s. Networks: mean ± standard deviation over 3 seeds. Predictions",
        "receive the recorded thrusts and external wrench; the models are trained without external",
        "wrench. With sensor noise the training data are noisy, predictions start from the noisy",
        "state and are compared with the true one.",
        "",
        "Rotor thrusts of all generated flights [N] (limits 0 to 9.78): "
        + ", ".join(f"{k}: {a:.2f} to {b:.2f}" for k, (a, b) in ranges.items())
        + ".",
    ]
    for noise in (0, 1):
        for name in NAMES:
            for split, title in SPLITS:
                rows = rows_of(report, name, noise, split) if name != QUADROTOR else None
                if rows:
                    noisy = ", sensor noise" if noise else ""
                    lines += ["", f"## {name}{noisy}: {title}", "", *twist_table(rows)]
    return lines


def quadrotor(report: dict) -> list[str]:
    known = report["quadrotor"]
    charge, voltage, command = (known[k] for k in ("charge_at_takeoff", "voltage", "command"))
    low, high = runs.CHARGES
    lines = [
        "# Lab models of the quadrotor with battery",
        "",
        "The real drone has a quadratic thrust curve, command limits, air drag (0.1) and a",
        "battery; the physics model has a thrust linear in the command and none of the rest. Same",
        "error measure and protocol as above. Flights take off at a charge drawn from "
        f"{low:.0%} to {high:.0%}",
        f"(drawn: {charge[0]:.0%} to {charge[1]:.0%}), so a model of this setup is stored as "
        "`battery: 1` whatever the charge.",
        f"Voltage in the flights: {voltage[0]:.2f} to {voltage[1]:.2f} V; commands: "
        f"{command[0]:.2f} to {command[1]:.2f}.",
        "Every model reads the voltage measured where its prediction starts and holds it. The",
        "last row is **not a forecast**: it gets the voltage measured along the whole horizon.",
    ]
    for noise in (0, 1):
        for split, title in SPLITS:
            rows = rows_of(report, QUADROTOR, noise, split)
            if not rows:
                continue
            if not noise and known.get("measured_voltage"):
                label = "Linear + network, voltage measured along the horizon"
                rows[label] = known["measured_voltage"][split]
            noisy = ", sensor noise" if noise else ""
            lines += ["", f"## Quadrotor{noisy}: {title}", "", *twist_table(rows)]
    return lines


def training_time(report: dict) -> list[str]:
    lines = [
        "# Training time",
        "",
        "Seconds of one `knode.runs.train` with the flights already generated, test scoring",
        f"included, measured while up to {report['processes']} trainings shared the machine.",
        "",
        "| Model | median | max |",
        "|---|---|---|",
    ]
    every = [*report["runs"], *report["quadrotor"]["runs"]]
    for kind in KINDS:
        seconds = [r["seconds"] for r in every if r["model"] == kind]
        lines.append(f"| {LABELS[kind]} | {np.median(seconds):.1f} | {max(seconds):.1f} |")
    return lines


def compared(processes: int) -> dict:
    """What the errors compare with. It needs the models of the page, and trains nothing."""
    parts = {
        "references": references,
        "each_flight": each_flight,
        "other_gains": other_gains,
        "noisy_start": noisy_start,
    }
    with mp.get_context("spawn").Pool(processes) as pool:
        found = {k: pool.map_async(f, EXPERIMENTS, chunksize=1) for k, f in parts.items()}
        return {k: dict(zip(EXPERIMENTS, v.get(), strict=True)) for k, v in found.items()}


def observer_again(record: dict) -> dict:
    """The observer block of a stored run, from its weights."""
    torch.set_num_threads(1)
    path = ROOT / "runs" / record["hash"] / "model.json"
    exported = json.loads(path.read_text())
    setup = runs.identity(PRESETS[record["preset"]])
    flights = runs.generated_flights(setup, seed=exported["data"]["seed"])
    exported["metrics"]["observer"] = runs.observer_metrics(
        make_model_dynamics(setup), exported, flights, 1, exported["data"]["seed"]
    )
    runs._write(path, lambda p: p.write_text(json.dumps(exported, separators=(",", ":")) + "\n"))
    return exported["metrics"]["observer"]


def rescore(report: dict, processes: int) -> None:
    """Score the observers of the noisy models of the fixed experiments again: only their metrics
    change, in runs/, in web/models and in `report`, with the references."""
    records = [
        r
        for r in [*report["runs"], *report["quadrotor"]["runs"]]
        if r["noise"] and r["preset"] in EXPERIMENTS
    ]
    with mp.get_context("spawn").Pool(processes) as pool:
        for record, found in zip(records, pool.map(observer_again, records), strict=True):
            record["metrics"]["observer"] = found
            if record["seed"] == 0:
                path = MODELS / f"{record['preset']}.{record['model']}.noisy.json"
                shipped = json.loads(path.read_text())
                shipped["metrics"]["observer"] = found
                path.write_text(json.dumps(shipped, separators=(",", ":")) + "\n")
        report["references"] = dict(
            zip(EXPERIMENTS, pool.map(references, EXPERIMENTS), strict=True)
        )


def write_tables(report: dict) -> None:
    parts = [part(report) for part in (fixed_experiments, hexarotor, quadrotor, training_time)]
    (OUT / "lab.md").write_text("\n\n".join("\n".join(p) for p in parts) + "\n")


def merge(old: list[dict], new: list[dict]) -> list[dict]:
    """The new runs take the place of the old ones of the same preset, model, seed and noise."""

    def identity(r):
        return r["preset"], r["noise"], r["model"], r["seed"]

    found = {identity(r): r for r in [*old, *new]}
    order = {name: i for i, name in enumerate(NAMES)}
    return sorted(
        found.values(),
        key=lambda r: (r["noise"], order[r["preset"]], KINDS.index(r["model"]), r["seed"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--linear-only", action="store_true")
    parser.add_argument("--fixed-only", action="store_true", help="the experiments of the page")
    parser.add_argument("--fresh", action="store_true", help="ignore the cached runs")
    parser.add_argument("--tables", action="store_true", help="only write lab.md from lab.json")
    parser.add_argument(
        "--references", action="store_true", help="only what the errors compare with"
    )
    parser.add_argument(
        "--rescore", action="store_true", help="only the observers of the noisy models"
    )
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--platform", choices=("hexarotor", "quadrotor", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = OUT / "lab.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    if args.references:
        report |= compared(args.processes)
    if args.rescore:
        rescore(report, args.processes)
    if args.references or args.rescore:
        path.write_text(json.dumps(report, indent=1) + "\n")
    if args.tables or args.references or args.rescore:
        return write_tables(report)

    began = time.perf_counter()
    names = [
        n
        for n in NAMES
        if args.platform in ("all", platform_of(n)) and (n in EXPERIMENTS or not args.fixed_only)
    ]
    for name in names:  # the flights first, or every process would fly them
        runs.generated_flights(PRESETS[name])
    print(f"flights ready after {time.perf_counter() - began:.0f} s", flush=True)
    todo = [(*j, args.fresh) for j in jobs(names, args.linear_only)]
    records = train_all(todo, args.processes)
    if "MG-1" in names:
        thesis = thesis_model()
        write_web_model("MG-1", thesis)
        report["thesis"] = thesis["metrics"]
    if args.linear_only:
        return

    version = max(runs.CACHE_VERSION.values())
    if report.get("version") != version:  # numbers of another training do not mix with these
        report = {"thesis": report.get("thesis")}
    report |= {
        "version": version,
        "processes": args.processes,
        "thrust_range": {
            label: runs.thrust_range(runs.generated_flights(PRESETS[name]))
            for label, name in (
                ("parameter errors", "perfect"),
                ("drag and friction", "D"),
                ("payload, drag and friction", "unknown-load"),
            )
        },
        "strongest_push": {name: strongest_push(name) for name in EXPERIMENTS},
    }
    report |= compared(args.processes)
    of = {
        platform: [r for r in records if platform_of(r["preset"]) == platform]
        for platform in ("hexarotor", "quadrotor")
    }
    report["runs"] = merge(report.get("runs", []), of["hexarotor"])
    kept = report.get("quadrotor", {})
    kept["runs"] = merge(kept.get("runs", []), of["quadrotor"])
    if of["quadrotor"]:
        kept |= facts() | {"measured_voltage": measured_voltage(kept["runs"])}
    report["quadrotor"] = kept
    path.write_text(json.dumps(report, indent=1) + "\n")
    if report["runs"] and kept["runs"]:
        write_tables(report)
    print(f"done after {time.perf_counter() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
